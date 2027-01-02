"""Discover decorated methods on demand and replay their recorded calls.

Use @method in a package module. Evidence paths are relative to golden.json's
values and tests/coverage (test_file.py::test_function), respectively.
Translations use method.<id>. Only registered, non-experimental estimators
are candidates for automatic selection.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache, wraps
from hashlib import sha256
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import numpy as np
import pandas as pd

from .. import __version__
from .checks import Check
from .effect import Effect, EffectTable
from .errors import DataProblem
from .i18n import tr

Tier = Literal["certified", "validated", "experimental"]
Kind = Literal["estimator", "diagnostic", "model"]
F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class MethodSpec:
    """Describe an analysis and the evidence supporting its tier.

    Inference names the default procedure when the design supports it.

    Examples
    --------
    >>> MethodSpec("demo.mean", list).tier
    'experimental'
    """

    id: str
    needs: type
    estimands: tuple[str, ...] = ()
    designs: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    tier: Tier = "experimental"
    golden: tuple[str, ...] = ()
    coverage: tuple[str, ...] = ()
    kind: Kind = "estimator"
    inference: str = ""


_specs: dict[str, MethodSpec] = {}
_functions: dict[str, Callable[..., Any]] = {}


@cache
def _discover(root: Path) -> None:
    """Import only modules declaring methods, including namespace packages."""
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "method" not in source:
            continue
        tree = ast.parse(source)
        aliases = {"method"}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                aliases.update(a.asname or a.name for a in node.names if a.name == "method")
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if any(
                isinstance(d, ast.Call)
                and (
                    isinstance(d.func, ast.Name)
                    and d.func.id in aliases
                    or isinstance(d.func, ast.Attribute)
                    and d.func.attr == "method"
                )
                for d in node.decorator_list
            ):
                parts = path.relative_to(root).with_suffix("").parts
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                import_module(".".join(("prodlift", *parts)))
                break


def _entries() -> dict[str, MethodSpec]:
    _discover(Path(__file__).resolve().parents[1])
    return _specs


def candidates() -> tuple[MethodSpec, ...]:
    """Return only registered estimators eligible for automatic selection.

    Examples
    --------
    >>> all(s.tier != "experimental" for s in candidates())
    True
    """
    return tuple(
        s
        for s in _entries().values()
        if s.kind == "estimator" and s.tier in {"certified", "validated"}
    )


def _audit_settings(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fingerprint external exposure data without publishing rows in the journal."""
    if name != "iv.shift_share":
        return params
    result = params.copy()
    for key in ("shares", "shocks"):
        if key in params:
            try:
                values = np.asarray(params[key], dtype="<f8")
            except (TypeError, ValueError) as exc:
                raise DataProblem(tr("iv.exposure")) from exc
            result[key] = {
                "shape": list(values.shape),
                "sha256": sha256(values.tobytes()).hexdigest(),
            }
    return result


def _obs_settings(params: dict[str, Any]) -> dict[str, Any]:
    """Keep fitted objects and training data out of the audit log."""
    result = params.copy()
    for key, value in params.items():
        if (key.endswith("_model") or key == "propensity") and value is not None:
            result[key] = type(value).__name__
        elif isinstance(value, (np.ndarray, np.generic)):
            result[key] = value.tolist()
    return result


def _check_arguments(id: str, options: Mapping[str, Any]) -> None:
    """Reject missing and unknown arguments before an analysis is recorded."""
    parameters = list(signature(_functions[id]).parameters.values())[1:]
    variadic = (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    bad = [
        p.name
        for p in parameters
        if p.default is Parameter.empty and p.kind not in variadic and p.name not in options
    ]
    if all(p.kind != Parameter.VAR_KEYWORD for p in parameters):
        bad += [name for name in options if name not in {p.name for p in parameters}]
    if bad:
        raise DataProblem(tr("registry.arguments", id=id, names=", ".join(bad)))


def _unsaved_models(id: str, params: Mapping[str, Any]) -> list[str]:
    """List arguments stored only as a class name, which a replay cannot rebuild."""
    if id == "uplift.gates":
        return ["score"] if isinstance(params.get("score"), str) else []
    if not id.startswith(("obs.", "uplift.learner", "iv.dml_")):
        return []
    return [
        key
        for key, value in params.items()
        if (key.endswith("_model") or key == "propensity") and isinstance(value, str)
    ]


def _unused_cluster(id: str, data: Any) -> tuple[Check, ...]:
    """Name a declared cluster that the method treats as independent units."""
    column = getattr(data, "cluster", None)
    independent = ("synth.", "geo.", "interference.exposure", "bridge.causalpy.")
    if not column or not id.startswith(independent):
        return ()
    unit = getattr(data, "unit", None)
    units = data.data.drop_duplicates(unit) if unit else data.data
    if units[column].is_unique:
        return ()
    return (Check("data.unused_cluster", "warn", params={"column": column, "summary": True}),)


def _record(fn: F, spec: MethodSpec, delegates: tuple[str, ...]) -> F:
    sig = signature(fn)
    first = "data" if spec.id == "bridge.pyfixest.feols" else next(iter(sig.parameters), None)

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        data = bound.arguments.get(first) if first else None
        if (
            getattr(data, "_adjustment", None) is not None
            and spec.id != "did.att_gt"
            and spec.kind == "estimator"
        ):
            raise DataProblem(tr("study.correction"))
        params = {}
        for name, value in bound.arguments.items():
            if name == first:
                continue
            if sig.parameters[name].kind == Parameter.VAR_KEYWORD:
                params.update(value)
            else:
                params[name] = value
        if spec.id.startswith(("obs.", "uplift.learner", "iv.dml_", "iv.shift_share")):
            params = _obs_settings(params)
        if spec.id == "uplift.gates":
            score = params["score"]
            if hasattr(score, "predict"):
                params["score"] = type(score).__name__
            elif isinstance(score, (np.ndarray, pd.Series, pd.Index)):
                params["score"] = score.tolist()
        params = deepcopy(params)
        result = fn(*args, **kwargs)
        notes = _unused_cluster(spec.id, data)

        # A delegated estimator already recorded its own replay parameters and tier.
        if isinstance(result, Effect) and result.method in delegates:
            return result

        def record(e: Effect) -> Effect:
            options = params.copy()
            meta = {**e.meta, "params": options, "tier": spec.tier, "version": __version__}
            if "seed" in options:
                meta["seed"] = options.pop("seed")
            fresh = tuple(c for c in notes if c not in e.checks)
            return replace(e, method=spec.id, meta=meta, checks=e.checks + fresh)

        if isinstance(result, EffectTable) and all(e.method == spec.id for e in result):
            return EffectTable(record(e) for e in result)
        if spec.id == "uplift.learner":
            return replace(result, effect=record(result.effect))
        return record(result) if isinstance(result, Effect) else result

    return cast(F, call)


def method(
    *,
    id: str,
    needs: type,
    estimands: tuple[str, ...] = (),
    designs: tuple[str, ...] = (),
    assumptions: tuple[str, ...] = (),
    references: tuple[str, ...] = (),
    tier: Tier = "experimental",
    golden: tuple[str, ...] = (),
    coverage: tuple[str, ...] = (),
    kind: Kind = "estimator",
    inference: str = "",
    delegates: tuple[str, ...] = (),
) -> Callable[[F], F]:
    """Register a function without changing model or diagnostic signatures.

    Examples
    --------
    >>> callable(method(id="demo.mean", needs=list))
    True
    """
    spec = MethodSpec(
        id,
        needs,
        estimands,
        designs,
        assumptions,
        references,
        tier,
        golden,
        coverage,
        kind,
        inference,
    )

    def register(fn: F) -> F:
        if id in _specs:
            raise DataProblem(tr("registry.duplicate", id=id))
        public = _record(fn, spec, delegates) if kind == "estimator" else fn
        _functions[id] = public
        _specs[id] = spec
        return public

    return register


def lookup(id: str) -> MethodSpec:
    """Look up a registered method by its dotted public name.

    Examples
    --------
    >>> all(lookup(key).id == key for key in methods().id)
    True
    """
    if id not in _entries():
        raise DataProblem(tr("registry.unknown", id=id))
    return _specs[id]


def methods(family: str | None = None, tier: Tier | None = None) -> pd.DataFrame:
    """List registered methods, optionally filtering by family and tier.

    Examples
    --------
    >>> methods("unknown").empty
    True
    """
    rows = [
        (s.id, s.kind, s.tier, s.needs.__name__, s.designs, s.references)
        for s in sorted(_entries().values(), key=lambda item: item.id)
        if (family is None or s.id.partition(".")[0] == family) and (tier is None or s.tier == tier)
    ]
    return pd.DataFrame(rows, columns=["id", "kind", "tier", "needs", "designs", "references"])


def rerun(effect: Effect, data: Any, **overrides: Any) -> Effect:
    """Replay an estimate using fresh data and optional parameter overrides.

    Effects store client models by class name only. Pass the models again.

    Examples
    --------
    >>> from prodlift import Interval
    >>> try:
    ...     rerun(Effect("unknown.id", "y", "mean", Interval(1, 0, 2)), [])
    ... except DataProblem:
    ...     print("Unknown method")
    Unknown method
    """
    spec = lookup(effect.method)
    fn = _functions[spec.id]
    params = effect.meta.get("params", {})
    sig = signature(fn)
    first = "data" if spec.id == "bridge.pyfixest.feols" else next(iter(sig.parameters), None)
    error = tr("registry.replay", id=spec.id)
    if spec.kind != "estimator" or not isinstance(params, Mapping) or first is None:
        raise DataProblem(error)
    options = deepcopy(dict(params))
    if "seed" in effect.meta and (
        "seed" in sig.parameters
        or any(p.kind == Parameter.VAR_KEYWORD for p in sig.parameters.values())
    ):
        options["seed"] = effect.meta["seed"]
    options.update(overrides)
    if missing := _unsaved_models(spec.id, options):
        raise DataProblem(tr("registry.models", id=spec.id, names=", ".join(missing)))
    if first in options:
        raise DataProblem(error)
    args = () if spec.id == "bridge.pyfixest.feols" else (data,)
    if not args:
        options[first] = data
    try:
        sig.bind(*args, **options)
    except TypeError as exc:
        raise DataProblem(error) from exc
    result = fn(*args, **options)
    if spec.id == "uplift.learner":
        result = result.effect
    if isinstance(result, EffectTable):
        index = effect.meta.get("index")
        if type(index) is int and 0 <= index < len(result) and result[index].method == spec.id:
            return result[index]
    if not isinstance(result, Effect):
        raise DataProblem(error)
    return result
