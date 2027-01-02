"""Estimates, their uncertainty and the claims supported by a design."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from importlib import import_module
from typing import Any, NamedTuple, Protocol, overload

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ._codec import decode, encode
from .checks import Check
from .errors import MissingExtra
from .i18n import _localized, language, tr


class Claim(StrEnum):
    """Interpretation of an estimate, independent of its significance."""

    CAUSAL = "causal"
    CAUSAL_IF = "causal_if"
    ASSOCIATION = "association"
    FORECAST = "forecast"
    ACCOUNTING = "accounting"


class Interval(NamedTuple):
    """Point estimate and lower and upper limits."""

    value: float
    low: float
    high: float


def _plain(value: Any) -> Any:
    """Drop NumPy scalar types, which print as np.float64(...)."""
    return value.item() if isinstance(value, np.generic) else value


class _Spec(Protocol):
    @property
    def id(self) -> str: ...


def _failed(checks: Iterable[Check]) -> bool:
    return any(c.critical and c.status == "fail" for c in checks)


@dataclass(frozen=True, kw_only=True)
class _TippingCheck(Check):
    """A computed zero-crossing threshold bound to the signed contrast."""

    estimate: float

    def supports(self, value: float | None) -> bool:
        return (
            self.id == "sensitivity"
            and self.status == "pass"
            and self.params.get("method") == "sens.tipping_point"
            and math.isfinite(self.estimate)
            and self.statistic == abs(self.estimate)
            and (value is None or self.estimate == value)
        )


def _explained(reason: object) -> bool:
    """Require prose, leaving the truth of the assumption to the researcher."""
    return (
        isinstance(reason, str)
        and len({word.casefold() for word in reason.split() if any(ch.isalpha() for ch in word)})
        >= 2
    )


def decide_claim(
    spec: _Spec | str, assignment: str, checks: Sequence[Check], *, estimate: float | None = None
) -> Claim:
    """Return the strongest claim allowed by the design and diagnostics.

    Examples
    --------
    >>> decide_claim("obs.ipw", "self_selected", ()).value
    'association'
    """
    family = (spec if isinstance(spec, str) else spec.id).partition(".")[0]
    if _failed(checks):
        return Claim.ASSOCIATION
    if family == "explain":
        return Claim.ACCOUNTING
    if family == "obs":
        supported = any(isinstance(c, _TippingCheck) and c.supports(estimate) for c in checks)
        return Claim.CAUSAL_IF if supported else Claim.ASSOCIATION
    passed = {c.id for c in checks if c.status == "pass"}
    if family == "iv":
        return (
            Claim.CAUSAL_IF
            if {"iv.strong", "iv.exclusion"} <= passed
            and any(
                c.id == "iv.exclusion"
                and c.status == "pass"
                and c.params.get("assume_exclusion") is True
                and _explained(c.params.get("reason"))
                for c in checks
            )
            else Claim.ASSOCIATION
        )
    if family == "series" and "untreated_controls" not in passed:
        return Claim.FORECAST
    return Claim.CAUSAL if assignment == "random" else Claim.CAUSAL_IF


def _number(value: float, digits: int | None, lang: str | None) -> str:
    if math.isnan(value):
        return "—"
    if math.isinf(value):
        return "-∞" if value < 0 else "∞"
    if digits is None:
        return _localized(value, ",.6g", lang)
    return _localized(round(value, digits), f",.{max(digits, 0)}f", lang)


def _digits(width: float | None) -> int | None:
    """Keep two significant digits of a standard error or half an interval."""
    known = width is not None and width > 0 and math.isfinite(width)
    return 1 - math.floor(math.log10(width)) if width and known else None


def _rounded(x: Interval, lang: str | None) -> dict[str, str]:
    """Write an estimate and its limits with the digits that the interval supports."""
    digits = _digits((x.high - x.low) / 2)
    return {name: _number(v, digits, lang) for name, v in x._asdict().items()}


def _format_ar(parts: tuple[tuple[float, float], ...], lang: str | None) -> str:
    """Round one interval by its width. Keep more digits when the set has gaps."""
    digits = _digits((parts[0][1] - parts[0][0]) / 2) if len(parts) == 1 else None
    return (
        " ∪ ".join(
            ("(-∞" if a == -math.inf else "[" + _number(a, digits, lang))
            + ("; " if language(lang) == "ru" else ", ")
            + ("∞)" if b == math.inf else _number(b, digits, lang) + "]")
            for a, b in parts
        )
        or "∅"
    )


@dataclass(frozen=True)
class Effect:
    """A single estimate with uncertainty, diagnostics and replay metadata.

    Examples
    --------
    >>> Effect("obs.ipw", "orders", "ATE", Interval(2, 0, 4)).summary("en")
    'orders. Causality is unproven. Group difference 2'
    """

    method: str
    outcome: str
    estimand: str
    absolute: Interval
    relative: Interval | None = None
    total: Interval | None = None
    observed: float | None = None
    counterfactual: float | None = None
    se: float | None = None
    p_value: float | None = None
    level: float = 0.95
    inference: str = ""
    n: Mapping[str, int] = field(default_factory=dict)
    claim: Claim = Claim.ASSOCIATION
    assumptions: tuple[str, ...] = ()
    checks: tuple[Check, ...] = ()
    tables: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    influence: NDArray[np.float64] | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("absolute", "relative", "total"):
            if (interval := getattr(self, name)) is not None:
                object.__setattr__(self, name, Interval(*map(_plain, interval)))
        for name in ("observed", "counterfactual", "se", "p_value"):
            object.__setattr__(self, name, _plain(getattr(self, name)))
        claim = Claim(self.claim)
        if self.method.startswith(("obs.", "series.", "explain.", "iv.")):
            assignment = self.meta.get("assignment", "random" if claim == Claim.CAUSAL else "")
            claim = decide_claim(self.method, assignment, self.checks, estimate=self.absolute.value)
        elif _failed(self.checks):
            claim = Claim.ASSOCIATION
        object.__setattr__(self, "claim", claim)

    @property
    def iroas(self) -> Interval | None:
        """Incremental revenue per incremental spend, if bounded."""
        values = self.meta.get("iroas")
        return None if values is None else Interval(*values)

    def with_checks(self, *checks: Check) -> Effect:
        """Append diagnostics and downgrade invalid causal claims."""
        return replace(self, checks=(*self.checks, *checks))

    def summary(self, lang: str | None = None) -> str:
        """Round to two significant digits of the standard error, or state the p-value."""
        locale = language(lang)
        if self.method.startswith("qte."):
            label = f"{self.outcome} ({self.estimand})"
            if self.inference == "bounds":
                return f"{label}. " + tr("qte.bounds", locale, **_rounded(self.absolute, locale))
        else:
            label = self.outcome
        digits = _digits(self.se)
        estimate = _number(self.absolute.value, digits, locale)
        if self.se is not None:
            estimate += " ± " + _number(self.se, digits, locale)
        elif self.p_value is not None:
            estimate += ", p = " + _number(float(f"{self.p_value:.2g}"), None, locale)
        if "ar" in self.meta:
            line = self._ar_summary(locale, estimate)
        else:
            line = f"{label}. {tr('claim.' + self.claim, locale)} {estimate}"
        notes = [
            c.text(locale)
            for c in self.checks
            if c.params.get("summary") and not ("ar" in self.meta and c.id == "iv.weak")
        ]
        return "\n".join([line, *notes])

    def _ar_set(self, lang: str) -> str:
        """Render the complete confidence set without taking its convex hull."""
        return _format_ar(self.meta["ar"], lang)

    def _ar_summary(self, lang: str, estimate: str | None = None) -> str:
        weak = next((c.text(lang) for c in self.checks if c.id == "iv.weak"), "")
        label = "iv.coefficient" if self.claim == Claim.ASSOCIATION else "claim." + self.claim
        outcome = f"{self.outcome}. " if estimate is not None else ""
        estimate = estimate or _number(self.absolute.value, None, lang)
        inference = self.inference or "Anderson-Rubin"
        return " ".join(
            filter(
                None,
                [
                    weak,
                    outcome + tr(label, lang),
                    estimate,
                    f"· {inference} {_localized(self.level * 100, 'g', lang)}% {self._ar_set(lang)}",
                ],
            )
        )

    def to_frame(self) -> pd.DataFrame:
        """Return a single row suitable for comparison across outcomes."""
        return pd.DataFrame([self._frame_row()])

    def _frame_row(self) -> dict[str, Any]:
        row = {
            name: getattr(self, name)
            for name in (
                "method",
                "outcome",
                "estimand",
                "observed",
                "counterfactual",
                "se",
                "p_value",
                "level",
                "inference",
            )
        }
        row["claim"] = self.claim.value
        for name in ("absolute", "relative", "total"):
            interval = getattr(self, name)
            for k in Interval._fields:
                row[name if k == "value" else f"{name}_{k}"] = (
                    None if interval is None else getattr(interval, k)
                )
        return row

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe object including tables and unit contributions."""
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        result["claim"] = self.claim.value
        for name in ("absolute", "relative", "total"):
            if result[name] is not None:
                result[name] = result[name]._asdict()
        result["checks"] = [vars(check) for check in self.checks]
        result["assumptions"] = list(self.assumptions)
        return {key: encode(value) for key, value in result.items()}

    def to_json(self) -> str:
        """Serialize to standards-compliant JSON, including unbounded intervals."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str) -> Effect:
        """Read a result serialized by :meth:`to_json`."""
        result = json.loads(raw, object_hook=decode)
        for name in ("absolute", "relative", "total"):
            if result.get(name) is not None:
                result[name] = Interval(**result[name])
        result["checks"] = tuple(
            _TippingCheck(**c) if "estimate" in c else Check(**c) for c in result.get("checks", ())
        )
        result["assumptions"] = tuple(result.get("assumptions", ()))
        return cls(**result)

    def plot(self, kind: str | None = None) -> Any:
        """Plot a named result table or the point estimate and interval."""
        try:
            plt = import_module("matplotlib.pyplot")
        except ImportError as exc:
            raise MissingExtra(tr("plot.missing")) from exc
        if kind or self.tables:
            name = kind or next(iter(self.tables))
            return self.tables[name].plot()
        _, ax = plt.subplots()
        value, low, high = self.absolute
        ax.hlines(0, low, high)
        ax.scatter([value], [0])
        ax.set_yticks([0], [self.outcome])
        return ax


class EffectTable(Sequence[Effect]):
    """An ordered collection of estimates across outcomes or methods."""

    def __init__(self, effects: Iterable[Effect]) -> None:
        self.effects = tuple(effects)

    @overload
    def __getitem__(self, i: int) -> Effect: ...

    @overload
    def __getitem__(self, i: slice) -> EffectTable: ...

    def __getitem__(self, i: int | slice) -> Effect | EffectTable:
        if isinstance(i, slice):
            return EffectTable(self.effects[i])
        return self.effects[i]

    def __len__(self) -> int:
        return len(self.effects)

    def summary(self, lang: str | None = None) -> str:
        """Summarize each outcome in order."""
        return "\n".join(e.summary(lang) for e in self)

    def to_frame(self) -> pd.DataFrame:
        """Stack estimates without flattening intermediate result tables."""
        if not self:
            return pd.DataFrame()
        frame = pd.DataFrame([e._frame_row() for e in self])
        frame["p_value"] = frame["p_value"].astype(float)
        return frame

    def adjust(self, method: str = "holm") -> EffectTable:
        """Correct available p-values, retaining raw values in metadata.

        Holm (1979) takes the running maximum of (m - i + 1) p_(i)
        for valid null p-values under arbitrary dependence. BH assumes
        independence or positive dependence, BY allows arbitrary dependence.

        Examples
        --------
        >>> e = Effect("obs.ipw", "orders", "ATE", Interval(2, 0, 4), p_value=0.02)
        >>> EffectTable([e, e]).adjust()[0].p_value
        0.04
        """
        if method not in ("holm", "bh", "by"):
            raise ValueError(tr("adjust.unknown"))
        valid = [i for i, e in enumerate(self) if e.p_value is not None]
        if not valid:
            return self
        p = np.array([self[i].p_value for i in valid], dtype=float)
        if method == "holm":
            order = np.argsort(p)
            p[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
        else:
            from scipy.stats import false_discovery_control

            p = false_discovery_control(p, method=method)
        effects = list(self)
        for i, adjusted in zip(valid, p, strict=True):
            e = self[i]
            effects[i] = replace(
                e, p_value=float(adjusted), meta={**e.meta, "p_raw": e.p_value, "adjust": method}
            )
        return EffectTable(effects)
