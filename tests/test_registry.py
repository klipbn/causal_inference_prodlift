"""Evidence checks use repository files only in tests."""

import ast
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core import registry
from prodlift.core.i18n import messages

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "research/golden/golden.json").read_text(encoding="utf-8"))["values"]


def check_coverage(path: str) -> None:
    filename, sep, name = path.partition("::")
    base = (ROOT / "tests/coverage").resolve()
    assert sep and re.fullmatch(r"(?:\w+/)*test_\w+\.py", filename)
    file = (base / filename).resolve()
    assert file.is_relative_to(base) and file.is_file()
    assert name.startswith("test_") and any(
        isinstance(node, ast.FunctionDef) and node.name == name
        for node in ast.parse(file.read_text(encoding="utf-8")).body
    )


def check_spec(spec: registry.MethodSpec) -> None:
    assert spec.kind in {"estimator", "model", "diagnostic"}
    assert spec.tier in {"experimental", "validated", "certified"}
    if spec.tier == "certified":
        assert spec.golden
    if spec.tier != "experimental":
        assert spec.coverage
    for key in spec.golden:
        value = GOLDEN
        for part in key.split("."):
            assert isinstance(value, dict) and part in value, key
            value = value[part]
        assert value is not None
    for path in spec.coverage:
        check_coverage(path)
    assert spec.references
    for ref in spec.references:
        assert re.fullmatch(
            r"doi:10\.\d{4,9}/\S+|arXiv:\d{4}\.\d{4,5}(?:v\d+)?|https://[\w.-]+/\S+", ref
        )
    for lang in ("en", "ru"):
        assert messages(lang).get(f"method.{spec.id}", "").strip()


def test_registry() -> None:
    frame = lift.methods()
    assert list(frame) == ["id", "kind", "tier", "needs", "designs", "references"]
    assert frame.id.is_unique
    for key in frame.id:
        spec = lift.method(key)
        check_spec(spec)
        obj = lift
        for part in key.split("."):
            obj = getattr(obj, part)
        assert obj is registry._functions[key]


@pytest.fixture
def example(monkeypatch):
    lift.methods()
    for name in ("_specs", "_functions"):
        monkeypatch.setattr(registry, name, getattr(registry, name).copy())

    @registry.method(
        id="demo.draw",
        needs=lift.Trial,
        estimands=("mean",),
        designs=("random",),
        assumptions=("iid",),
        references=("doi:10.1214/aos/1176344552",),
        tier="experimental",
    )
    def draw(data, scale, *, seed=0, **kwargs):
        y = data.data.y.to_numpy()
        point = float(
            np.random.default_rng(seed).choice(y, len(y)).mean() * scale[0] + kwargs["shift"]
        )
        return lift.Effect(
            "demo.draw",
            "y",
            "mean",
            lift.Interval(point, point, point),
            meta={"params": {"scale": [99]}, "seed": -1, "extra": 1},
        )

    return draw


def test_replay(example):
    data = lift.Trial(
        pd.DataFrame({"y": [1, 3, 8, 12], "v": [0, 0, 1, 1]}), "v", 0, (lift.Mean("y", "y"),)
    )
    scale = [3]
    e = example(data, scale, seed=27, shift=5)
    scale.clear()
    assert e.meta["extra"] == 1 and e.meta["seed"] == 27
    assert e.meta["params"] == {"scale": [3], "shift": 5}
    assert lift.rerun(lift.Effect.from_json(e.to_json()), data).to_json() == e.to_json()
    other = lift.rerun(e, data, scale=[2], seed=7, shift=0)
    assert other.to_json() == example(data, [2], seed=7, shift=0).to_json()
    assert other.absolute != e.absolute
    conflicting = replace(e, meta={**e.meta, "params": {**e.meta["params"], "seed": 92}})
    assert lift.rerun(conflicting, data).to_json() == e.to_json()
    assert lift.rerun(conflicting, data, seed=9).meta["seed"] == 9
    assert lift.methods("demo", "experimental").id.tolist() == ["demo.draw"]
    assert lift.methods("demo", "certified").empty
    with pytest.raises(lift.DataProblem):
        lift.rerun(replace(e, method="demo.unknown"), data)
    with pytest.raises(lift.DataProblem):
        lift.rerun(replace(e, meta={"params": {"data": 42}}), data)


def test_evidence(example, monkeypatch):
    spec = lift.method("demo.draw")
    for lang in ("en", "ru"):
        monkeypatch.setitem(messages(lang), "method.demo.draw", lang)
    check_spec(spec)
    check_coverage("test_contract_ratio.py::test_denominator_weighted_ratio")
    assert spec not in registry.candidates()
    eligible = replace(spec, tier="validated")
    assert eligible not in registry.candidates()
    monkeypatch.setitem(registry._specs, spec.id, eligible)
    assert eligible in registry.candidates()
    monkeypatch.setitem(registry._specs, spec.id, spec)
    for changes in (
        {
            "tier": "certified",
            "coverage": ("test_contract_ratio.py::test_denominator_weighted_ratio",),
        },
        {"tier": "validated"},
        {"references": ("doi:fake",)},
        {"golden": ("absent",)},
        {"coverage": ("test_contract_ratio.py::test_absent",)},
        {"coverage": ("../test_registry.py::test_registry",)},
    ):
        with pytest.raises(AssertionError):
            check_spec(replace(spec, **changes))


def test_discovery(tmp_path, monkeypatch):
    lift.methods()
    for name in ("_specs", "_functions"):
        monkeypatch.setattr(registry, name, getattr(registry, name).copy())
    monkeypatch.setattr(lift, "__path__", [str(tmp_path), *lift.__path__])
    (tmp_path / "tutorial.py").write_text(
        """
from prodlift.core.registry import method
@method(id="tutorial.check",needs=list,kind="diagnostic")
def check(a,b,/): return a+b
@method(id="tutorial.model",needs=list,kind="model")
def model(*, x): return x
def unregistered(): pass
""",
        encoding="utf-8",
    )
    try:
        (tmp_path / "unused.py").write_text(
            "raise AssertionError('unrelated module loaded')", encoding="utf-8"
        )
        registry._discover(tmp_path)
        assert not any(s.id.startswith("tutorial.") for s in registry.candidates())
        assert lift.methods("tutorial").id.tolist() == ["tutorial.check", "tutorial.model"]
        assert lift.tutorial.check(1, 2) == 3 and lift.tutorial.model(x=4) == 4
    finally:
        sys.modules.pop("prodlift.tutorial", None)
        vars(lift).pop("tutorial", None)


def test_phase_eleven_catalog() -> None:
    expected = {
        "longterm.maturity": "validated",
        "longterm.ppi": "validated",
        "longterm.surrogate_index": "experimental",
        "mediation.natural": "validated",
        "qte.effect": "validated",
        "qte.changes_in_changes": "validated",
        "explain.lmdi": "certified",
        "explain.shapley": "certified",
        "explain.kitagawa": "certified",
        "explain.segments": "validated",
    }
    actual = {}
    for family in ("longterm", "mediation", "qte", "explain"):
        for row in lift.methods(family).itertuples():
            actual[row.id] = row.tier
            assert callable(getattr(getattr(lift, family), row.id.split(".")[1]))
    assert actual == expected


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_accounting_reports(lang: str) -> None:
    a = pd.DataFrame({"g": np.arange(100) % 2, "r": np.ones(100)})
    b = a.assign(r=1 + a.g)
    x, y = {"x": 1, "y": 3}, {"x": 2, "y": 4}
    reports = [
        lift.explain.lmdi(x, y, list(x)),
        lift.explain.shapley(x, y, lambda d: d["x"] * d["y"]),
        lift.explain.kitagawa(a.head(2).assign(w=1), b.head(2).assign(w=2), "g", "r", "w"),
        lift.explain.segments(a, b, "g", "r"),
        lift.explain.segments(a, a, "g", "r"),
    ]
    assert not reports[-2].table.empty and reports[-1].table.empty
    for report in reports:
        assert report.claim == "accounting"
        summary = report.summary(lang).casefold()
        assert ("изменение" if lang == "ru" else "change") in summary
        assert not re.search(r"из[-‑– ]за|причин|эффект|caus|effect|due to|reason", summary)


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_phase_eleven_examples(lang: str, capsys: pytest.CaptureFixture[str]) -> None:
    import runpy

    for script, numbers in [
        ("attribution_lag", ("4.00%", "10.00%", "+6.00")),
        ("why_ctr_dropped", ("4.40%", "3.30%", "-1.10", "-1.20", "+0.10")),
    ]:
        main = runpy.run_path(str(ROOT / "examples" / f"{script}.py"))["main"]
        main(lang)
        output = capsys.readouterr().out
        shown = [n.replace(".", ",") if lang == "ru" else n for n in numbers]
        assert all(number in output for number in shown)
        assert ("п.п." if lang == "ru" else "pp") in output
        assert not re.search(r"из-за|причин|эффект|caus|effect|due to|reason", output.casefold())
