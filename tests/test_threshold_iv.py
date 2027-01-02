import numpy as np
import pandas as pd
import pytest

import prodlift as pl
from prodlift.core.i18n import _localized


def study(weak=False, **kw):
    rng = np.random.default_rng(11)
    x = rng.normal(size=1200)
    z = (x >= 0).astype(float)
    d = (rng.random(len(x)) < 0.2 + (0.01 if weak else 0.6) * z).astype(float)
    df = pd.DataFrame({"x": x, "z": z, "d": d, "y": 2 * d + rng.normal(size=len(x))})
    return pl.Study(
        pl.CrossSection(df, "y", **kw),
        question="Outcome?",
        assignment="instrument" if "instruments" in kw else "threshold",
    )


def test_threshold():
    for kw in ({}, {"running": "x"}, {"running": "x", "cutoff": np.nan}):
        assert not study(**kw).plan().executable
    s = study(running="x", cutoff=0)
    assert s.plan().recommended == "rdd.sharp"
    s.declare("rdd.sharp")
    assert s.run().effect
    assert "у порога" in s.report(lang="ru")
    assert "at the cutoff" in s.report(lang="en")
    assert study(running="x", cutoff=0, treatment="d").plan().recommended == "rdd.fuzzy"


@pytest.mark.parametrize("method", ["iv.tsls", "iv.liml", "iv.dml_iivm", "iv.dml_pliv"])
def test_encouragement(method):
    s = study(treatment="d", instruments=("z",))
    reason = "Only enrollment unlocks access"
    for params in (
        {"exclusion": reason},
        {"assume_exclusion": True},
        {"assume_exclusion": True, "exclusion": reason},
    ):
        s.declare(method, **params)
        e = s.run().effect
        assert e.claim == ("causal_if" if len(params) == 2 else "association")
    for lang, words in [
        ("en", ("compliers", "user assumes", "cannot verify")),
        ("ru", ("отклик", "пользователя", "нельзя")),
    ]:
        report = s.report(lang=lang, format="html")
        share = _localized(e.meta["complier_share"], ".1%", lang)
        assert all(w in report for w in (*words, reason, share))
    s = study(True, treatment="d", instruments=("z",))
    s.declare(method, **params)
    assert s.run().effect.claim == "association"
    assert s.report(lang="en").startswith("# Weak instrument")
    assert s.report(lang="ru").startswith("# Слабый инструмент")


@pytest.mark.parametrize("example", ["threshold", "encouragement"])
def test_examples(example, tmp_path):
    import runpy

    s = runpy.run_path(f"examples/{example}.py")["run"](tmp_path)
    html = (tmp_path / f"{example}.html").read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") and "<script src=" not in html
    assert s.result.effect.meta["version"] == pl.__version__
    assert s.result.effect.claim == "causal_if"
    assert [event["event"] for event in s.journal.events] == ["create", "declare", "run"]
    assert (tmp_path / f"{example}.jsonl").is_file()
    if example == "encouragement":
        assert "user assumes" in html and "cannot verify" in html
        assert "пользователя" in s.report(lang="ru") and "нельзя" in s.report(lang="ru")


def test_missing_and_unsupported_designs():
    for kw in (
        {"instruments": ()},
        {"instruments": ("z",)},
        {"instruments": ("z",), "treatment": "d", "cluster": "x"},
    ):
        s = study(**kw)
        assert not s.plan().executable
        s.declare("iv.tsls")
        with pytest.raises(pl.DataProblem):
            s.run()
    s = study(running="x")
    s.declare("rdd.sharp")
    with pytest.raises(pl.DataProblem):
        s.run()


def test_shift_share_protocol():
    s = study(treatment="d", instruments=())
    s.declare("iv.shift_share", shares=np.repeat(np.eye(20), 60, axis=0), shocks=np.arange(20))
    assert s.run().effect.claim == "association"
    assert "Effective number of shocks" in s.report(lang="en")


def test_kink_requires_explicit_cutoff():
    s = study(running="x")
    s.declare("rdd.kink")
    with pytest.raises(pl.DataProblem):
        s.run()
    valid = study(running="x", cutoff=0)
    assert valid.plan().recommended == "rdd.sharp"
    valid.declare("rdd.kink")
    assert valid.run().effect


def test_shift_share_rejects_threshold():
    s = study(treatment="d", running="x", cutoff=0)
    s.declare("iv.shift_share", shares=np.repeat(np.eye(20), 60, axis=0), shocks=np.arange(20))
    with pytest.raises(pl.DataProblem):
        s.run()


@pytest.mark.parametrize("values", [("a", "b"), ("inf", "1"), ("nan", "1")])
def test_iv_plan_rejects_invalid_treatment(values: tuple[str, str]) -> None:
    df = pd.DataFrame({"d": values * 50, "z": [0, 1] * 50, "y": range(100)})
    cs = pl.CrossSection(df, "y", "d", instruments=("z",))
    s = pl.Study(cs, question="Outcome?", assignment="instrument")
    plan = s.plan()
    assert not plan.executable
    assert plan.recommended is None
