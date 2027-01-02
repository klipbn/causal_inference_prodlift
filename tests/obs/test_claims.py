from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.stats.linear import Ridge


def sample():
    rng = np.random.default_rng(42)
    x, u, v = rng.normal(size=(3, 1000))
    d = rng.binomial(1, 1 / (1 + np.exp(-x)))
    return lift.CrossSection(
        pd.DataFrame({"x": x, "y": x + 2 * d + u, "d": d, "z": v + 3 * d}), "y", "d", ("x",)
    )


def test_claims():
    cs = sample()
    direct = lift.obs.aipw(cs)
    assert direct.claim == "association"
    study = lift.Study(cs, question="Impact?", assignment="self_selected")
    e = study.run().effect
    assert e.method == "obs.aipw" and e.claim == "causal_if"
    assert replace(e, meta={"assignment": "random"}).claim == "causal_if"
    for lang, word in [("en", "hidden"), ("ru", "скрыт")]:
        assert word in e.summary(lang).lower()
        assert word in study.report(lang=lang).lower()
    check = lift.obs.negative_control(cs, "z")
    assert check.critical and check.status == "fail"
    assert check.statistic == pytest.approx(lift.obs.aipw(replace(cs, outcome="z")).absolute.value)
    assert e.with_checks(check).claim == "association"


def test_protocol():
    study = lift.Study(sample(), question="Impact?", assignment="self_selected")
    study.declare(
        "obs.aipw", outcome_model=Ridge(), seed=np.int64(837), negative_control="z", trim=0.15
    )
    e = study.run().effect
    assert e.claim == "association"
    assert any(
        c.critical and c.status == "fail" and c.id == "obs.negative_control" for c in e.checks
    )
    assert study.journal.events[-1]["params"]["seed"] == 837
    assert lift.Effect.from_json(e.to_json()).claim == "association"
    for lang, word in [("en", "retained"), ("ru", "отсеч")]:
        assert word in study.report(lang=lang).lower()


def test_catalog():
    from pathlib import Path

    cs = sample()
    cs = replace(cs, data=cs.data.assign(y=(cs.data.y > 1).astype(float)))
    methods = lift.methods("obs")
    assert len(methods) == 10
    for name in methods.id:
        fn = getattr(lift.obs, name.split(".")[1])
        if name == "obs.negative_control":
            assert fn(cs, "z").status == "fail"
        else:
            e = fn(cs)
            assert np.isfinite(e.absolute.value) and e.claim == "association"
        for filename in ("README.md", "README.ru.md"):
            rows = (Path(__file__).parents[2] / filename).read_text(encoding="utf-8")
            assert rows.count(f"| [`{name}`](") == 1


def test_sensitivity_requires_result_for_current_estimate():
    from prodlift.core.checks import Check

    cs = sample()
    direct = lift.obs.aipw(cs)
    assert direct.with_checks(Check("sensitivity", "pass")).claim == "association"
    study = lift.Study(cs, question="Impact?", assignment="self_selected")
    e = study.run().effect
    result = next(c for c in e.checks if c.id == "sensitivity")
    imitation = Check("sensitivity", "pass", statistic=result.statistic, params=result.params)
    assert e.with_checks(imitation).claim == "causal_if"
    assert direct.with_checks(imitation).claim == "association"
    assert lift.Effect.from_json(e.to_json()).claim == "causal_if"
    assert replace(e, absolute=e.absolute._replace(value=-e.absolute.value)).claim == "association"
