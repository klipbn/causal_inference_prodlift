"""Client models are recorded by class name, so a replay needs the objects again."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.refute import run
from prodlift.stats.linear import Ridge
from prodlift.stats.logit import Logit
from tests.compare import same


def rows(instrument: bool = False) -> lift.CrossSection:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    z = rng.integers(0, 2, 400)
    d = rng.binomial(1, 1 / (1 + np.exp(-x[:, 0]))) if not instrument else None
    if d is None:
        d = rng.binomial(1, np.where(z == 1, 0.85, 0.15))
    frame = pd.DataFrame(
        {
            "y": x @ [1, 0.5] + 2 * d + rng.normal(size=400),
            "d": d,
            "z": z,
            "a": x[:, 0],
            "b": x[:, 1],
            "placebo": x[:, 0] + rng.normal(size=400),
        }
    )
    return lift.CrossSection(frame, "y", "d", ("a", "b"), ("z",) if instrument else ())


MODELS = {
    "obs.dml_plr": {"outcome_model": Ridge(), "treatment_model": Ridge()},
    "obs.dml_irm": {"outcome_model": Ridge(), "propensity_model": Logit()},
    "obs.aipw": {"outcome_model": Ridge(), "propensity_model": Logit()},
    "iv.dml_pliv": {"outcome_model": Ridge(), "instrument_model": Ridge()},
    "iv.dml_iivm": {"treatment_model": Ridge(), "instrument_model": Logit()},
    "uplift.learner": {"outcome_model": Ridge(), "propensity": Logit(), "effect_model": Ridge()},
}


def fit(name: str, **options: object) -> tuple[lift.Effect, lift.CrossSection]:
    data = rows(name.startswith("iv."))
    family, _, method = name.partition(".")
    result = getattr(getattr(lift, family), method)(data, repeats=1, **options)
    return getattr(result, "effect", result), data


@pytest.mark.parametrize("name", MODELS)
def test_replay_asks_for_models(name: str) -> None:
    models = MODELS[name]
    effect, data = fit(name, **models)
    for known in (effect, lift.Effect.from_json(effect.to_json())):
        with pytest.raises(lift.DataProblem) as error:
            lift.rerun(known, data)
        assert all(key in str(error.value) for key in models)
        assert same(lift.rerun(known, data, **models).absolute, effect.absolute)
    partial = dict(list(models.items())[1:])
    with pytest.raises(lift.DataProblem, match=next(iter(models))):
        lift.rerun(effect, data, **partial)


@pytest.mark.parametrize("name", MODELS)
def test_refutation_uses_supplied_models(name: str) -> None:
    models = MODELS[name]
    effect, data = fit(name, **models)
    tests = ["placebo_outcome", "noise_covariate"]
    skipped = run(effect, data, tests, placebo_outcome="placebo").checks
    assert [c.status for c in skipped] == ["skip", "skip"]
    for lang in ("en", "ru"):
        assert "models" in skipped[0].text(lang) and next(iter(models)) in skipped[0].text(lang)
    checks = run(effect, data, tests, placebo_outcome="placebo", models=models).checks
    assert {c.status for c in checks} <= {"pass", "fail"} and checks[1].status == "pass"
    default, _ = fit(name)
    assert same(checks, run(default, data, tests, placebo_outcome="placebo").checks)


def test_gates_replay_asks_for_the_score() -> None:
    data = rows()
    model = lift.uplift.learner(data, repeats=1)
    effect = lift.uplift.gates(data, model, 2, repeats=3)[0]
    with pytest.raises(lift.DataProblem, match="score"):
        lift.rerun(effect, data)
    assert same(lift.rerun(effect, data, score=model).absolute, effect.absolute)


def test_study_keeps_declared_models() -> None:
    study = lift.Study(rows(), question="Lift?", assignment="self_selected")
    study.declare("obs.dml_plr", **MODELS["obs.dml_plr"], repeats=1)
    study.run()
    checks = study.refute(["noise_covariate", "placebo_outcome"], placebo_outcome="placebo").checks
    assert checks[0].status == "pass" and checks[1].status in ("pass", "fail")


@pytest.mark.parametrize("name", MODELS)
def test_model_without_fit_is_rejected(name: str) -> None:
    for key in MODELS[name]:
        with pytest.raises(lift.DataProblem, match=rf"\b{key}\b"):
            fit(name, **{key: "Ridge"})
