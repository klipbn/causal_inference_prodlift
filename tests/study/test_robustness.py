"""A failed alternative must not hide the declared result, and declarations are checked early."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core import registry
from tests.compare import same


def panel() -> lift.Panel:
    return lift.sim.panel(24, 10, start=6, treated=10, staggered=False, seed=2).data


def study(**changes: object) -> lift.Study:
    options = {"question": "Change?", "assignment": "staged", "decision": lift.Decision(2, 5)}
    return lift.Study(panel(), **{**options, **changes})


def test_failed_alternative_keeps_the_primary_result() -> None:
    s = study(lang="en")
    s.declare("did.att_gt", robustness=["did.two_by_two", "did.imputation"])
    result = s.run()
    assert same(result.effect.absolute, lift.did.att_gt(panel()).absolute)
    assert [e.method for e in result.robustness] == ["did.imputation"]
    assert result.money is not None and result.verdict is not None and not result.exploratory
    check = next(c for c in result.effect.checks if c.id == "study.robustness")
    assert check.status == "warn" and not check.critical
    assert check.params["method"] == "did.two_by_two"
    assert "did.two_by_two" in check.text("en") and check.text("en") != check.text("ru")
    assert "did.two_by_two" in s.report() and "did.two_by_two" in s.report(lang="ru")
    events = [e for e in s.journal.events if e["event"] == "run"]
    assert [e["method"] for e in events] == ["did.att_gt", "did.two_by_two", "did.imputation"]
    assert events[1]["params"]["status"] == "failed"
    assert s.journal.specifications == 3 and s.verify(s.journal, s.data).status == "pass"


def test_missing_extra_in_an_alternative(monkeypatch: pytest.MonkeyPatch) -> None:
    def absent(data: lift.Panel) -> None:
        raise lift.core.errors.MissingExtra("Install prodlift[demo].")

    s = study()
    s.declare("did.att_gt", robustness=["did.imputation"])
    monkeypatch.setitem(registry._functions, "did.imputation", absent)
    result = s.run()
    assert result.effect is not None and len(result.robustness) == 0
    assert any("prodlift[demo]" in c.text() for c in result.effect.checks)


@pytest.mark.parametrize(
    ("method", "robustness", "params", "name"),
    [
        ("did.continuous", (), {}, "dose"),
        ("did.att_gt", ("did.continuous",), {}, "dose"),
        ("did.att_gt", (), {"contrl": "never"}, "contrl"),
    ],
)
def test_declaration_names_bad_arguments(
    method: str, robustness: tuple[str, ...], params: dict[str, str], name: str
) -> None:
    s = study()
    with pytest.raises(lift.DataProblem, match=rf"{name}"):
        s.declare(method, robustness=robustness, **params)
    assert s.protocol is None and [e["event"] for e in s.journal.events] == ["create"]


def test_exploration_names_bad_arguments() -> None:
    s = study()
    for params, name in (({}, "dose"), ({"dose": "x", "levels": 1}, "levels")):
        with pytest.raises(lift.DataProblem, match=name):
            s.explore("did.continuous", **params)
    assert s.journal.specifications == 0


def test_negative_control_is_a_valid_declaration() -> None:
    rng = np.random.default_rng(4)
    x, d = rng.normal(size=300), rng.integers(0, 2, 300)
    frame = pd.DataFrame({"x": x, "d": d, "y": x + d, "z": rng.normal(size=300)})
    s = lift.Study(
        lift.CrossSection(frame, "y", "d", ("x",)), question="?", assignment="self_selected"
    )
    s.declare("obs.aipw", negative_control="z")
    assert s.run().effect is not None


@pytest.mark.parametrize(("name", "start"), [("r.html", "<!doctype html>"), ("r.HTM", "<!doctype")])
def test_report_format_follows_the_file_name(tmp_path, name: str, start: str) -> None:
    s = study()
    s.run()
    text = s.report(tmp_path / name)
    assert text.startswith(start) and (tmp_path / name).read_text(encoding="utf-8") == text
    assert s.report(tmp_path / "r.md").startswith("#") and s.report().startswith("#")
    assert s.report(tmp_path / "r.json").startswith("{")
    assert s.report(tmp_path / "raw.html", format="md").startswith("#")


def test_alternatives_estimate_the_declared_metric_and_arm() -> None:
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"v": rng.integers(0, 3, 600), "x": rng.normal(size=600)})
    frame = frame.assign(a=frame.x + 0.5 * (frame.v == 2), b=rng.normal(size=600))
    metrics = (lift.Mean("b", "b", ("x",)), lift.Mean("a", "a", ("x",)))
    trial = lift.Trial(frame, "v", 0, metrics)
    s = lift.Study(trial, question="?", assignment="random")
    s.declare("experiment.mean", metric="a", variant=2, robustness=["experiment.cuped"])
    result = s.run()
    direct = lift.experiment.cuped(trial, metric="a", variant=2)
    assert same(result.robustness[0].absolute, direct.absolute) and result.effect.outcome == "a"
