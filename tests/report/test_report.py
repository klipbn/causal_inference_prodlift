import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

import prodlift as lift

HERE = Path(__file__).parent
BAD = '<script>alert("x")</script>'


def fixture() -> lift.Effect:
    return lift.Effect(
        "did.att_gt",
        "orders",
        "ATT",
        lift.Interval(2.0, 1.0, 3.0),
        se=0.51,
        claim=lift.Claim.CAUSAL_IF,
        meta={"version": "0.1.0.dev0"},
    )


def test_compatibility() -> None:
    raw = (HERE / "effect-0.1.0.dev0.json").read_text(encoding="utf-8").strip()
    assert lift.Effect.from_json(raw) == fixture()


@pytest.fixture(scope="module")
def study() -> lift.Study:
    s = lift.Study(
        lift.sim.panel(16, 7, start=4, treated=4, staggered=False).data,
        question=BAD,
        assignment="staged",
        decision=lift.Decision(2, 5),
    )
    s.declare("did.att_gt")
    s.run()
    return s


@pytest.mark.parametrize("lang", ["ru", "en"])
@pytest.mark.parametrize("code", ["ship", "stop", "more_data", "no_claim"])
def test_snapshot(study, lang, code, monkeypatch, tmp_path):
    e = fixture()
    if code == "no_claim":
        e = replace(e, claim=lift.Claim.ASSOCIATION)
    decision = lift.Decision(2, 5, cost={"stop": 40, "more_data": 20}.get(code, 0))
    money = lift.decide.money(e, decision)
    verdict = lift.decide.verdict(e, money, decision)
    assert verdict.code == code
    monkeypatch.setattr(study, "decision", decision)
    monkeypatch.setattr(
        study, "_result", replace(study.result, effect=e, money=money, verdict=verdict)
    )
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    path = tmp_path / "out.html"
    html = study.report(path, format="html", lang=lang)
    md = study.report(lang=lang)
    doc = json.loads(study.report(format="json", lang=lang))
    assert html == path.read_text(encoding="utf-8") and BAD not in html and "&lt;script&gt;" in html
    assert "<img" not in html and "http" not in html
    assert doc["summary"] in html and md.startswith("# " + doc["summary"])
    assert doc["verdict"] == code
    if code == "no_claim":
        assert ("эффект" if lang == "ru" else "effect") not in md.lower()
    assert ("2,00 [1,00 – 3,00]" if lang == "ru" else "2.00 [1.00 – 3.00]") in doc["summary"]
    md = md.replace(study.data.fingerprint(), "<fingerprint>")
    for event in study.journal.events:
        md = md.replace(event["time"], "<time>").replace(event["previous"], "<previous>")
    assert md == (HERE / f"{code}-{lang}.md").read_text(encoding="utf-8")


def test_real_report(study, monkeypatch):
    e = study.result.effect
    assert e.method in study.report() and study.data.fingerprint() in study.report()
    path = pd.DataFrame({"time": [1, 2], "observed": [1, 3], "counterfactual": [1, 1]})
    event = pd.DataFrame({"event": [0, 1], "att": [1, 2], "low": [0, 1], "high": [2, 3]})
    e = replace(e, outcome=BAD, meta={"params": {BAD: BAD}}, tables={"path": path, "event": event})
    monkeypatch.setattr(study, "_result", replace(study.result, effect=e))
    html = study.report(format="html")
    assert BAD not in html and html.count("&lt;script&gt;") >= 4
    from importlib.util import find_spec

    assert html.count("data:image/png;base64,") == (3 if find_spec("matplotlib") else 0)


def test_unavailable():
    s = lift.Study(lift.sim.panel(12, 5, start=3).data, question="?", assignment="threshold")
    with pytest.raises(lift.DataProblem):
        s.report()
    assert s.run().effect is None
    assert json.loads(s.report(format="json"))["verdict"] == "no_claim"


def test_refuted_and_multiple_specifications() -> None:
    p = lift.sim.panel(
        20, 12, start=8, treated=10, staggered=False, anticipation=2, effect=100
    ).data
    s = lift.Study(p, question="Change?", assignment="staged", decision=lift.Decision(1, 1))
    s.declare("did.twfe")
    s.run()
    check = s.refute(["placebo_time"]).checks[0]
    s.explore("did.att_gt")
    doc = json.loads(s.report(format="json", lang="ru"))
    assert doc["verdict"] == "no_claim"
    assert check.text("ru") in str(doc)
    assert "Посчитано спецификаций · 2" in str(doc)
    s.journal.append("refute", p, "did.twfe", {"tests": ["Эффект", "effect"]})
    for fmt in ("md", "html", "json"):
        assert "эффект" not in s.report(format=fmt, lang="ru").lower()


def test_estimate_only() -> None:
    s = lift.Study(
        lift.sim.panel(16, 7, start=4, treated=4, staggered=False).data,
        question="Change?",
        assignment="staged",
    )
    s.declare("did.att_gt", aggregate="event")
    assert "event" in s.run().effect.tables
    doc = json.loads(s.report(format="json", lang="en"))
    assert doc["verdict"] is None and "Net proceeds" not in doc["sections"]
    assert "95%" in doc["summary"]
    with pytest.raises(lift.DataProblem):
        s.report(format="pdf")


def test_five_specifications(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    p = lift.sim.panel(20, 12, start=8, treated=10, staggered=False).data
    p.data["private"] = "hidden-observation"
    s = lift.Study(p, question="Change?", assignment="staged")
    s.declare("did.twfe")
    s.run()
    for level in (0.8, 0.85, 0.9, 0.99):
        s.explore("did.twfe", level=level)
    assert s.journal.specifications == 5
    events = s.journal.events
    assert len(events) == 7
    for fmt in ("md", "html", "json"):
        report = s.report(format=fmt)
        assert "0.85" in report and "hidden-observation" not in report
        assert all(event["time"] in report for event in events)
    assert json.loads(s.report(format="json"))["journal"] == events
    s.journal.append(
        "refute", p, "did.twfe", {"tests": [BAD, "/tmp/private.csv", r"C:\private.csv"]}
    )
    html = s.report(format="html")
    assert "&lt;script&gt;" in html.split("<details>")[1].split("</details>")[0]
    assert BAD not in html
    for fmt in ("md", "html", "json"):
        assert "private.csv" not in s.report(format=fmt)


@pytest.mark.parametrize("fmt", ["md", "html", "json"])
def test_nested_config_paths(fmt, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    p = lift.sim.panel(16, 7, start=4, treated=4, staggered=False).data
    question = "Сравнить /public/example?"
    s = lift.Study(p, question=question, assignment="staged")
    s.declare("did.twfe")
    s.run()
    public = ["выручка/заказы", "1/2", "did.twfe", "https://example.org/reports/1"]
    paths = ["(/tmp/private.csv)", "'/var/private.csv'", r"[\private.csv]", "file:///private.csv"]
    paths.append("https://example.org/reports/1,(/tmp/private.csv)")
    paths.extend(["-o/tmp/private.csv", "-I/var/private.csv", "--output=/tmp/private.csv"])
    params = {"tests": [paths[0], {"[/private.csv]": paths[1:]}, *public]}
    s.journal.append("refute", p, "did.twfe", params)
    report = s.report(format=fmt)
    assert "private.csv" not in report
    assert question in report
    assert all(item in report for item in public)
    assert s.journal.events[-1]["params"] == params


def test_alternative_keeps_its_warning():
    """A narrow alternative interval must not look as solid as the main one."""
    p = lift.sim.panel(28, 20, start=12, effect=6, treated=3, staggered=False, seed=11).data
    s = lift.Study(p, question="Did it work?", assignment="staged")
    s.declare("synth.sdid", robustness=["did.att_gt"])
    assert not any(c.id == "did.few_clusters" for c in s.run().effect.checks)
    for lang, text in (
        ("en", "Warning · Expect a 95%"),
        ("ru", "Предупреждение · Интервал на 95%"),
    ):
        assert f"did.att_gt · {text}" in s.report(lang=lang)
        assert text in s.report(format="html", lang=lang)
