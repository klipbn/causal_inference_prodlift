"""Translation coverage and locale selection."""

import re

import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.checks import Check, power_check
from prodlift.core.i18n import messages, tr


def test_keys_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert messages("ru").keys() == messages("en").keys()
    monkeypatch.delenv("PRODLIFT_LANG", raising=False)
    monkeypatch.setattr(lift.options, "lang", None)
    key = "check.weak"
    assert tr(key) == tr(key, "en")
    monkeypatch.setenv("PRODLIFT_LANG", "ru")
    assert tr(key) == tr(key, "ru") != tr(key, "en")
    lift.options.lang = "en"
    assert tr(key) == tr(key, "en") != tr(key, "ru")


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_notes_follow_any_punctuation(lang: str) -> None:
    density = {"p_value": 0.4, "repeat_share": 0.0}
    low = power_check("rdd.density", violated=False, power=0.2, statistic=1.0, params=density)
    unknown = power_check("rdd.density", violated=False, power=None, statistic=1.0, params=density)
    for check in (low, unknown):
        assert ".." not in check.text(lang)
    assert low.text(lang).endswith(tr("check.weak", lang))
    assert unknown.text(lang).endswith(tr("check.unknown_power", lang))


def test_russian_numbers() -> None:
    """A Russian number takes a comma, so a semicolon separates the limits."""
    for key, template in messages("ru").items():
        params = dict.fromkeys(re.findall(r"{(\w+)", template + messages("en")[key]), 0.25)
        if params:
            text = tr(key, "ru", **params).replace("arXiv:2102.13647", "")
            assert not re.search(r"\d\.\d|\d,\d+, \d", text), key
            assert not re.search(r"\d,\d", tr(key, "en", **params)), key


def test_numbers_follow_the_language() -> None:
    strong = Check("iv.strong", "pass", statistic=705.0, threshold=23.109)
    assert "705.00 ≥ 23.109" in strong.text("en")
    assert "705,00 ≥ 23,109" in strong.text("ru")
    region = lift.iv.IntervalSet(((-float("inf"), -1.5), (2.123456789, 3)))
    assert "(-∞, -1.5] ∪ [2.12346, 3]" in region.summary("en")
    assert "(-∞; -1,5] ∪ [2,12346; 3]" in region.summary("ru")
    geo = lift.geo.GeoDesign((1,), (2,), 0.0625, 0.05, 4, 4)
    grid = lift.did.HonestResult(pd.DataFrame(), 0.5)
    switch = lift.switchback.design(28 * 24, 4, 1)
    rates = pd.DataFrame({"device": ["phone", "laptop"], "ctr": [2.5, 6.5], "views": [4, 6]})
    parts = lift.explain.kitagawa(rates, rates.assign(views=[7, 3]), "device", "ctr", "views")
    for result in (geo, grid, switch, parts):
        assert not re.search(r"\d,\d", result.summary("en"))
        assert not re.search(r"\d\.\d", result.summary("ru"))
    assert "6.25%" in geo.summary("en") and "6,25%" in geo.summary("ru")
    assert "-1.2" in parts.summary("en") and "-1,2" in parts.summary("ru")
