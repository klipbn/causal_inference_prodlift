"""Translation coverage and locale selection."""

import pytest

import prodlift as lift
from prodlift.core.checks import power_check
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
