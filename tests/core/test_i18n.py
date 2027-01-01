"""Translation coverage and locale selection."""

import pytest

import prodlift as lift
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
