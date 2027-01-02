"""Load translations on demand, without importing numerical packages."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from pathlib import Path
from string import Formatter
from typing import Any


@dataclass
class _Options:
    lang: str | None = None


options = _Options()


def language(lang: str | None = None) -> str:
    """Resolve call, application and environment preferences in that order."""
    value = lang or options.lang or os.environ.get("PRODLIFT_LANG") or "en"
    return "ru" if value.lower().split("-")[0].split("_")[0] == "ru" else "en"


@lru_cache(maxsize=2)
def messages(lang: str) -> dict[str, str]:
    """Read a bundled catalogue."""
    path = Path(__file__).parents[1] / "locale" / (language(lang) + ".json")
    result: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    return result


def _localized(value: float | Real, spec: str, lang: str | None = None) -> str:
    """Format a number. Russian groups digits with a space and takes a decimal comma."""
    text = format(value, spec)
    return text.replace(",", " ").replace(".", ",") if language(lang) == "ru" else text


class _Russian(Formatter):
    def format_field(self, value: Any, format_spec: str) -> str:
        if isinstance(value, Real):
            return _localized(value, format_spec, "ru")
        return str(super().format_field(value, format_spec))


def tr(key: str, lang: str | None = None, **params: Any) -> str:
    """Format a translation or display the original ID of a custom check."""
    locale = language(lang)
    template = messages(locale).get(key)
    if template is None:
        return key
    return _Russian().format(template, **params) if locale == "ru" else template.format(**params)
