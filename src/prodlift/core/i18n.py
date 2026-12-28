"""Load translations on demand, without importing numerical packages."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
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


def tr(key: str, lang: str | None = None, **params: Any) -> str:
    """Format a translation or display the original ID of a custom check."""
    template = messages(language(lang)).get(key)
    return key if template is None else template.format(**params)
