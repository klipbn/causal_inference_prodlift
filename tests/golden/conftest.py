"""Reference values and comparison rules from research/04 §3."""

import json
import os
from collections.abc import Callable
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import prodlift as lift

_VALUES = json.loads(
    (Path(__file__).parents[2] / "research/golden/golden.json").read_text(encoding="utf-8")
)["values"]


def golden(path: str) -> Any:
    """Resolve a dotted reference, suggesting siblings at the first mistake."""
    value = _VALUES
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            keys = list(value) if isinstance(value, dict) else []
            raise KeyError(f"{path}: {part!r}, nearest {get_close_matches(part, keys, cutoff=0)}")
        value = value[part]
    return value


@pytest.fixture(name="golden")
def golden_fixture(request: pytest.FixtureRequest) -> Callable[[str], Any]:
    def lookup(path: str) -> Any:
        value = golden(path)
        if os.getenv("PRODLIFT_EVIDENCE"):
            request.node.user_properties.append(("reference", (path, value)))
        return value

    return lookup


def tolerance(kind: str, field: str = "effect", *, digits: int | None = None) -> dict[str, float]:
    """Return pytest.approx arguments. Supply printed precision for publications."""
    if kind == "published" and field != "honest_did":
        if digits is None:
            raise ValueError("Specify published decimal places")
        return {"abs": 10.0**-digits}
    return {
        "exact": {"effect": {"rel": 1e-6, "abs": 0.0}},
        "solver": {"effect": {"abs": 1e-3}, "weights": {"abs": 5e-3}},
        "published": {"honest_did": {"abs": 0.001}},
        "bandwidth": {"h": {"rel": 0.1, "abs": 0.0}, "effect": {"abs": 1e-4}},
        "mle": {"effect": {"abs": 1e-2}, "likelihood": {"abs": 1e-3}},
    }[kind][field]


@pytest.fixture
def dataset() -> Callable[[str], pd.DataFrame]:
    """Skip only transport failures outside required runs."""

    def fetch(name: str) -> pd.DataFrame:
        try:
            return lift.data.load(name)
        except ConnectionError:
            if os.getenv("PRODLIFT_REQUIRE_DATA") == "1":
                raise
            pytest.skip(f"Offline: {name}")

    return fetch
