"""Compare independent calculations, frozen transcripts and public API calls."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

import prodlift as pl

from .blind.input_data import prepare

ROOT = Path(__file__).with_name("blind")
GROUPS = sorted(p.parent.name for p in ROOT.glob("*/results.json"))


def original(group: str) -> dict[str, list[float]]:
    return json.loads((ROOT / group / "results.json").read_text(encoding="utf-8"))


def test_scope() -> None:
    keys = [k for group in GROUPS for k in original(group)]
    assert len(GROUPS) == 10 and len(keys) == len(set(keys)) == 53
    certified = set(pl.methods(tier="certified").id)
    assert {k for k in keys if not k.startswith("other:")} == certified
    assert {k[6:] for k in keys if k.startswith("other:")} < certified


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("blind")
    prepare(folder)
    return folder


def independent(group: str, tables: Path) -> dict[str, list[float]]:
    return runpy.run_path(str(ROOT / group / "reference.py"))["calculate"](tables)


@pytest.mark.slow
@pytest.mark.parametrize("group", GROUPS)
def test_replay(group: str, tables: Path) -> None:
    result = independent(group, tables)
    raw = original(group)
    assert raw.keys() == result.keys()
    for key, expected in raw.items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-8, atol=1e-12, err_msg=key)


@pytest.mark.slow
@pytest.mark.parametrize("group", GROUPS)
def test_public(group: str, tables: Path) -> None:
    from . import calls

    result = getattr(calls, group)(tables)
    raw = original(group)
    fresh = independent(group, tables)
    assert result.keys() == raw.keys() == fresh.keys()
    for key, expected in raw.items():
        name = key.removeprefix("other:")
        actual = np.asarray(result[key])
        assert actual.shape == (len(expected),) and np.isfinite(actual).all()
        gap = np.maximum(abs(actual - expected), abs(actual - fresh[key]))
        limit = 1e-6 * np.abs(expected)
        if name.startswith("synth."):
            limit[:] = 1e-3
        elif name == "series.structural":
            limit[:] = [0.01, 0.01, 0.001]
        elif name == "did.honest":
            limit[:4] = 0.001
        elif name == "rdd.sharp":
            limit[:] = 0.0001
        print(key, actual[0], gap.max())
        assert (gap <= limit).all(), (key, actual, expected, gap, limit)
