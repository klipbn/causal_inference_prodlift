"""Verify the live public API against the reviewed baseline."""

import inspect
from pathlib import Path

import pytest

import prodlift as lift
from tools.api_snapshot import snapshot, verify


def test_api() -> None:
    verify(snapshot())


def test_signature_change(monkeypatch: pytest.MonkeyPatch) -> None:
    target = lift.synth.sdid
    original = inspect.signature(target)
    changed = [
        p.replace(default=0.91) if p.name == "level" else p for p in original.parameters.values()
    ]
    monkeypatch.setattr(
        target, "__signature__", original.replace(parameters=changed), raising=False
    )
    with pytest.raises(AssertionError, match=r"synth\.sdid.*level.*0\.91"):
        verify(snapshot())


def test_old_effect() -> None:
    raw = Path(__file__).with_name("report").joinpath("effect-0.1.0.dev0.json")
    effect = lift.Effect.from_json(raw.read_text(encoding="utf-8"))
    assert effect.meta["version"] == "0.1.0.dev0"
    assert effect.absolute == lift.Interval(2, 1, 3)
    assert lift.Effect.from_json(effect.to_json()) == effect


def test_registry_exports() -> None:
    current = snapshot()
    for method in lift.methods().id:
        assert current[f"prodlift.{method}"].startswith("(")


def test_class_method_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(lift.dag.Graph, "d_separated")
    with pytest.raises(AssertionError, match=r"dag\.Graph\.d_separated.*now None"):
        verify(snapshot())


def test_numpy_unconstrained_shape_alias() -> None:
    from typing import Any

    import numpy as np

    from tools.api_snapshot import annotation

    old = np.ndarray[Any, np.dtype[np.float64]]
    current = np.ndarray[tuple[Any, ...], np.dtype[np.float64]]
    assert annotation(old) == annotation(current) == "NDArray[float64]"
    assert annotation(old) != annotation(np.ndarray[Any, np.dtype[np.int64]])
    assert annotation(old) != annotation(np.ndarray[tuple[int, int], np.dtype[np.float64]])
