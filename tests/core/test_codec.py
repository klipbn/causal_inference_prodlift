"""Labels accepted by the contracts survive a JSON round trip."""

import datetime as dt
import uuid
from dataclasses import replace
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import pytest

import prodlift as lift

LABELS = [
    np.timedelta64(3, "D"),
    np.timedelta64(1, "5m"),
    np.timedelta64(7),
    np.datetime64("2026-01-05", "W"),
    np.datetime64("2026-01-05T10:15", "15m"),
    uuid.UUID(int=5),
    Decimal("1.50"),
    Decimal("NaN"),
    dt.time(3, 4, 5, 6),
    dt.time(3, 4, tzinfo=dt.timezone(dt.timedelta(hours=3))),
    b"a\x00\xff",
    frozenset({"b", "a", 3}),
    {1, 2},
]


@pytest.mark.parametrize("value", LABELS, ids=lambda value: type(value).__name__)
def test_scalar_round_trip(value: Any) -> None:
    base = lift.Effect("experiment.mean", "y", "ATE", lift.Interval(1, 0, 2))
    e = replace(base, meta={"label": value, "nested": [(value,)]})
    raw = e.to_json()
    back = lift.Effect.from_json(raw)
    for found in (back.meta["label"], back.meta["nested"][0][0]):
        assert type(found) is type(value)
        assert repr(found) == repr(value) if str(value) == "NaN" else found == value
        if isinstance(value, (np.timedelta64, np.datetime64)):
            assert found.dtype == value.dtype
    assert back.to_json() == raw


@pytest.mark.parametrize(
    "label",
    [
        lambda k: uuid.UUID(int=k + 1),
        lambda k: Decimal(k),
        lambda k: bytes([k]),
        lambda k: dt.time(k),
    ],
    ids=["uuid", "decimal", "bytes", "time"],
)
def test_panel_labels_round_trip(label: Any) -> None:
    i, t = np.indices((12, 6)).reshape(2, -1)
    y = np.random.default_rng(0).normal(size=i.size) + i + t
    frame = pd.DataFrame(
        {"i": [label(int(k)) for k in i], "t": t, "y": y, "d": ((i == 0) & (t >= 3)).astype(int)}
    )
    p = lift.Panel(frame, "i", "t", "y", treated="d")
    for fit in (lift.synth.sdid, lift.synth.sc, lift.synth.forward):
        e = fit(p)
        raw = e.to_json()
        back = lift.Effect.from_json(raw)
        assert back.to_json() == raw
        for name, table in e.tables.items():
            pd.testing.assert_frame_equal(back.tables[name], table)


def test_set_order_is_stable() -> None:
    base = lift.Effect("experiment.mean", "y", "ATE", lift.Interval(1, 0, 2))
    names = [f"name{k}" for k in range(20)]
    a = replace(base, meta={"v": frozenset(names)}).to_json()
    assert a == replace(base, meta={"v": frozenset(reversed(names))}).to_json()
    assert a.index("name0") < a.index("name19")
