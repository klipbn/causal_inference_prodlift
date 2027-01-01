import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(y: np.ndarray, g: list[int]) -> lift.Panel:
    i, t = np.indices(y.shape)
    df = pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "g": np.asarray(g)[i.ravel()]}
    )
    return lift.Panel(df, "i", "t", "y", cohort="g")


@pytest.mark.parametrize("mode", ["bootstrap", "placebo", "jackknife"])
def test_cells(mode: str) -> None:
    y = np.random.default_rng(13).normal(size=(14, 10))
    g = [4, 4, 7, 7] + [0] * 10

    def fit() -> lift.Effect:
        return lift.synth.sdid(panel(y, g), inference=mode, draws=40)

    a = fit()
    y[:2, 4:] += 2
    y[2:4, 7:] += 8
    b = fit()
    assert b.absolute.value - a.absolute.value == pytest.approx(4)
    assert b.se == pytest.approx(a.se)
    assert a.se is not None and a.se > 0
    assert b.tables["cohorts"].cells.tolist() == [12, 6]
    assert b.inference == mode
    assert "p" in b.summary("ru") and "p" in b.summary("en")


def test_fixed_jackknife() -> None:
    y = np.arange(8.0)[:, None] * np.array([0.0, 0.0, 1.0])
    r = lift.synth.sdid(
        panel(y, [2] * 4 + [0] * 4), inference="jackknife", unit_weights=False, time_weights=False
    )
    loo = np.array([np.delete(y[:, 2], j) for j in range(8)])
    vals = [v[:k].mean() - v[k:].mean() for v, k in zip(loo, [3] * 4 + [4] * 4, strict=True)]
    assert r.se == pytest.approx(np.std(vals) * np.sqrt(7))


def test_bootstrap_refits_by_unit() -> None:
    y = np.random.default_rng(9).normal(size=(8, 5))
    r = lift.synth.sdid(
        panel(y, [3] * 3 + [0] * 5),
        inference="bootstrap",
        draws=30,
        seed=12,
        unit_weights=False,
        time_weights=False,
    )
    change = y[:, 3:].mean(1) - y[:, :3].mean(1)
    rng = np.random.default_rng(12)
    draws = [rng.choice(change[:3], 3).mean() - rng.choice(change[3:], 5).mean() for _ in range(30)]
    assert r.se == pytest.approx(np.std(draws, ddof=1))
    np.testing.assert_allclose(r.tables["bootstrap"].att, draws)


def test_joint_placebos_ignore_draw_budget() -> None:
    y = np.random.default_rng(42).normal(size=(12, 10))
    p = panel(y, [4, 7] + [0] * 10)
    small = lift.synth.sdid(p, draws=2, seed=7)
    full = lift.synth.sdid(p, draws=90, seed=8)
    assert len(full.tables["placebo"]) == 90
    pd.testing.assert_frame_equal(small.tables["placebo"], full.tables["placebo"])
