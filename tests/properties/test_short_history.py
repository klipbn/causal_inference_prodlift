"""More donors than history periods: many synthetic controls fit exactly."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(y: np.ndarray, target: int, start: int) -> lift.Panel:
    i, t = np.indices(y.shape)
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "y": y.ravel()})
    return lift.Panel(df.assign(g=np.where(df.i == target, start, 0)), "i", "t", "y", cohort="g")


def draws(seed: int, units: int = 30, pre: int = 4, post: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(units, pre + post)) + rng.normal(0, 0.5, size=(units, 1))


def fit(name: str, y: np.ndarray, target: int, start: int) -> lift.Effect:
    p = panel(y, target, start)
    if name == "multi_outcome":
        return lift.synth.multi_outcome([p])[0]
    return getattr(lift.synth, name)(p)


@pytest.mark.parametrize("name", ["sc", "augmented", "staggered", "multi_outcome"])
def test_unit_order_and_scale_do_not_matter(name: str) -> None:
    pre = 4 if name == "sc" else 3
    for seed in range(12 if name == "sc" else 6):
        y = draws(seed) if name == "sc" else draws(seed, 14, pre, 2)
        order = np.random.default_rng(seed + 100).permutation(len(y))
        a = fit(name, y, 0, pre)
        b = fit(name, y[order], int(np.flatnonzero(order == 0)[0]), pre)
        c = fit(name, y * 3.7 + 11, 0, pre)
        assert b.absolute.value == pytest.approx(a.absolute.value, abs=1e-6)
        assert c.absolute.value == pytest.approx(3.7 * a.absolute.value, abs=1e-5)
        assert a.p_value == b.p_value == c.p_value


def test_exact_fits_tie_instead_of_ranking_rounding_noise() -> None:
    for seed in range(40):
        e = lift.synth.sc(panel(draws(seed), 0, 4))
        ratios = e.tables["placebo"].rmspe_ratio.to_numpy()
        exact = np.isinf(ratios)
        assert not ((ratios > 1e6) & ~exact).any()
        check = [c for c in e.checks if c.id == "sc.exact"]
        assert bool(check) == exact.any()
        if exact[0]:
            assert e.p_value == exact.mean()
            assert check[0].status == "warn" and check[0].statistic == exact.sum()
            assert str(exact.sum()) in e.summary("en")
            assert lift.Effect.from_json(e.to_json()).p_value == e.p_value
            return
    raise AssertionError("no target inside the hull")


def test_identical_paths_have_no_ratio() -> None:
    y = np.tile(np.arange(6.0), (5, 1)) + np.array([0, 0, 0, 1, 2])[:, None]
    e = lift.synth.sc(panel(y, 0, 3))
    assert e.absolute.value == pytest.approx(0, abs=1e-12)
    assert e.tables["placebo"].rmspe_ratio.iloc[0] == 0
