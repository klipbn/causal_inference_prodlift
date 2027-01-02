import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student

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
    # Only a rank test has a smallest p-value to warn about.
    assert ("Minimum p-value" in b.summary("en")) == (mode == "placebo")
    assert ("Минимальное p-значение" in b.summary("ru")) == (mode == "placebo")


def test_long_history_ignores_solver_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many mixes of 30 days reproduce 8 donors. SciPy releases start the search differently."""

    def fail(*_: object) -> None:
        raise RuntimeError

    for seed in range(20):
        y = np.random.default_rng(seed).normal(size=(10, 37))
        data = panel(y, [30] * 2 + [0] * 8)
        usual = lift.synth.sdid(data, inference="jackknife")
        with monkeypatch.context() as other:
            other.setattr("prodlift.stats.simplex.nnls", fail)
            restarted = lift.synth.sdid(data, inference="jackknife")
        assert restarted.absolute.value == pytest.approx(usual.absolute.value, abs=1e-9)
        weights = usual.tables["time_weights"].weight
        assert restarted.tables["time_weights"].weight.to_numpy() == pytest.approx(weights)


def test_fixed_jackknife() -> None:
    y = np.arange(8.0)[:, None] * np.array([0.0, 0.0, 1.0])
    r = lift.synth.sdid(
        panel(y, [2] * 4 + [0] * 4), inference="jackknife", unit_weights=False, time_weights=False
    )
    loo = np.array([np.delete(y[:, 2], j) for j in range(8)])
    vals = [v[:k].mean() - v[k:].mean() for v, k in zip(loo, [3] * 4 + [4] * 4, strict=True)]
    assert r.se == pytest.approx(np.std(vals) * np.sqrt(7))
    # Two equal groups of four have the degrees of freedom of a pooled t test.
    assert r.absolute.high - r.absolute.value == pytest.approx(student.ppf(0.975, 6) * r.se)
    assert r.p_value == pytest.approx(2 * student.sf(abs(r.absolute.value) / r.se, 6))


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
    # Resampling n units shows 1 - 1/n of the variance of their mean.
    kept = (1 / 3 * 2 / 3 + 1 / 5 * 4 / 5) / (1 / 3 + 1 / 5)
    assert r.se == pytest.approx(np.std(draws, ddof=1) / np.sqrt(kept))
    welch = (1 / 3 + 1 / 5) ** 2 / (1 / 3**2 / 2 + 1 / 5**2 / 4)
    assert r.absolute.high - r.absolute.value == pytest.approx(student.ppf(0.975, welch) * r.se)
    np.testing.assert_allclose(r.tables["bootstrap"].att, draws)


def test_joint_placebos_ignore_draw_budget() -> None:
    y = np.random.default_rng(42).normal(size=(12, 10))
    p = panel(y, [4, 7] + [0] * 10)
    small = lift.synth.sdid(p, draws=2, seed=7)
    full = lift.synth.sdid(p, draws=90, seed=8)
    assert len(full.tables["placebo"]) == 90
    pd.testing.assert_frame_equal(small.tables["placebo"], full.tables["placebo"])


def _waves(size: int) -> lift.Panel:
    """Launch size units at each of two dates beside twelve donors."""
    start = np.r_[np.repeat([8, 9], size), np.full(12, 99)]
    i, t = np.indices((len(start), 12)).reshape(2, -1)
    y = np.random.default_rng(size).normal(size=len(i)) + i
    frame = pd.DataFrame({"i": i, "t": t, "y": y, "d": (t >= start[i]).astype(int)})
    return lift.Panel(frame, "i", "t", "y", treated="d")


def test_jackknife_needs_spare_donors() -> None:
    """Time weights fitted to the same few donors hide a part of their noise."""
    y = np.random.default_rng(4).normal(size=(30, 12))

    def narrow(treated: int, donors: int, **options: object) -> bool:
        p = panel(y[: treated + donors], [8] * treated + [0] * donors)
        e = lift.synth.sdid(p, draws=20, **options)
        assert e.claim == "causal_if"
        return "sdid.fitted_time" in {c.id for c in e.checks if c.status == "warn"}

    assert narrow(4, 10, inference="jackknife") and narrow(11, 19, inference="jackknife")
    assert not narrow(5, 25, inference="jackknife")
    assert not narrow(4, 10, inference="jackknife", time_weights=False)
    assert not narrow(4, 10, inference="bootstrap") and not narrow(4, 10)


def test_bootstrap_needs_replicated_launches() -> None:
    e = lift.synth.sdid(_waves(1), inference="bootstrap", draws=20)
    check = next(c for c in e.checks if c.id == "sdid.lone")
    assert e.claim == "association" and check.critical and check.statistic == 1
    assert check.text() in e.summary()
    for panel, mode in ((_waves(1), "placebo"), (_waves(2), "bootstrap")):
        e = lift.synth.sdid(panel, inference=mode, draws=20)
        assert e.claim == "causal_if" and "sdid.lone" not in {c.id for c in e.checks}
