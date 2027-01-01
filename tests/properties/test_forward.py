"""Check each reassignment against an exhaustive greedy search."""

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(y: np.ndarray, target: int, start: int, **options: object) -> lift.Panel:
    i, t = np.indices(y.shape)
    df = pd.DataFrame({"i": i.ravel(), "t": t.ravel(), "y": y.ravel()})
    df["g"] = np.where(df.i == target, start, 0)
    df["w"] = 1.0 + df.t % 3
    return lift.Panel(df, "i", "t", "y", cohort="g", **options)


def greedy(y: np.ndarray, target: int, start: int, w: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Fit y = b + mean(group) for every candidate group, as in Li (2024)."""
    groups, losses, gaps = [], [], []
    group: list[int] = []
    while len(group) < len(y) - 1:
        trials = {}
        for j in set(range(len(y))) - {target, *group}:
            gap = y[target] - y[[*group, j]].mean(axis=0)
            gap = gap - np.average(gap[:start], weights=w[:start])
            trials[j] = (np.average(gap[:start] ** 2, weights=w[:start]), gap)
        best = min(trials, key=lambda j: trials[j][0])
        group = [*group, best]
        groups.append(group)
        losses.append(trials[best][0])
        gaps.append(trials[best][1])
    size = int(np.argmin(losses))
    return groups[size], gaps[size]


@pytest.mark.parametrize("weight", [None, "w"])
def test_forward_refits(weight: str | None) -> None:
    y = np.random.default_rng(17).normal(size=(8, 15)).cumsum(axis=1)
    w = np.ones(15) if weight is None else 1.0 + np.arange(15) % 3
    result = lift.synth.forward(panel(y, 3, 5, weight=weight))
    references = [greedy(y, k, 5, w) for k in range(len(y))]
    scores = [np.average(gap[5:], weights=w[5:]) for _, gap in references]
    np.testing.assert_allclose(result.tables["placebos"].att, scores, atol=1e-10, rtol=0)
    assert result.p_value == np.mean(np.abs(scores) >= abs(scores[3]))
    assert result.tables["selection"].unit.tolist() == references[3][0]
    assert result.tables["selection"].r2.is_monotonic_increasing


def test_many_donors_do_not_interpolate_a_short_history() -> None:
    rng = np.random.default_rng(3)
    errors, fits = [], []
    for _ in range(40):
        y = rng.normal(size=(24, 9)) + rng.normal(0, 2, size=(24, 1))
        e = lift.synth.forward(panel(y, 0, 5))
        errors.append(e.absolute.value)
        fits.append(e.tables["selection"].r2.iloc[-1])
    # The ATT averages four periods minus five, so its noise cannot fall below 0.67.
    assert np.std(errors) < 1.1
    assert max(fits) < 1 - 1e-6


def test_unit_names_do_not_matter() -> None:
    y = np.random.default_rng(11).normal(size=(12, 10))
    order = np.random.default_rng(1).permutation(len(y))
    a = lift.synth.forward(panel(y, 2, 6))
    b = lift.synth.forward(panel(y[order], int(np.flatnonzero(order == 2)[0]), 6))
    assert b.absolute.value == pytest.approx(a.absolute.value, abs=1e-12)
    assert b.p_value == a.p_value
