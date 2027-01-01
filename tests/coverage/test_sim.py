import os
from functools import partial

import numpy as np
import pandas as pd
import pytest

from prodlift import Interval, sim


@pytest.mark.parametrize(
    "make", [sim.trial, sim.panel, sim.series, sim.cross_section, sim.threshold, sim.market]
)
def test_replay(make):
    a = make(seed=7)
    b = make(seed=8)
    c = make(seed=7)
    assert a.truth == c.truth and not a.data.data.equals(b.data.data)
    pd.testing.assert_frame_equal(a.data.data, c.data.data)


def test_targets():
    """Audit each finite-sample estimand across independent assignments."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    for child in np.random.SeedSequence(42).spawn(runs):
        seed = int(child.generate_state(1)[0])
        for make in (sim.trial, sim.panel, sim.series, sim.cross_section, sim.threshold):
            sample = make(n=64, seed=seed, effect=0.5, heterogeneity=0.25)
            f = sample.data.data
            x = f.control - 10 if make is sim.series else f.x
            expected = 0.5 + 0.25 * x
            assert sample.truth["ATT"] == pytest.approx(expected[f.d == 1].mean())
            assert sample.truth["ATE"] == pytest.approx(expected.mean())
        market = sim.market(n=64, seed=seed)
        frame = market.data.data
        assert market.truth["relative"] == pytest.approx(frame.y1.sum() / frame.y0.sum() - 1)
        assert (
            frame.shared.to_numpy().reshape(2, -1).sum(0) <= frame.budget[:64].to_numpy() + 1e-10
        ).all()


def test_gaussian_series():
    """Known-trend Gaussian intervention with independent unit-variance noise."""
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))

    def estimate(series):
        f = series.data
        residual = f.y - f.control - 0.05 * f.t
        post = residual[f.t >= series.start]
        value = post.mean()
        half = 1.959963984540054 / np.sqrt(len(post))
        return Interval(value, value - half, value + half)

    report = sim.coverage(estimate, partial(sim.series, effect=0), runs=runs)
    lo, hi, size, bias = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    coverage = report.coverage
    print(runs, coverage, report.size, report.bias)
    assert report.failures == 0 and lo <= report.coverage <= hi
    assert report.size <= size and abs(report.bias) <= bias / np.sqrt(60)
