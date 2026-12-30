"""Posterior predictive calibration for Gaussian synthetic controls."""

import os
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from prodlift import Panel, bridge


@pytest.mark.skipif(find_spec("causalpy") is None, reason="requires bayes extra")
def test_predictive():
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(983)
    # Reuse a fixed history to measure conditional future coverage. Only
    # treated post outcomes change, so translation of the gap is exact.
    t = np.arange(220)
    a, b = rng.normal(size=(2, len(t)))
    y = 0.25 * a + 0.75 * b
    post = t >= 200
    y[~post] += rng.normal(size=200)
    df = pd.DataFrame({"i": np.repeat(range(3), len(t)), "t": np.tile(t, 3), "y": np.r_[y, a, b]})
    panel = Panel(
        df.assign(d=((df.i == 0) & (df.t >= 200)).astype(int)), "i", "t", "y", treated="d"
    )
    effect = bridge.causalpy.synthetic_control(panel, seed=31)
    noise = rng.normal(size=(runs, 20)).mean(axis=1)
    point, lo, hi = effect.absolute
    coverage = np.mean((lo + noise <= 0) & (0 <= hi + noise))
    bias = (point + noise.mean()) / effect.se
    print(runs, coverage, 1 - coverage, bias)
    if runs >= 2000:
        assert 0.935 <= coverage <= 0.965 and abs(bias) <= 0.1
    else:
        assert 0.915 <= coverage <= 0.985 and abs(bias) <= 0.2
