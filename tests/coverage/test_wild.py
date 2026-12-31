import os

import numpy as np

from prodlift.stats.linear import ols
from prodlift.stats.resample import uniform_band, wild_cluster

RUNS = int(os.environ.get("PRODLIFT_RUNS", "300"))


def test_few_clusters():
    rng = np.random.default_rng(0)
    size = rng.integers(20, 200, 8)
    g = np.repeat(np.arange(8), size)
    x = np.column_stack([np.ones(len(g)), g < 4])
    state = rng.bit_generator.state
    rng.integers(0, 6, (399, 8))
    boot = np.random.default_rng(0)
    normal = wild = 0
    # Keep the normal benchmark on the full prototype sample even in quick runs.
    reference_runs = max(2000, RUNS)
    for i in range(reference_runs):
        y = 0.4 * rng.normal(size=8)[g] + rng.normal(size=len(g))
        fit = ols(y, x, cluster=g, vcov="cluster")
        boot.bit_generator.state = state
        normal += abs(fit.coef[1] / fit.se[1]) > 1.96
        if i < RUNS:
            wild += wild_cluster(fit, 1, draws=399, rng=boot).pvalue <= 0.05
    print(normal, reference_runs, wild, RUNS)
    assert normal / reference_runs > 0.12
    assert wild / RUNS <= (0.075 if RUNS == 300 else 0.065)


def test_joint():
    rng = np.random.default_rng(0)
    boot = np.random.default_rng(1)
    covered = 0
    for _ in range(RUNS):
        y = rng.normal(size=(250, 5))
        m = y.mean(0)
        lo, hi = uniform_band((y - m) / len(y), m, level=0.95, rng=boot)
        covered += np.all((lo <= 0) & (hi >= 0))
    print(covered, RUNS)
    assert 0.93 <= covered / RUNS <= 0.97
    if RUNS >= 2000:
        assert 0.935 <= covered / RUNS <= 0.965
