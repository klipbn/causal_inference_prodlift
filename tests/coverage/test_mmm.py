import math
import os

import numpy as np

from prodlift import Effect, Interval, bridge


def test_transport() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    estimates = np.random.default_rng(425).normal(100, 10, runs)
    effects = [
        Effect("experiment.mean", "sales", "total", Interval(y, y - 19.6, y + 19.6), se=10)
        for y in estimates
    ]
    table = bridge.mmm.lift_tests(effects, "tv", 0, 50)
    hits = 0
    errors = []
    for effect, row in zip(effects, table.itertuples(), strict=True):
        mu, sigma = bridge.mmm.roi_prior(effect, 50)
        mean = math.exp(mu + sigma**2 / 2)
        sd = mean * math.sqrt(math.expm1(sigma**2))
        covered = abs(mean - 2) <= 1.96 * sd
        assert covered == (effect.absolute.low <= 100 <= effect.absolute.high)
        assert covered == (abs(row.delta_y - 100) <= 1.96 * row.sigma)
        hits += covered
        errors.append((mean - 2) / sd)
    bias = np.mean(errors)
    size = 1 - hits / runs
    print(f"Transported Wald coverage {hits}/{runs}, size={size:.4f}, bias={bias:.4f} SE")
    assert abs(bias) <= (0.2 if runs < 2000 else 0.1)
    assert size <= (0.085 if runs < 2000 else 0.065)
    assert 0.91 <= hits / runs <= 0.985 if runs < 2000 else 0.935 <= hits / runs <= 0.965
