import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("method", ["budget_split", "holdout", "cannibalization"])
def test_budget_inference(method):
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(714)
    stats = []
    for i in range(runs):
        if method == "budget_split":
            t = lift.sim.market(n=800, lift=0, seed=i).data
            e = lift.experiment.budget_split(t, metric="split")
        else:
            a, b = rng.normal(size=(2, 800))
            f = pd.DataFrame(
                {"u": np.arange(800) // 2, "d": np.arange(800) // 400, "a": a, "b": b - 0.7 * a}
            )
            t = lift.Trial(f, "d", 0, (lift.Mean("a", "a"), lift.Mean("b", "b")), unit="u")
            if method == "holdout":
                e = lift.experiment.holdout(t, metric="a")
            else:
                e = lift.experiment.cannibalization(t, own="a", siblings=["b"])[-1]
        stats.append(
            (e.absolute.value, e.se, e.absolute.low <= 0 <= e.absolute.high, e.p_value < 0.05)
        )
    bias, se, cov, size = np.mean(stats, axis=0)
    print(method, runs, cov, size, bias / se)
    lo, hi, limit, tol = (0.935, 0.965, 0.065, 0.1) if runs >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert lo <= cov <= hi and size <= limit and abs(bias) <= tol * se


def test_market_lift():
    """Integrate capped lognormal demand independently of simulated potential draws."""
    from scipy.integrate import quad
    from scipy.special import ndtr

    def spend(multiplier: float) -> float:
        def capped(demand: float) -> float:
            scale = demand * multiplier
            cut = -np.log(scale) / 0.1
            return scale * np.exp(0.005) * ndtr(cut - 0.1) + ndtr(-cut)

        high = quad(capped, 1.2, 3)[0] / 1.8
        low = quad(capped, 0.2, 0.8)[0] / 0.6
        return np.exp(3.5) * (0.7 * high + 0.3 * low) / 2

    baseline = spend(1)
    delta = spend(1.1) - baseline
    truth = delta / baseline
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    stats = []
    for seed in range(runs):
        t = lift.sim.market(seed=seed).data
        e = lift.experiment.budget_split(t, metric="split")
        r = e.relative
        stats.append((r.value, r.low <= truth <= r.high, e.absolute.value - delta, e.se))
    lift_mean, cov, bias, se = np.mean(stats, axis=0)
    print("market +10%", runs, truth, lift_mean, cov, bias / se)
    lo, hi, tol = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    assert lo <= cov <= hi and abs(bias) <= tol * se
