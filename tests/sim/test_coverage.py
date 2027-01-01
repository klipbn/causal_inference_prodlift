import os
from functools import partial

import numpy as np
import pytest

from prodlift import DataProblem, Effect, Interval, sim


def difference(data, divisor=1):
    frame = data.data
    a, b = (frame.y[frame.d == i].to_numpy() for i in range(2))
    value = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) / divisor
    return Effect(
        "test.mean", "y", "ATT", Interval(value, value - 1.96 * se, value + 1.96 * se), se=se
    )


def test_calibration():
    n = int(os.getenv("PRODLIFT_RUNS", "300"))
    make = partial(sim.trial, effect=0)
    good = sim.coverage(difference, make, runs=n)
    bad = sim.coverage(partial(difference, divisor=1.5), make, runs=n, jobs=4)
    print(n, good, bad)
    lo, hi, size, bias = (0.935, 0.965, 0.065, 0.1) if n >= 2000 else (0.91, 0.985, 0.085, 0.2)
    assert not good.failures and lo <= good.coverage <= hi and good.size <= size
    assert abs(good.bias) <= bias * good.mean_se
    assert not bad.failures and 0.76 <= bad.coverage <= 0.86 and bad.size > size
    assert bad.bias == good.bias and bad.rmse == good.rmse
    assert bad.width * 1.5 == pytest.approx(good.width)


def test_parallel():
    make = partial(sim.trial, effect=1)
    report = sim.coverage(difference, make, runs=32)
    assert report.power == 1 and report.size is None
    assert sim.coverage(difference, make, runs=32, jobs=4) == report


def test_failures():
    with pytest.raises(DataProblem):
        sim.coverage(difference, sim.trial, runs=0)

    def broken(data):
        raise ArithmeticError

    report = sim.coverage(broken, sim.trial, runs=3)
    assert report.failures == 3 and report.coverage is None


def seeded_difference(data, seed):
    estimate = difference(data)
    noise = np.random.default_rng(seed).normal()
    return Interval(*(v + noise for v in estimate.absolute))


def test_seed_streams():
    first = sim.coverage(seeded_difference, sim.trial, runs=20)
    assert first.failures == 0
    assert first != sim.coverage(seeded_difference, sim.trial, runs=20, seed=1)
    assert first == sim.coverage(seeded_difference, sim.trial, runs=20, jobs=4)
