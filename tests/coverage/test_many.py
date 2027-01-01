import os

import numpy as np
import pandas as pd

import prodlift as lift

RUNS = int(os.environ.get("PRODLIFT_RUNS", "300"))


def test_many() -> None:
    rng = np.random.default_rng(771)
    names = [f"x{i}" for i in range(20)]
    metrics = tuple(lift.Mean(x, x) for x in names)
    rejected = 0
    for _ in range(RUNS):
        frame = pd.DataFrame(rng.normal(size=(200, 20)), columns=names)
        frame["v"] = np.arange(200) % 2
        trial = lift.Trial(frame, "v", 0, metrics)
        table = lift.experiment.analyze(lift.Trial(trial.aggregates(), "v", 0, metrics))
        assert len(table) == 20
        rejected += any(e.p_value < 0.05 for e in table)
    print("FWER", rejected, RUNS, rejected / RUNS)
    assert rejected / RUNS <= 0.065


def estimates(x: np.ndarray) -> list[lift.Effect]:
    return [
        lift.Effect("experiment.mean", "y", "ATE", lift.Interval(v, v - 1.96, v + 1.96), se=1.0)
        for v in x
    ]


def test_winners() -> None:
    rng = np.random.default_rng(772)
    before, after = [], []
    covered = 0
    for _ in range(RUNS):
        truth = rng.normal(size=100)
        x = truth + rng.normal(size=100)
        best = x.argsort()[-10:]
        result = lift.experiment.shrinkage(estimates(x))
        covered += sum(
            e.absolute.low <= t <= e.absolute.high for e, t in zip(result, truth, strict=True)
        )
        before.extend(x[best] - truth[best])
        after.extend([result[i].absolute.value - truth[i] for i in best])
    coverage = covered / (100 * RUNS)
    print("winner bias", np.mean(before), np.mean(after), "coverage", coverage)
    lo, hi = (0.935, 0.965) if RUNS >= 2000 else (0.91, 0.985)
    assert lo <= coverage <= hi
    assert np.mean(before) > 0 and abs(np.mean(after)) < 0.1 * np.mean(before)


def test_pool() -> None:
    rng = np.random.default_rng(773)
    for method, sd in [("fixed", 0), ("random", 1)]:
        covered = 0
        rows = []
        for _ in range(RUNS):
            sample = rng.normal(0, sd, 20) + rng.normal(size=20)
            effect = lift.meta.pool(estimates(sample), method=method)
            ci = effect.absolute
            rows.append((ci.value, effect.se, effect.p_value < 0.05))
            covered += int(ci.low <= 0 <= ci.high)
        bias, se, size = np.mean(rows, axis=0)
        print(method, RUNS, covered / RUNS, bias / se, size)
        assert abs(bias / se) <= (0.1 if RUNS >= 2000 else 0.2)
        assert size <= (0.065 if RUNS >= 2000 else 0.085)
        lo, hi = (0.935, 0.965) if RUNS >= 2000 else (0.91, 0.985)
        assert lo <= covered / RUNS <= hi
