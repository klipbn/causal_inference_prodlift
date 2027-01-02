import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import synth
from tests.compare import same


def test_limits() -> None:
    rng = np.random.default_rng(33)
    i, t = np.indices((9, 14)).reshape(2, -1)
    df = pd.DataFrame(
        {"i": i, "t": t + 1, "y": rng.normal(size=i.size), "g": np.where(i == 0, 9, 0)}
    )
    panel = lift.Panel(df, "i", "t", "y", cohort="g")
    baseline = synth.sc(panel).absolute.value
    assert abs(synth.augmented(panel, ridge=1e12).absolute.value - baseline) < 1e-6
    assert abs(synth.penalized(panel, penalty=1e-12).absolute.value - baseline) < 1e-6
    assert same(synth.staggered(panel).absolute.value, synth.augmented(panel).absolute.value)
    assert abs(synth.penalized(panel, penalty=2).absolute.value - baseline) > 1e-5
    df.loc[df.i == 1, "g"] = 11
    staged = lift.Panel(df, "i", "t", "y", cohort="g")
    assert synth.staggered(staged, pooling=0).absolute.value != pytest.approx(
        synth.staggered(staged, pooling=0.8).absolute.value
    )


def test_cv_uses_only_history() -> None:
    rng = np.random.default_rng(84)
    i, t = np.indices((6, 12)).reshape(2, -1)
    g = np.choose(np.minimum(i, 2), [7, 9, 0])
    y = rng.normal(size=i.size)
    for method in (synth.augmented, synth.penalized, synth.staggered):
        starts = g if method is synth.staggered else np.where(i == 0, 7, 0)
        values = []
        for shift in (0, 5):
            observed = y + shift * ((starts > 0) & (t + 1 >= starts))
            df = pd.DataFrame({"i": i, "t": t + 1, "y": observed, "g": starts})
            result = method(lift.Panel(df, "i", "t", "y", cohort="g"))
            values.append(result.absolute.value)
        assert values[1] - values[0] == pytest.approx(5)
