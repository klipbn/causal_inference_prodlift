import os

import numpy as np
import pandas as pd

import prodlift as lift
from prodlift import synth


def test_shared_factors() -> None:
    rng = np.random.default_rng(441)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    errors = []
    i, t = np.indices((8, 16)).reshape(2, -1)
    for _ in range(runs):
        loadings = rng.normal(size=(8, 2))
        loadings[0] = loadings[2:].mean(0)
        panels = []
        separate = []
        for k in range(3):
            y = loadings @ rng.normal(size=(2, 16)) + rng.normal(scale=0.5, size=(8, 16))
            y[0, 8:] += 2
            df = pd.DataFrame({"i": i, "t": t + 1, "y": y.ravel(), "g": np.where(i == 0, 9, 0)})
            p = lift.Panel(df, "i", "t", "y", cohort="g")
            panels.append(p)
            separate.append(synth.sc(p).absolute.value)
        joint = synth.multi_outcome(panels)
        df.loc[df.i == 1, "g"] = 11
        df.loc[(df.i == 1) & (df.t >= 11), "y"] += 2
        staged = lift.Panel(df, "i", "t", "y", cohort="g")
        errors.append(
            [
                synth.augmented(p, ridge=1).absolute.value,
                synth.penalized(p, penalty=0.2).absolute.value,
                synth.staggered(staged, pooling=0.5).absolute.value,
                *[e.absolute.value for e in joint],
                *separate,
            ]
        )
    x = np.array(errors) - 2
    print(x.mean(0), np.sqrt((x * x).mean(0)))
    assert np.all(abs(x[:, :6].mean(0)) < (0.1 if runs >= 2000 else 0.2) * x[:, :6].std(0))
    assert np.all((x[:, 3:6] ** 2).mean(0) < (x[:, 6:] ** 2).mean(0))
