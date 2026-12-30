import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, obs


def test_negative_control_size():
    rng = np.random.default_rng(153)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    failed = []
    for _ in range(runs):
        x, z = rng.normal(size=(2, 500))
        d = rng.binomial(1, 1 / (1 + np.exp(-0.4 * x)))
        cs = CrossSection(
            pd.DataFrame({"x": x, "d": d, "y": d + x + z, "z": x + z}), "y", "d", ("x",)
        )
        failed.append(obs.negative_control(cs, "z", folds=1).status == "fail")
    size = np.mean(failed)
    print(runs, size, 1 - size)
    assert 0.035 <= size <= 0.065 if runs >= 2000 else 0.015 <= size <= 0.085
