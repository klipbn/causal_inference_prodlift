import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from prodlift import CrossSection, iv


def sample(rng: np.random.Generator, binary: bool) -> CrossSection:
    x = rng.normal(size=(1600, 20))
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(20)])
    controls = tuple(df.columns)
    u, v, w = rng.normal(size=(3, len(x)))
    z = 0.4 * x[:, 0] - 0.3 * x[:, 1]
    if binary:
        z = rng.binomial(1, expit(z))
        d = rng.binomial(1, expit(2 * z - 1 + u + x[:, 2]))
    else:
        z += w
        d = z + u + x[:, 2]
    df["z"], df["d"], df["y"] = z, d, 2 * d + x[:, 0] + x[:, 1] + u + v
    return CrossSection(df, "y", "d", controls, ("z",))


@pytest.mark.parametrize("binary", [False, True])
def test_iv_dml(binary: bool) -> None:
    rng = np.random.default_rng(96)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    method = iv.dml_iivm if binary else iv.dml_pliv
    rows = []
    for seed in range(runs):
        e = method(sample(rng, binary), folds=3, seed=seed)
        rows.append((any(lo <= 2 <= hi for lo, hi in e.meta["ar"]), e.absolute.value - 2, e.se))
    cov, bias, se = np.mean(rows, axis=0)
    print(method.__name__, runs, "coverage bias/SE size", cov, bias / se, 1 - cov)
    lo, hi, b, s = (0.935, 0.965, 0.1, 0.065) if runs >= 2000 else (0.91, 0.985, 0.2, 0.085)
    assert lo <= cov <= hi and abs(bias / se) <= b and 1 - cov <= s
