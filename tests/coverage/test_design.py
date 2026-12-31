import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

import prodlift as lift
from prodlift import design


def test_power():
    rng = np.random.default_rng(606)
    runs = int(os.environ["PRODLIFT_RUNS"]) if "PRODLIFT_RUNS" in os.environ else 300
    for distribution in ("normal", "t"):
        n = round(design.sample_size(1.0, 0.1, distribution=distribution))
        delta = design.mde(1.0, n, distribution=distribution)
        hits = []
        for _ in range(runs):
            x = rng.normal(size=(10, n))
            y = rng.normal(delta, size=(10, n))
            hits.extend(ttest_ind(x, y, axis=1).pvalue < 0.05)
        print(distribution, n, len(hits), np.mean(hits))
        assert 0.78 <= np.mean(hits) <= 0.82


def test_diagnostics():
    rng = np.random.default_rng(66)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    rejected = []
    c = np.repeat(np.arange(80), 6)
    for i in range(runs):
        v = rng.integers(2, size=80)[c]
        d = pd.DataFrame(
            {"c": c, "v": v, "y": rng.normal(size=80)[c], "z": rng.normal(size=len(c))}
        )
        t = lift.Trial(d, "v", 0, (lift.Mean("bad", "y"), lift.Mean("good", "z")), cluster="c")
        result = design.aa(t, draws=300, seed=i)
        rejected.append(
            (
                design.srm(t).status == "fail",
                result.params["failed"] == ["bad"],
                result.params["rates"]["good"],
            )
        )
    size, detection, aa_size = np.mean(rejected, axis=0)
    print(runs, size, detection, aa_size)
    assert (
        0.015 < size <= (0.065 if runs >= 2000 else 0.085)
        and detection > 0.95
        and 0.035 < aa_size < 0.065
    )
