import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import design


def test_sizes(golden):
    ref = golden("experiments")["sample_size_per_group_d0.1_a0.05_p0.8"]
    for distribution in ("normal", "t"):
        n = design.sample_size(1.0, 0.1, distribution=distribution)
        print(distribution, n)
        assert n == pytest.approx(ref[distribution], abs=1e-5)
        assert design.mde(1.0, n, distribution=distribution) == pytest.approx(0.1, abs=1e-10)


def test_srm(golden):
    v = np.repeat([0, 1], [50000, 50700])
    trial = lift.Trial(
        pd.DataFrame({"v": v, "y": np.arange(len(v))}), "v", 0, (lift.Mean("m", "y"),)
    )
    statistic = design.srm(trial).statistic
    print(statistic)
    assert statistic == pytest.approx(golden("experiments.srm_50000_vs_50700"), abs=1e-12)
