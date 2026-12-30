import numpy as np
import pandas as pd

from prodlift.core.contracts import CrossSection
from prodlift.obs._overlap import diagnose


def test_group_scale_invariance():
    rng = np.random.default_rng(42)
    d = np.arange(200) % 2
    cs = CrossSection(
        pd.DataFrame({"y": d, "d": d, "x": rng.normal(size=len(d))}), "y", "d", ("x",)
    )
    w = rng.exponential(size=len(d))
    a = diagnose(cs, weights=w)
    b = diagnose(cs, weights=w * np.where(d, 1e8, 0.001))
    np.testing.assert_allclose(a.balance.after, b.balance.after)
    np.testing.assert_allclose(a.groups.ess, b.groups.ess)
