import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, uplift


def test_net_contrasts():
    # Balanced cells, effects -2 and 4. Net values -7 and 11.
    x = np.tile([-2.0, 4.0], 2000)
    d = np.tile([0, 0, 1, 1], 1000)
    cs = CrossSection(pd.DataFrame({"x": x, "d": d, "y": d * x}), "y", "d", ("x",))
    p = uplift.policy(cs, x, value=3, cost=1)
    print(p.value)
    assert p.value["none"].value == pytest.approx(5.5, abs=1e-5)
    assert p.value["all"].value == pytest.approx(3.5, abs=1e-5)
