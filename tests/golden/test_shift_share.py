import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, iv


def test_four_shocks():
    # Symmetric unit shares, centered shocks (-3,-1,1,3), treatment = shock.
    # Residuals (1,-1,-1,1) are orthogonal to both intercept and shock.
    # Leverages (.7,.3,.3,.7) give HC3 variance (200 + 200/49) / 400.
    z = np.array([-3, -1, 1, 3])
    df = pd.DataFrame({"d": z, "y": 2 * z + [1, -1, -1, 1]})
    e = iv.shift_share(CrossSection(df, "y", "d"), np.eye(4), z)
    expected = 2
    print(e.absolute.value, expected)
    assert e.absolute.value == pytest.approx(expected)
    assert e.se == pytest.approx(5 / 7)
    assert e.meta["effective_shocks"] == 4
