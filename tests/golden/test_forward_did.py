"""Hand calculation of Forward DID (Li, 2024) with an intercept and equal weights."""

import numpy as np
import pandas as pd

import prodlift as lift


def test_forward_hand() -> None:
    # Pre-launch deviations from the target path: e, -1.4e and c, with e'c = 0.
    target = np.array([-1.5, 0.5, -0.5, 1.5])
    e, c = np.array([0.5, -0.5, 0.5, -0.5]), np.array([1, 1, -1, -1])
    y = np.array(
        [
            [*(12.5 + target), 20.5, 21.5],
            [*(3 + target + c), 9, 9],
            [*(5 + target + e), 7, 8],
            [*(7 + target - 1.4 * e), 11, 8],
        ]
    )
    i, t = np.indices(y.shape)
    df = pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "g": np.where(i.ravel() == 0, 4, 0)}
    )
    result = lift.synth.forward(lift.Panel(df, "i", "t", "y", cohort="g"))
    steps = result.tables["selection"]
    # Alone: 1 - 1/5. Together: 1 - 0.04/5. The third donor lowers the fit to 1 - 4.16/45.
    assert steps.unit.tolist() == [2, 3]
    expected = [0.8, 0.992]
    print(steps.r2, expected)
    np.testing.assert_allclose(steps.r2, expected, atol=1e-12, rtol=0)
    # The equal-weight group moves by three and two after launch, the target by eight and nine.
    np.testing.assert_allclose(result.tables["path"].gap[4:], [5, 7], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.absolute.value, 6, atol=1e-12, rtol=0)
