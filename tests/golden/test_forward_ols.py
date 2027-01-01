"""Hand calculation with orthogonal, centered donors."""

import numpy as np
import pandas as pd

import prodlift as lift


def test_forward_orthogonal() -> None:
    # Pre target = 10 + 2x + z. Post adds 3 to this relationship.
    y = np.array([[7, 9, 11, 13, 18, 8], [-1, -1, 1, 1, 2, -2], [-1, 1, -1, 1, 1, -1]])
    i, t = np.indices(y.shape)
    df = pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "g": np.where(i.ravel() == 0, 4, 0)}
    )
    result = lift.synth.forward(lift.Panel(df, "i", "t", "y", cohort="g"))
    steps = result.tables["selection"]
    assert steps.unit.tolist() == [1, 2]
    expected = [0.8, 1]
    print(steps.r2, expected)
    np.testing.assert_allclose(steps.r2, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.absolute.value, 3, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.tables["path"].gap, [0, 0, 0, 0, 3, 3], atol=1e-12, rtol=0)
