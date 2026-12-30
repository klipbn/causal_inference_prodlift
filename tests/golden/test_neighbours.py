import pandas as pd
import pytest

import prodlift as lift


def test_joint_se() -> None:
    # Net changes are (1,3,5) and (0,2,4), each centered sum of squares is 8.
    d = pd.DataFrame({"i": range(6), "t": 1, "g": [2] * 3 + [0] * 3, "y": 20, "b": 40})
    post = d.assign(t=2, y=[25, 29, 33, 20, 24, 28], b=[36, 34, 32, 40, 38, 36])
    p = lift.Panel(
        pd.concat([d, post], ignore_index=True), "i", "t", "y", cohort="g", related=("b",)
    )
    s = lift.Study(p, question="Net?", assignment="staged", primary="did.two_by_two")
    net = s.run().neighbours[-1]
    expected = 1
    print(net.absolute.value, expected)
    assert net.absolute.value == pytest.approx(expected)
    assert net.se == pytest.approx((2 * 8 / 3**2) ** 0.5)
