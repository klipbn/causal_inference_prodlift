import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection
from prodlift.uplift import gates, segments
from prodlift.uplift.segments import _heterogeneity, _p


def test_hand_calculation() -> None:
    # Within each arm [0,2] + shift, so Var(diff)=2. Q=4, tau²=6.
    frame = pd.DataFrame(
        {"x": [0] * 4 + [1] * 4, "d": [0, 0, 1, 1] * 2, "y": [0, 2, 1, 3, 0, 2, 5, 7]}
    )
    cs = CrossSection(frame, "y", "d", ("x",))
    table = segments(cs, "x")
    expected = [1.5, 4.5]
    print([e.absolute.value for e in table], expected)
    assert [e.absolute.value for e in table] == pytest.approx(expected)
    # Four independent equal variance contributions with one df each.
    # Q=4 now follows F(1,4), equivalently |t(4)| >= 2.
    assert table[0].meta["heterogeneity_p"] == pytest.approx(0.11611652351681556)
    assert table[1].meta["adjusted_p"] == pytest.approx(0.11611652351681556)
    # Constant outcomes per cell make every split exactly reproducible.
    frame.y = np.repeat([1, 2, 1, 6], 2)
    cs = CrossSection(pd.concat([frame] * 4, ignore_index=True), "y", "d", ("x",))
    result = gates(cs, cs.data.x, groups=2)
    assert [e.absolute.value for e in result] == [1, 5]


def test_binary_sampling_variance() -> None:
    # Laplace rates in the empty arms are 1/6 and 1/4.
    frame = pd.DataFrame(
        {"x": [0] * 6 + [1] * 6, "d": [0] * 4 + [1] * 2 + [0] * 4 + [1] * 2, "y": [0] * 11 + [1]}
    )
    table = segments(CrossSection(frame, "y", "d"), "x", shrink=False)
    expected = 5 / 144 + 3 / 32
    print(table[0].meta["raw_se"] ** 2, expected)
    assert table[0].meta["raw_se"] ** 2 == pytest.approx(expected)
    assert table[1].meta["raw"] == 0.5
    assert table[1].meta["raw_se"] ** 2 == pytest.approx(5 / 144 + 1 / 8)


def test_known_variance_limit() -> None:
    # With known variances the same Q=4 has the chi-square(1) tail.
    df = np.full(2, np.inf)
    overall = _heterogeneity(np.array([1.0, 5.0]), np.full(2, 2.0), df)
    contrasts = _p(np.array([-4.0, 4.0]), np.full(2, 4.0), df)
    expected = 0.04550026389636
    print(overall, expected)
    assert overall == pytest.approx(expected)
    assert contrasts == pytest.approx([0.04550026389636] * 2)
