from typing import Any

import numpy as np

from prodlift import CrossSection, data, rdd


def test_fuzzy_senate(golden: Any) -> None:
    ref = golden("rd_iv.rd_senate")
    df = data.load("senate")[["vote", "margin"]].dropna()
    df["eligible"] = df.margin >= 0
    result = rdd.fuzzy(
        CrossSection(df, "vote", "eligible", running="margin"), h=ref["h"], b=ref["b"]
    )
    row = ref["robust"]
    print(result.absolute, result.se)
    np.testing.assert_allclose(
        [*result.absolute, result.se], [row["coef"], *row["ci"], row["se"]], atol=1e-5, rtol=0
    )
