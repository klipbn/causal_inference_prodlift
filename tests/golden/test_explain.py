import math
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from prodlift import explain


def test_formulas(golden: Callable[[str], Any]) -> None:
    a = {"traffic": 1000, "ctr": 0.02, "cpc": 5.0}
    b = {"traffic": 1200, "ctr": 0.018, "cpc": 5.5}
    for result, key in [
        (explain.lmdi(a, b, list(a)), "lmdi.contributions"),
        (explain.shapley(a, b, lambda d: math.prod(d.values())), "shapley_product"),
    ]:
        print(key, result.table.contribution.tolist())
        assert result.table.contribution.tolist() == pytest.approx(
            golden("formulas." + key), abs=1e-9
        )
    x = pd.DataFrame({"g": [0, 1], "w": [0.6, 0.4], "r": [0.1, 0.3]})
    y = x.assign(w=[0.4, 0.6], r=[0.11, 0.29])
    table = explain.kitagawa(x, y, "g", "r", "w").table
    print(table.contribution.to_dict())
    assert table.contribution.to_dict() == pytest.approx(golden("formulas.kitagawa"), abs=1e-9)
