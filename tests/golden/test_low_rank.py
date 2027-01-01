from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

import prodlift as lift


def test_mc_prop99(dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], Any]) -> None:
    df = dataset("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    r = lift.synth.matrix_completion(lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g"))
    print(r.absolute.value, r.meta["lambda"])
    assert abs(r.absolute.value - golden("synth.published_sdid_paper_table1.MC")[0]) <= 1
