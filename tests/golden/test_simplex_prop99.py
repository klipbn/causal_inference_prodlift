from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from prodlift.stats.simplex import solve


def test_prop99(dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], Any]) -> None:
    panel = dataset("prop99").pivot(index="Year", columns="State", values="PacksPerCapita")
    donors = panel.loc[panel.index < 1989].copy()
    target = donors.pop("California")
    fit = solve(donors.to_numpy(), target.to_numpy())
    ref = golden("synth.sc_outcomes_only.weights")
    expected = [ref.get(name, 0.0) for name in donors.columns]
    print("max weight error", np.max(np.abs(fit.weights - expected)))
    np.testing.assert_allclose(fit.weights, expected, atol=1e-5, rtol=0)
