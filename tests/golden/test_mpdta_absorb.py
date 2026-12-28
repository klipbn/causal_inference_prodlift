from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from prodlift.stats.demean import absorb


def test_mpdta_twfe(dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], float]) -> None:
    d = dataset("mpdta")
    treated = (d["first.treat"] > 0) & (d.year >= d["first.treat"])
    x, y = absorb(np.column_stack((treated, d.lemp)), (d.countyreal, d.year)).T
    assert x @ y / (x @ x) == pytest.approx(golden("did_mpdta.twfe_cr1.beta"), abs=1e-8)
