from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as pl
from prodlift.bridge import crosscheck
from prodlift.core.errors import DataProblem, MissingExtra


def test_shift_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(13)
    df = pd.DataFrame(
        {"y": rng.normal(size=100), "d": np.arange(100) % 2, "x": rng.normal(size=100)}
    )
    cs = pl.CrossSection(df, "y", "d", ("x",))
    e = pl.obs.regression(cs)
    assert e.se
    shifted = replace(e, absolute=e.absolute._replace(value=e.absolute.value + e.se))
    row = crosscheck(shifted, cs).iloc[0]
    assert row.package == "linearmodels"
    assert row.estimate == pytest.approx(e.absolute.value)
    assert row.delta_se == pytest.approx(1)
    assert row.explanation
    with pytest.raises(DataProblem):
        crosscheck(replace(e, se=0), cs)
    monkeypatch.setitem(__import__("sys").modules, "linearmodels", None)
    with pytest.raises(MissingExtra, match="linearmodels"):
        crosscheck(e, cs)
