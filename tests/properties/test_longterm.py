import numpy as np
import pandas as pd
import pytest

from prodlift import Mean, Trial
from prodlift.core.errors import DataProblem
from prodlift.longterm import ppi, surrogate_index


def test_uninformative_and_rare() -> None:
    df = pd.DataFrame(
        {
            "a": np.repeat([0, 1], 400),
            "s": 1.0,
            "m": np.tile([1, 0], 400),
            "y": np.tile([1, 0, 0, 0, 0, 0, 0, 0], 100),
        }
    )
    trial = Trial(df, "a", 0, (Mean("s", "s"),))
    r = ppi(trial, metric="y", surrogates=["s"], labeled="m")
    assert r.se == pytest.approx((2 * 0.25 * 0.75 / 199) ** 0.5)
    assert any(c.id == "longterm.rare" and c.status == "warn" for c in r.checks)
    with pytest.raises(DataProblem):
        ppi(trial, metric="y", surrogates=["s"], labeled="s_missing")


def test_bypass() -> None:
    rng = np.random.default_rng(42)
    n = 20000
    a = np.repeat([0, 1], n // 2)
    s = rng.normal(size=n)
    history = pd.DataFrame({"s": s, "y": s + rng.normal(size=n)})
    trial = Trial(
        history.assign(a=a, y=history.y + a, m=np.arange(n) % 2), "a", 0, (Mean("s", "s"),)
    )
    r = ppi(trial, metric="y", surrogates=["s"], labeled="m")
    index = surrogate_index(trial, history=history, surrogates=["s"], outcome="y")
    assert abs(r.absolute.value - 1) < 0.06
    assert abs(index.absolute.value) < 0.06
    bounds = index.tables["sensitivity"].ate
    assert bounds.min() < 0 and bounds.max() > 1
    assert index.claim == "causal_if"
