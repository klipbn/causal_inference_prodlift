from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import t

from prodlift.stats.delta import relative


def test_fieller_welch(
    dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], list[float]]
) -> None:
    frame = dataset("nsw_mixtape")
    # make_golden.py preserves the Stata column precision for all reductions.
    assert frame.re78.dtype == np.float32
    a, b = (frame.loc[frame.treat == arm, "re78"] for arm in (1, 0))
    va, vb = a.var() / len(a), b.var() / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    cov = np.array([[va + vb, -vb], [-vb, vb]])
    result = relative(a.mean() - b.mean(), b.mean(), cov, level=0.95, df=df)
    assert result is not None
    print(result[1:])
    assert result[1:] == pytest.approx(
        golden("experiments.mean_rel_fieller_welch"), rel=1e-6, abs=0
    )


def test_fieller_welch_float64(dataset: Callable[[str], pd.DataFrame]) -> None:
    """Repeat the reference root search after the contract's float64 conversion."""
    frame = dataset("nsw_mixtape")
    a, b = (frame.loc[frame.treat == arm, "re78"].to_numpy(dtype=float) for arm in (1, 0))
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    q = t.ppf(0.975, df)
    treated, control = a.mean(), b.mean()

    def gap(r: float) -> float:
        return float(abs(treated - r * control) - q * np.sqrt(va + r**2 * vb))

    mid = treated / control
    expected = (brentq(gap, 0, mid) - 1, brentq(gap, mid, 5 * mid) - 1)
    result = relative(treated - control, control, [[va + vb, -vb], [-vb, vb]], level=0.95, df=df)
    assert result is not None
    print(result[1:], expected)
    assert result[1:] == pytest.approx(expected, rel=1e-12, abs=0)
    from prodlift import Mean, Trial, experiment

    trial = Trial(frame, "treat", 0, (Mean("income", "re78"),))
    public = experiment.mean(trial, metric="income")
    assert public.relative is not None
    assert public.relative[1:] == pytest.approx(expected, rel=1e-12, abs=0)
