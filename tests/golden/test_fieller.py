from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from prodlift.stats.delta import relative


def test_fieller_welch(
    dataset: Callable[[str], pd.DataFrame], golden: Callable[[str], list[float]]
) -> None:
    frame = dataset("nsw_mixtape")
    a, b = (frame.loc[frame.treat == arm, "re78"] for arm in (1, 0))
    va, vb = a.var() / len(a), b.var() / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    cov = np.array([[va + vb, -vb], [-vb, vb]])
    result = relative(a.mean() - b.mean(), b.mean(), cov, level=0.95, df=df)
    assert result is not None
    assert result[1:] == pytest.approx(
        golden("experiments.mean_rel_fieller_welch"), rel=1e-6, abs=0
    )
