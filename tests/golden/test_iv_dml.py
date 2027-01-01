"""Independent fixed-fold least-squares reference for both orthogonal scores."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from prodlift import CrossSection, iv


@pytest.mark.parametrize("binary", [False, True])
def test_fixed_folds(binary: bool) -> None:
    rng = np.random.default_rng(197)
    x, u, v = rng.normal(size=(3, 600))
    z = rng.binomial(1, 0.5, len(x))
    d = (z + x + u > 0).astype(float)
    y = 2 * d + x + u + v
    cs = CrossSection(pd.DataFrame({"y": y, "d": d, "z": z, "x": x}), "y", "d", ("x",), ("z",))
    folds = np.arange(len(x)) % 3
    method = iv.dml_iivm if binary else iv.dml_pliv
    e = method(cs, LinearRegression(), LinearRegression(), DummyRegressor(), folds=folds)
    design = np.column_stack([np.ones(len(x)), x])
    targets = np.column_stack([y, d])
    moments = np.zeros_like(targets)
    for k in range(3):
        test = folds == k
        p = z[~test].mean()
        for arm in [0, 1] if binary else [None]:
            train = ~test if arm is None else ~test & (z == arm)
            coef = np.linalg.lstsq(design[train], targets[train], rcond=None)[0]
            fit = design[test] @ coef
            residual = targets[test] - fit
            if arm is None:
                moments[test] = (z[test, None] - p) * residual
            else:
                weight = (z[test, None] == arm) / (p if arm else 1 - p)
                moments[test] += (2 * arm - 1) * (fit + weight * residual)
    a, b = moments.T
    theta = a.mean() / b.mean()
    se = np.sqrt(np.mean((a - theta * b) ** 2) / len(x)) / abs(b.mean())
    error = max(abs(e.absolute.value - theta), abs(e.se - se))
    print(method.__name__, "max absolute error", error)
    assert error < 1e-10
    assert e.to_json()
