from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def summarize(a: np.ndarray, b: np.ndarray) -> list[float]:
    """Solve the pooled moment mean(b - a * theta) = 0."""
    theta = b.mean() / a.mean()
    influence = (b - a * theta) / a.mean()
    return [float(theta), float(np.sqrt(np.mean(influence**2) / len(b)))]


def calculate(folder: Path) -> dict[str, list[float]]:
    data = pd.read_csv(folder / "sipp1991.csv", encoding="utf-8", float_precision="round_trip")
    controls = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
    x = data[controls].to_numpy(dtype=np.float64)
    y = data.net_tfa.to_numpy(dtype=np.float64)
    d = data.e401.to_numpy(dtype=np.float64)
    folds = np.arange(len(y)) % 5
    ell, m, g0, g1, p = np.empty((5, len(y)))
    for k in range(5):
        test = folds == k
        train = ~test

        def ols(target: np.ndarray, rows: np.ndarray, test: np.ndarray = test) -> np.ndarray:
            model = LinearRegression().fit(x[rows], target[rows])
            return model.predict(x[test])

        ell[test] = ols(y, train)
        m[test] = ols(d, train)
        g0[test] = ols(y, train & (d == 0))
        g1[test] = ols(y, train & (d == 1))
        propensity = make_pipeline(
            StandardScaler(), LogisticRegression(C=1e6, max_iter=5000, tol=1e-10)
        )
        propensity.fit(x[train], d[train])
        p[test] = propensity.predict_proba(x[test])[:, 1]

    v = d - m
    p = np.clip(p, 0.01, 0.99)
    ate = g1 - g0 + d * (y - g1) / p - (1 - d) * (y - g0) / (1 - p)
    return {
        "obs.dml_plr": summarize(v**2, v * (y - ell)),
        "obs.dml_irm": summarize(np.ones_like(d), ate),
    }
