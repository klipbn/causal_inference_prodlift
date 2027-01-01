import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import ndtr, ndtri


def events(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(folder / "ehec.csv", float_precision="round_trip")
    d = data[(data.year < 2016) & (data.yexp2 != 2015)]
    panel = d.pivot(index="stfips", columns="year", values="dins")
    assert list(panel.columns) == list(range(2008, 2016))
    treated = d.groupby("stfips").yexp2.first().reindex(panel.index).eq(2014)
    changes = panel.sub(panel[2013], axis=0).drop(columns=2013).to_numpy()
    g, n = len(panel), panel.size
    a, b = changes[treated], changes[~treated]
    scores = np.vstack([(a - a.mean(0)) / len(a), -(b - b.mean(0)) / len(b)])
    cr1 = g / (g - 1) * (n - 1) / (n - 15)
    return a.mean(0) - b.mean(0), cr1 * (scores.T @ scores)


def half_length(s: float, bias: float) -> float:
    return brentq(
        lambda h: ndtr((h - bias) / s) + ndtr((h + bias) / s) - 1.95, bias, bias + 3 * s, xtol=1e-15
    )


def intervals(beta: np.ndarray, cov: np.ndarray) -> list[float]:
    # GLS design for a common gap slope and two free treatment effects.
    X = np.column_stack(([-5, -4, -3, -2, -1, 1, 2], np.eye(7)[:, 5:]))
    precision_X = np.linalg.solve(cov, X)
    v = np.linalg.solve(X.T @ precision_X, precision_X.T)[1]
    center = v @ beta
    h = ndtri(0.975) * np.sqrt(v @ cov @ v)

    # Second differences through 2014, omitting the normalized 2013 column.
    D = np.delete(np.diff(np.eye(8), n=2, axis=0)[:5], 5, axis=1)
    V = D @ cov @ D.T
    M = 0.01

    def objective(z):
        # Split four signed curvature weights into nonnegative parts.
        q = np.r_[z[:4] - z[4:], 1.0]
        s = np.sqrt(q @ V @ q)
        B = M * (1 + z.sum())
        length = half_length(s, B)
        # Implicit derivatives of the folded-normal coverage equation.
        db = np.tanh(length * B / s**2)
        ds = (length - B * db) / s
        grad = ds * (V @ q)[:4] / s
        return length / M, np.r_[grad, -grad] / M + db

    opt = minimize(
        objective,
        np.zeros(8),
        jac=True,
        bounds=[(0, None)] * 8,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-11},
    )
    z = opt.x
    if not opt.success or np.max(abs(np.minimum(z, opt.jac))) > 1e-6:
        raise ArithmeticError(opt.message)
    q = np.r_[z[:4] - z[4:], 1.0]
    adjusted = q @ D @ beta
    radius = half_length(np.sqrt(q @ V @ q), M * abs(q).sum())
    return [center - h, center + h, adjusted - radius, adjusted + radius]


def calculate(folder: Path) -> dict[str, list[float]]:
    beta, cov = events(folder)
    values = np.r_[intervals(beta, cov), beta, np.sqrt(cov.diagonal())]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")
    return {"did.honest": values.tolist()}


if __name__ == "__main__":
    result = calculate(Path("."))
    Path("results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
