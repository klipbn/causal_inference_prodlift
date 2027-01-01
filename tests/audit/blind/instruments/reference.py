from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2


def estimate(path: Path, names: list[str], prefix: str) -> dict[str, list[float]]:
    data = pd.read_csv(path, encoding="utf-8", float_precision="round_trip")[names].dropna()
    y, d, z, *controls = data.to_numpy(dtype=float).T
    n = len(y)
    x = np.column_stack([np.ones(n), *controls])
    q, _ = np.linalg.qr(x)

    def residual(v: np.ndarray) -> np.ndarray:
        return v - q @ (q.T @ v)

    y, d, z = map(residual, (y, d, z))
    zz = z @ z
    a, b = z @ y, z @ d
    beta = a / b
    se = np.linalg.norm(z * (y - beta * d)) / abs(b)

    # Weighted reduced-form residuals for HC1.
    u = z * (y - z * (a / zz))
    v = z * (d - z * (b / zz))
    scale = n / (n - x.shape[1] - 1)
    effective = b**2 / (scale * (v @ v))

    # Invert around beta, where the reduced-form contrast is zero.
    w = u - beta * v
    c = chi2.ppf(0.95, 1) * scale
    leading = b**2 - c * (v @ v)
    if leading <= 0:
        raise ValueError("AR set is unbounded")
    middle = c * (w @ v)
    radius = np.sqrt(middle**2 + leading * c * (w @ w))
    bounds = [beta + (-middle + sign * radius) / leading for sign in (-1, 1)]
    return {
        prefix + "iv.tsls": [float(beta), float(se)],
        prefix + "iv.liml": [float(beta), float(se)],
        prefix + "iv.effective_f": [float(effective)],
        prefix + "iv.anderson_rubin": list(map(float, bounds)),
    }


def calculate(folder: Path) -> dict[str, list[float]]:
    card = ["lwage", "educ", "nearc4", "exper", "black", "south", "married", "smsa"]
    return estimate(folder / "close_college.csv", card, "") | estimate(
        folder / "other_iv.csv", ["y", "d", "z", "x"], "other:"
    )
