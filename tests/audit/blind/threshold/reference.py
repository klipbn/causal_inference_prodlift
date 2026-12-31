from pathlib import Path

import numpy as np
import pandas as pd


def weights(x: np.ndarray, bandwidth: float, degree: int, term: int, right: bool) -> np.ndarray:
    """Map responses to one coefficient in original margin units."""
    u = x / bandwidth
    keep = (np.abs(u) < 1) & ((x >= 0) == right)
    design = np.vander(u[keep], degree + 1, increasing=True)
    root = np.sqrt(1 - np.abs(u[keep]))
    q, r = np.linalg.qr(root[:, None] * design)
    row = np.zeros_like(x, dtype=float)
    row[keep] = np.linalg.solve(r, q.T)[term] * root / bandwidth**term
    return row


def calculate(folder: Path) -> dict[str, list[float]]:
    data = pd.read_csv(folder / "senate.csv", encoding="utf-8", float_precision="round_trip")
    x, y = data[["margin", "vote"]].dropna().to_numpy(dtype=float).T
    sharp = np.zeros(2)
    for right, sign in [(False, -1), (True, 1)]:
        intercept = weights(x, 17.75439819268528, 1, 0, right)
        quadratic = weights(x, 28.028088587700314, 2, 2, right)
        level = intercept @ y
        bias = (intercept @ (x**2)) * (quadratic @ y)
        sharp += sign * np.array([level, level - bias])

    margins = data.margin.dropna().to_numpy(dtype=float)
    n = len(margins)
    low, high = np.percentile(margins, [25, 75])
    h = 2.5 * min(margins.std(), (high - low) / 1.349) * n ** (-0.2)
    points, counts = np.unique(margins, return_counts=True)
    cdf = counts.cumsum() / n
    contrast = weights(margins, h, 2, 1, True) - weights(margins, h, 2, 1, False)
    # Sum the slope weights at each distinct evaluation point.
    a = np.bincount(np.searchsorted(points, margins), weights=contrast)
    jump = a @ cdf
    # Each observation contributes to every CDF at or above its margin.
    scores = np.repeat(np.cumsum(a[::-1])[::-1], counts)
    se = scores.std(ddof=1) / np.sqrt(n)
    return {"rdd.sharp": sharp.tolist(), "rdd.density": [float(jump / se)]}
