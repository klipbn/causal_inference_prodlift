"""Independent calculations for the supplied study."""

from itertools import permutations
from math import log, prod, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


def regression(folder: Path) -> list[float]:
    data = pd.read_csv(folder / "darfur.csv", encoding="utf-8", float_precision="round_trip")
    columns = [
        "peacefactor",
        "directlyharmed",
        "age",
        "farmer_dar",
        "herder_dar",
        "pastvoted",
        "hhsize_darfur",
        "female",
    ]
    # Project out the full space of village indicators, including the constant.
    centered = data[columns] - data.groupby("village")[columns].transform("mean")
    values = centered.to_numpy(dtype=float)
    y, x = values[:, 0], values[:, 1:]
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    df = len(y) - data.village.nunique() - rank
    residual = y - x @ beta
    variance = residual @ residual / df
    se = sqrt(variance * np.linalg.inv(x.T @ x)[0, 0])
    coefficient = float(beta[0])
    f2 = (coefficient / se) ** 2 / df
    rv = (sqrt(f2**2 + 4 * f2) - f2) / 2
    return [coefficient, se, rv, f2 / (1 + f2)]


def calculate(folder: Path) -> dict[str, list[float]]:
    before, after = (1000, 0.02, 5), (1200, 0.018, 5.5)
    a, b = prod(before), prod(after)
    mean = (b - a) / log(b / a) if a != b else a
    lmdi = [mean * log(v / u) for u, v in zip(before, after)]

    gains = [[] for _ in before]
    for order in permutations(range(len(before))):
        state = list(before)
        for i in order:
            old = prod(state)
            state[i] = after[i]
            gains[i].append(prod(state) - old)
    shapley = [sum(g) / len(g) for g in gains]

    w0, w1 = np.array([0.6, 0.4]), np.array([0.4, 0.6])
    r0, r1 = np.array([0.1, 0.3]), np.array([0.11, 0.29])
    return {
        "sens.ovb": regression(folder),
        "sens.evalue": [r + sqrt(r * (r - 1)) for r in (3.9, 1.8)],
        "explain.kitagawa": [float((w1 - w0) @ (r1 + r0) / 2), float((r1 - r0) @ (w1 + w0) / 2)],
        "explain.lmdi": lmdi,
        "explain.shapley": shapley,
    }
