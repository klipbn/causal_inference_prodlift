from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def weights(A: np.ndarray, b: np.ndarray, penalty: float | None = None) -> np.ndarray:
    # On the simplex, subtracting b from each column gives the residual map.
    R = A - b[:, None]
    if penalty is not None:
        R -= R.mean(axis=0)
        R = np.vstack((R, np.sqrt(len(b)) * penalty * np.eye(A.shape[1])))
    w = np.zeros(R.shape[1])
    face = [int(np.argmin((R**2).sum(axis=0)))]
    w[face] = 1
    for _ in range(1000):
        # Solve on the affine hull by eliminating the first coordinate.
        base = R[:, face[0]]
        z = np.linalg.lstsq(R[:, face[1:]] - base[:, None], -base, rcond=None)[0]
        candidate = np.r_[1 - z.sum(), z]
        if candidate.min() < 0:
            old = w[face]
            bad = np.flatnonzero(candidate < 0)
            ratios = old[bad] / (old - candidate)[bad]
            w[face] += ratios.min() * (candidate - old)
            w[face.pop(bad[ratios.argmin()])] = 0
            continue
        w[face] = candidate
        g = R.T @ (R @ w)
        if w @ g - g.min() < 1e-10:
            assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
            return w
        face.append(int(g.argmin()))
    raise ArithmeticError("Simplex optimality check failed")


def its(y: np.ndarray, n: int) -> list[float]:
    t = np.arange(len(y))
    X = np.column_stack((np.ones(len(t)), t, t >= n, np.maximum(t - n, 0)))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    scores = X * (y - X @ beta)[:, None]
    meat = scores.T @ scores
    for lag in (1, 2):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / 3) * (cross + cross.T)
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ meat @ bread * len(t) / (len(t) - 4)
    return np.r_[beta, np.sqrt(cov.diagonal())].tolist()


def structural(y: np.ndarray, x: np.ndarray, n: int) -> list[float]:
    # Differencing integrates out the flat initial level.
    D = np.diff(np.eye(n), axis=0)
    a, b = D @ y[:n], D @ x[:n]
    m = n - 1

    def profile(f: float) -> tuple[float, float, float, float]:
        C = f * np.eye(m) + (1 - f) * (D @ D.T)
        beta = b @ np.linalg.solve(C, a) / (b @ np.linalg.solve(C, b))
        precision_residual = np.linalg.solve(C, a - beta * b)
        scale = (a - beta * b) @ precision_residual / m
        loss = (m * (1 + np.log(2 * np.pi * scale)) + np.linalg.slogdet(C)[1]) / 2
        return loss, beta, scale, precision_residual[-1]

    grid = np.linspace(0, 1, 101)
    losses = [profile(f)[0] for f in grid]
    candidates = [0.0, 1.0]
    for i in range(1, 100):
        if losses[i] <= min(losses[i - 1], losses[i + 1]):
            candidates.append(
                minimize_scalar(
                    lambda f: profile(f)[0],
                    method="bounded",
                    bounds=(grid[i - 1], grid[i + 1]),
                    options={"xatol": 1e-14},
                ).x
            )
    f = min(candidates, key=lambda f: profile(f)[0])
    loss, beta, scale, last = profile(f)
    level = y[n - 1] - beta * x[n - 1] - (1 - f) * last
    post = len(y) - n
    variance = scale * (
        post * f
        + 2 * (1 - f)
        - (1 - f) ** 2 * np.linalg.inv(f * np.eye(m) + (1 - f) * (D @ D.T))[-1, -1]
    )
    return [float((y[n:] - level - beta * x[n:]).mean()), float(np.sqrt(variance)), float(-loss)]


def calculate(folder: Path) -> dict[str, list[float]]:
    out = {}
    for name, start, prefix in [("prop99", 1989, ""), ("other_synth", 32, "other:")]:
        panel = (
            pd.read_csv(folder / (name + ".csv"), encoding="utf-8", float_precision="round_trip")
            .pivot(index="Year", columns="State", values="PacksPerCapita")
            .sort_index()
        )
        y = panel["California"].to_numpy()
        X = panel.drop(columns="California").to_numpy()
        n = int((panel.index < start).sum())
        A = X[:n]
        sc = weights(A, y[:n])
        out[prefix + "synth.sc"] = [float((y[n:] - X[n:] @ sc).mean())]
        noise = np.diff(A, axis=0).std(ddof=1)
        w = weights(A, y[:n], noise * (len(y) - n) ** 0.25)
        lam = weights(A.T, X[n:].mean(axis=0), noise * 1e-6)
        gap = y - X @ w
        out[prefix + "synth.sdid"] = [float(gap[n:].mean() - lam @ gap[:n])]
        if not prefix:
            out["series.its"] = its(y, n)
            out["series.structural"] = structural(y, X.mean(axis=1), n)
    return out
