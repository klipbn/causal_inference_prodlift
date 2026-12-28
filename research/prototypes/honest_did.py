"""Прототип Honest DiD (Rambachan, Roth, 2023) на numpy и scipy.

Запуск: python -I research/prototypes/honest_did.py research/golden/golden.json
Печатает наши интервалы рядом с опубликованными числами R HonestDiD.

Порядок периодов: pre отрицательных, базовый (в beta его нет), post положительных.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations

import numpy as np
from scipy import stats
from scipy.optimize import minimize


def _constraints(m: float, s: int, sign: int, pre: int, post: int) -> np.ndarray:
    """A * delta <= 0: после запуска шаг тренда не больше m шагов в s, до запуска шаг s наибольший."""
    step = np.diff(np.eye(pre + post + 1), axis=0)
    largest = sign * step[s]
    bound = np.vstack([np.tile(largest, (pre, 1)), np.tile(m * largest, (post, 1))])
    a = np.vstack([step - bound, -step - bound])
    a = a[(a**2).sum(1) > 1e-10]
    return np.delete(a, pre, axis=1)


def _dual_vertices(sd: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Вершины {g >= 0, g'sd = 1, x'g = 0}. От данных и от theta не зависят, поэтому считаются один раз."""
    rows, k = x.shape
    out = []
    for basis in map(list, combinations(range(rows), k + 1)):
        w = np.column_stack([sd, x])[basis].T
        if abs(np.linalg.det(w)) < 1e-12:
            continue
        g = np.linalg.solve(w, np.eye(k + 1)[0])
        if (g >= -1e-10).all():
            vertex = np.zeros(rows)
            vertex[basis] = np.clip(g, 0, None)
            out.append(vertex)
    return np.unique(np.round(out, 12), axis=0)


def _truncated_ppf(p: float, lo: float, up: float) -> float:
    upper, lower = stats.norm.sf(lo), stats.norm.sf(up)
    return float(stats.norm.isf(upper - p * (upper - lower)))


def relative_magnitudes(beta, sigma, pre, post, m, *, horizon=0, alpha=0.05, grid=None, draws=20_000, seed=0):
    """Гибридный условный тест C-LF. Множество - объединение по всем s и знакам."""
    se = float(np.sqrt(sigma[pre + horizon, pre + horizon]))
    if grid is None:
        grid = beta[pre + horizon] + np.linspace(-20, 20, 1601) * se
    kappa = alpha / 10
    size = (alpha - kappa) / (1 - kappa)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(grid), bool)
    others = [pre + i for i in range(post) if i != horizon]
    for s in range(pre):
        for sign in (1, -1):
            a = _constraints(m, s, sign, pre, post)
            a = a[(a[:, pre:] != 0).any(1)]
            cov = a @ sigma @ a.T
            g = _dual_vertices(np.sqrt(np.diag(cov)), a[:, others])
            # Граница наименее благоприятного случая для первого шага гибрида.
            noise = rng.multivariate_normal(np.zeros(len(a)), cov, draws, method="svd")
            lf = np.quantile((noise @ g.T).max(1), 1 - kappa)
            value = ((a @ beta) - grid[:, None] * a[:, pre + horizon]) @ g.T
            best, eta, gcov = value.argmax(1), value.max(1), g @ cov @ g.T
            for q in np.flatnonzero(~keep):
                k = best[q]
                if eta[q] > lf:
                    continue
                sd = np.sqrt(gcov[k, k])
                if sd < 1e-7:
                    keep[q] = eta[q] <= 0
                    continue
                rho = gcov[:, k] / sd**2
                rest, slope = value[q] - rho * eta[q], 1 - rho
                lo = max((rest[slope > 1e-9] / slope[slope > 1e-9]).tolist(), default=-np.inf)
                up = min((rest[slope < -1e-9] / slope[slope < -1e-9]).tolist(), default=np.inf)
                critical = max(0.0, _truncated_ppf(1 - size, lo / sd, min(up, lf) / sd))
                keep[q] = eta[q] / sd <= critical
    return float(grid[keep].min()), float(grid[keep].max())


def smoothness(beta, sigma, pre, post, m, *, horizon=0, alpha=0.05, steps=60):
    """Интервал фиксированной длины: линейный тренд сокращается, смещение ограничено m * |K v|_1."""
    target = np.eye(post)[horizon]
    time = np.r_[np.arange(-pre, 0), np.arange(1, post + 1)].astype(float)
    ts = np.arange(-pre, post + 1)
    kinks = [np.where(ts > s, ts - s, 0) if s >= 0 else np.where(ts < s, s - ts, 0) for s in range(-pre + 1, post)]
    k = np.delete(np.array(kinks, float), pre, axis=1)
    scale = 1 / sigma.diagonal().mean()

    def critical(t: float) -> float:
        return float(np.sqrt(stats.ncx2.ppf(1 - alpha, 1, t * t))) if t > 0 else float(stats.norm.ppf(1 - alpha / 2))

    # Старт: продолжаем до горизонта последний шаг перед базовым периодом.
    start = np.zeros(pre)
    start[-1] = horizon + 1.0
    v0 = np.r_[start, target]
    z0 = np.r_[start, np.abs(k @ v0)]

    def solve(bound: float) -> tuple[np.ndarray, float, float]:
        cons = [
            {"type": "eq", "fun": lambda z: time @ np.r_[z[:pre], target]},
            {"type": "ineq", "fun": lambda z: z[pre:] - k @ np.r_[z[:pre], target]},
            {"type": "ineq", "fun": lambda z: z[pre:] + k @ np.r_[z[:pre], target]},
            {"type": "ineq", "fun": lambda z: bound - z[pre:].sum()},
        ]
        fit = minimize(
            lambda z: scale * np.r_[z[:pre], target] @ sigma @ np.r_[z[:pre], target],
            z0, constraints=cons, method="SLSQP", options={"maxiter": 400, "ftol": 1e-12},
        )
        v = np.r_[fit.x[:pre], target]
        return v, float(np.sqrt(v @ sigma @ v)), float(np.abs(k @ v).sum())

    least = float(np.abs(k @ v0).sum())
    bounds = [least * 1e3] if m == 0 else np.linspace(least, least * 8, steps)
    v, sd, bias = min((solve(b) for b in bounds), key=lambda r: r[1] * critical(m * r[2] / r[1]))
    half = sd * critical(m * bias / sd)
    return float(v @ beta - half), float(v @ beta + half)


def main() -> None:
    honest = json.load(open(sys.argv[1]))["values"]["honest"]
    beta, sigma, ref = np.array(honest["betahat"]), np.array(honest["sigma"]), honest["published_R_HonestDiD_2014"]
    worst = 0.0
    for name, key, func in (("RM", "relative_magnitudes_C-LF", relative_magnitudes), ("SD", "smoothness_FLCI", smoothness)):
        for m, published in ref[key].items():
            ours = func(beta, sigma, 5, 2, float(m))
            gap = max(abs(a - b) for a, b in zip(ours, published, strict=True))
            worst = max(worst, gap)
            print(f"{name} m={m:>4}  наш [{ours[0]:.4f}; {ours[1]:.4f}]  R {published}  расхождение {gap:.4f}")
    print(f"наибольшее расхождение {worst:.4f}")


if __name__ == "__main__":
    main()
