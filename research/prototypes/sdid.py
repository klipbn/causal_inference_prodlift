"""Прототип Synthetic DiD (Arkhangelsky и др., 2021) на NNLS, без решателя выпуклых задач.

Запуск: python -I research/prototypes/sdid.py california_prop99.csv research/golden/golden.json
Сверяет эффект, веса и плацебо по всем 38 донорам, замеряет скорость на панели 40 x 60.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls


def simplex(a: np.ndarray, b: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """min |a w - b|^2 + ridge |w|^2 при w >= 0, sum w = 1; свободный член убран центрированием."""
    a, b = a - a.mean(0), b - b.mean()
    k = a.shape[1]
    if ridge > 0:
        a, b = np.vstack([a, np.sqrt(ridge) * np.eye(k)]), np.r_[b, np.zeros(k)]
    big = 1e3 * max(1.0, np.abs(a).max())
    w, _ = nnls(np.vstack([a, big * np.ones(k)]), np.r_[b, big])
    # NNLS выполняет сумму приближённо: решаем задачу точно на найденном носителе.
    s = np.flatnonzero(w > 1e-10)
    kkt = np.block([[a[:, s].T @ a[:, s], np.ones((len(s), 1))], [np.ones((1, len(s))), np.zeros((1, 1))]])
    exact = np.linalg.lstsq(kkt, np.r_[a[:, s].T @ b, 1.0], rcond=None)[0][:-1]
    out = np.zeros(k)
    out[s] = exact if (exact >= -1e-9).all() else w[s] / w[s].sum()
    return out


def sdid(y: np.ndarray, treated: np.ndarray, pre: int) -> tuple[float, np.ndarray, np.ndarray]:
    """y: единицы x периоды. Возвращает ATT, веса доноров, веса периодов до запуска."""
    co, tr = y[~treated], y[treated].mean(0)
    noise = np.diff(co[:, :pre], axis=1).std(ddof=1)
    zeta = (treated.sum() * (y.shape[1] - pre)) ** 0.25 * noise
    omega = simplex(co[:, :pre].T, tr[:pre], zeta**2 * pre)
    lam = simplex(co[:, :pre], co[:, pre:].mean(1), (1e-6 * noise) ** 2 * len(co))
    gap = tr - omega @ co
    return float(gap[pre:].mean() - lam @ gap[:pre]), omega, lam


def placebo(y: np.ndarray, treated: np.ndarray, pre: int) -> np.ndarray:
    """Каждый донор по очереди играет затронутую единицу."""
    co = y[~treated]
    return np.array([sdid(co, np.arange(len(co)) == i, pre)[0] for i in range(len(co))])


def main() -> None:
    m = pd.read_csv(sys.argv[1], sep=";").pivot(index="State", columns="Year", values="PacksPerCapita")
    ref = json.load(open(sys.argv[2]))["values"]["synth"]["sdid"]
    y, treated = m.to_numpy(float), m.index == "California"
    att, omega, lam = sdid(y, treated, 19)
    draws = placebo(y, treated, 19)
    print(f"ATT {att:.6f}, эталон {ref['att']:.6f}")
    print("веса доноров, наибольшее расхождение", round(max(abs(w - ref["unit_weights"].get(s, 0)) for s, w in zip(m.index[~treated], omega, strict=True)), 5))
    print("веса периодов, наибольшее расхождение", round(max(abs(w - ref["time_weights"].get(str(t), 0)) for t, w in zip(m.columns[:19], lam, strict=True)), 5))
    print(f"SE по всем донорам {draws.std():.4f}, эталон {ref['se_placebo_all_38_donors']:.4f}")
    rng = np.random.default_rng(0)
    z = rng.normal(size=(40, 1)) + 0.2 * rng.normal(size=(1, 60)).cumsum() + rng.normal(size=(40, 60))
    start = time.perf_counter()
    for i in range(10):
        one = np.arange(40) == i
        sdid(z, one, 50)
        placebo(z, one, 50)
    print(f"панель 40 x 60: {(time.perf_counter() - start) / 10 * 1000:.0f} мс на оценку вместе с 39 плацебо")


if __name__ == "__main__":
    main()
