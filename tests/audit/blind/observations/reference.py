"""Full-sample observational ATE calculations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


def _estimate(
    frame: pd.DataFrame, treatment: str, outcome: str, controls: pd.DataFrame
) -> dict[str, list[float]]:
    d = frame[treatment].to_numpy(dtype=float)
    y = frame[outcome].to_numpy(dtype=float)
    z = controls.to_numpy(dtype=float)
    # Rescale the finished columns for conditioning, retaining the intercept.
    x = np.column_stack((np.ones(len(d)), (z - z.mean(0)) / z.std(0)))
    predictions = []
    for arm in (0, 1):
        mask = d == arm
        beta, _, rank, _ = np.linalg.lstsq(x[mask], y[mask], rcond=None)
        if rank != x.shape[1]:
            raise ValueError("Rank deficient arm design")
        predictions.append(x @ beta)
    m0, m1 = predictions

    # Newton steps for the unpenalized Bernoulli likelihood.
    beta = np.zeros(x.shape[1])
    for _ in range(60):
        p = expit(x @ beta)
        gradient = x.T @ (d - p)
        if np.max(np.abs(gradient)) < 1e-9:
            break
        information = x.T @ ((p * (1 - p))[:, None] * x)
        beta += np.linalg.solve(information, gradient)
    else:
        raise ArithmeticError("Logistic score did not converge")
    if not np.all((p > 0) & (p < 1)):
        raise ArithmeticError("Boundary propensity")

    w1, w0 = d / p, (1 - d) / (1 - p)
    contrast = m1 - m0
    hajek = (w1 @ y) / w1.sum() - (w0 @ y) / w0.sum()
    score = contrast + w1 * (y - m1) - w0 * (y - m0)
    return {
        "obs.aipw": [float(score.mean()), float(score.std(ddof=1) / np.sqrt(len(d)))],
        "obs.regression": [float(contrast.mean())],
        "obs.ipw": [float(hajek)],
    }


def calculate(folder: Path) -> dict[str, list[float]]:
    main = pd.read_csv(
        folder / "nhefs_complete.csv", encoding="utf-8", float_precision="round_trip"
    )
    categories = ["sex", "race", "education", "exercise", "active"]
    indicators = pd.get_dummies(main[categories], columns=categories, drop_first=True, dtype=float)
    linear = main[["age", "smokeintensity", "smokeyrs", "wt71"]]
    controls = pd.concat([indicators, linear, linear.pow(2).add_suffix("_sq")], axis=1)
    results = _estimate(main, "qsmk", "wt82_71", controls)
    other = pd.read_csv(folder / "other_obs.csv", encoding="utf-8", float_precision="round_trip")
    extra = _estimate(other, "d", "y", other[["x", "v"]])
    results.update({"other:" + key: value for key, value in extra.items()})
    return results
