"""Unweighted estimates for balanced panels."""

from pathlib import Path

import numpy as np
import pandas as pd


def demean(x: np.ndarray) -> np.ndarray:
    return x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()


def calculate(folder: Path) -> dict[str, list[float]]:
    results = {}
    for filename, prefix in [("mpdta.csv", ""), ("other_panel.csv", "other:")]:
        data = pd.read_csv(folder / filename, encoding="utf-8", float_precision="round_trip")
        panel = data.pivot(index="countyreal", columns="year", values="lemp")
        y = panel.to_numpy(float)
        years = panel.columns.to_numpy()
        groups = data.groupby("countyreal")["first.treat"]
        assert groups.nunique().eq(1).all() and np.isfinite(y).all()
        g = groups.first().loc[panel.index].to_numpy()
        exposed = (g[:, None] != 0) & (years >= g[:, None])
        units, periods = y.shape

        total = 0.0
        for start in np.unique(g[g != 0]):
            cohort = g == start
            baseline = panel[start - 1].to_numpy()
            for t in years[years >= start]:
                controls = (g == 0) | (g > t)
                change = panel[t].to_numpy() - baseline
                total += cohort.sum() * (change[cohort].mean() - change[controls].mean())
        results[prefix + "did.att_gt"] = [float(total / exposed.sum())]

        if not prefix:
            delta = (panel[2006] - panel[2005]).to_numpy()
            results["did.two_by_two"] = [float(delta[g == 2006].mean() - delta[g == 0].mean())]

        # Absorb unit intercepts using each unit's untreated observations.
        pre = (~exposed).astype(float)
        counts = pre.sum(1)
        normal = np.diag(pre.sum(0)) - pre.T @ (pre / counts[:, None])
        rhs = (pre * y).sum(0) - pre.T @ ((pre * y).sum(1) / counts)
        time = np.r_[0.0, np.linalg.solve(normal[1:, 1:], rhs[1:])]
        unit = (pre * (y - time)).sum(1) / counts
        effects = y - unit[:, None] - time
        results[prefix + "did.imputation"] = [float(effects[exposed].mean())]

        x = demean(exposed.astype(float))
        z = demean(y)
        ss = (x * x).sum()
        beta = (x * z).sum() / ss
        scores = (x * (z - beta * x)).sum(1)
        correction = units / (units - 1) * (y.size - 1) / (y.size - periods - 1)
        se = np.sqrt(correction * (scores @ scores)) / ss
        results[prefix + "did.twfe"] = [float(beta), float(se)]
    return results
