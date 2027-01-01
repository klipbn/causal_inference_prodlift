"""Прототип Callaway–Sant'Anna без ковариат: ячейки, четыре сводки и SE через вклад единиц.

Запуск: python -I research/prototypes/att_gt.py mpdta.csv research/golden/golden.json
Сверяет все строки R did для сценариев nev_dr и nyt_dr.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd


def cells(y: np.ndarray, cohort: np.ndarray, times: np.ndarray, control: str) -> tuple[list, np.ndarray, np.ndarray]:
    """y: единицы x периоды, cohort: первый период воздействия или inf. Возвращает ключи (g, t), ATT и вклад единиц."""
    n = len(y)
    keys, att, phi = [], [], []
    for g in np.unique(cohort[np.isfinite(cohort)]):
        treated = cohort == g
        for j in range(1, len(times)):
            t = times[j]
            base = int(np.searchsorted(times, g)) - 1 if t >= g else j - 1
            if base < 0:
                continue
            free = np.isinf(cohort) if control == "never" else (cohort > max(t, times[base])) & ~treated
            d = y[:, j] - y[:, base]
            m1, m0 = d[treated].mean(), d[free].mean()
            f = np.zeros(n)
            f[treated] = (d[treated] - m1) * n / treated.sum()
            f[free] = -(d[free] - m0) * n / free.sum()
            keys.append((g, t))
            att.append(m1 - m0)
            phi.append(f)
    return keys, np.array(att), np.array(phi).T


def average(att: np.ndarray, phi: np.ndarray, groups: np.ndarray, cohort: np.ndarray) -> tuple[float, np.ndarray]:
    """Среднее с весами P(G = g). Веса тоже оценены по выборке, поэтому добавляют свой вклад."""
    member = (cohort[:, None] == groups[None, :]).astype(float)
    p = member.mean(0)
    w = p / p.sum()
    value = float(att @ w)
    extra = (member - p) @ att / p.sum() - (member - p).sum(1) * value / p.sum()
    return value, phi @ w + extra


def se(phi: np.ndarray) -> float:
    return float(np.sqrt((phi**2).mean() / len(phi)))


def aggregate(keys: list, att: np.ndarray, phi: np.ndarray, cohort: np.ndarray, kind: str) -> tuple[dict, tuple[float, float]]:
    g, t = np.array(keys).T
    post = t >= g
    if kind == "simple":
        value, f = average(att[post], phi[:, post], g[post], cohort)
        return {}, (value, se(f))
    label, use = {"dynamic": (t - g, np.ones(len(g), bool)), "group": (g, post), "calendar": (t, post)}[kind]
    rows, parts = {}, []
    for k in np.unique(label[use]):
        pick = use & (label == k)
        value, f = average(att[pick], phi[:, pick], g[pick], cohort)
        rows[float(k)] = (value, se(f))
        if kind != "dynamic" or k >= 0:
            parts.append((k, value, f))
    values, infl = np.array([v for _, v, _ in parts]), np.array([f for _, _, f in parts]).T
    if kind == "group":
        value, f = average(values, infl, np.array([k for k, _, _ in parts]), cohort)
    else:
        value, f = float(values.mean()), infl.mean(1)
    return rows, (value, se(f))


def main() -> None:
    d = pd.read_csv(sys.argv[1]).sort_values(["countyreal", "year"])
    golden = json.load(open(sys.argv[2]))["values"]["did_mpdta"]
    times = np.sort(d.year.unique()).astype(float)
    y = d.lemp.to_numpy(float).reshape(-1, len(times))
    first = d["first.treat"].to_numpy(float).reshape(-1, len(times))[:, 0]
    cohort = np.where(first == 0, np.inf, first)
    checked, worst = 0, 0.0
    for scenario, control in (("mpdta_nev_dr", "never"), ("mpdta_nyt_dr", "not_yet")):
        keys, att, phi = cells(y, cohort, times, control)
        for r in (r for r in golden["r_did_attgt"] if r["scenario"] == scenario):
            i = keys.index((float(r["group"]), float(r["t"])))
            worst = max(worst, abs(att[i] - r["att"]), abs(se(phi[:, i]) / r["se"] - 1))
            checked += 1
        for kind in ("simple", "dynamic", "group", "calendar"):
            rows, overall = aggregate(keys, att, phi, cohort, kind)
            for r in (r for r in golden["r_did_aggte"] if r["scenario"] == scenario and r["type"] == kind):
                pairs = [(overall, (r["overall_att"], r["overall_se"]))]
                if r["egt"] is not None:
                    pairs.append((rows[float(r["egt"])], (r["att_egt"], r["se_egt"])))
                for ours, ref in pairs:
                    worst = max(worst, abs(ours[0] - ref[0]), abs(ours[1] / ref[1] - 1))
                checked += 1
    print(f"строк R сверено: {checked}, наибольшее расхождение ATT или SE: {worst:.1e}")


if __name__ == "__main__":
    main()
