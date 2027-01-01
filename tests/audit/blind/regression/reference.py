"""Balanced-panel calculations from cohort means."""

from pathlib import Path

import numpy as np
import pandas as pd


def panel(
    data: pd.DataFrame, unit: str, outcome: str, onset: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    wide = data.pivot(index=unit, columns="year", values=outcome)
    grouped = wide.groupby(onset)
    return grouped.mean(), grouped.size()


def employment(data: pd.DataFrame) -> dict[str, list[float]]:
    y, n = panel(data, "countyreal", "lemp", data.groupby("countyreal")["first.treat"].first())
    cohorts = sorted(set(n.index) - {0})
    years = y.columns
    # All exposed cells have free intercepts. Fit the additive part on untreated cells.
    g = np.repeat(y.index.to_numpy(), len(years))
    t = np.tile(years, len(y))
    design = np.column_stack(
        [np.ones(len(g))] + [g == a for a in cohorts] + [t == b for b in years[1:]]
    )
    exposed = (g > 0) & (t >= g)
    w = n.loc[g].to_numpy()
    root = np.sqrt(w * ~exposed)
    values = y.to_numpy().ravel()
    beta = np.linalg.lstsq(design * root[:, None], values * root, rcond=None)[0]
    att = np.average(values - design @ beta, weights=w * exposed)

    events = {}
    stacks = []
    for a in cohorts:
        gap = y.loc[a] - y.loc[0]
        for year in years:
            if year != a - 1:
                events.setdefault(year - a, []).append((gap[year] - gap[a - 1], n[a]))
        if a - 1 in years and a + 1 in years:
            controls = n[(n.index == 0) | (n.index > a + 1)]
            comparison = y.loc[controls.index].mul(controls, axis=0).sum() / controls.sum()
            diff = y.loc[a] - comparison
            stacks.append(([diff[a] - diff[a - 1], diff[a + 1] - diff[a - 1]], n[a]))
    dynamic = []
    for k in sorted(events):
        effects, counts = zip(*events[k])
        dynamic.append(np.average(effects, weights=counts))
    post = dynamic[sum(k < 0 for k in events) :]
    effects, counts = zip(*stacks)
    stacked = np.average(effects, axis=0, weights=counts)
    return {
        "did.etwfe": [att],
        "did.interaction_weighted": dynamic + [np.mean(post)],
        "did.stacked": [*stacked, stacked.mean()],
    }


def bacon(data: pd.DataFrame) -> list[float]:
    onset = data.loc[data.post > 0].groupby("sid").year.min()
    onset = onset.astype(float).reindex(data.sid.unique(), fill_value=np.inf)
    y, n = panel(
        data[["sid", "year"]].assign(outcome=np.log(data.homicide)), "sid", "outcome", onset
    )
    years = y.columns
    totals = np.zeros((3, 2))

    def add(
        kind: int, treated: float, control: float, before: np.ndarray, after: np.ndarray
    ) -> None:
        gap = y.loc[treated] - y.loc[control]
        effect = gap[after].mean() - gap[before].mean()
        weight = n[treated] * n[control] * before.sum() * after.sum()
        totals[kind] += [weight, weight * effect]

    for a in sorted(n.index.drop(np.inf)):
        add(0, a, np.inf, years < a, years >= a)
        for b in sorted(n.index[(n.index > a) & np.isfinite(n.index)]):
            middle = (years >= a) & (years < b)
            add(1, a, b, years < a, middle)
            add(2, b, a, middle, years >= b)
    weights, contributions = totals.T
    return [
        *(weights / weights.sum()),
        *(contributions / weights),
        contributions.sum() / weights.sum(),
    ]


def calculate(folder: Path) -> dict[str, list[float]]:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(folder / (name + ".csv"), encoding="utf-8", float_precision="round_trip")

    result = employment(read("mpdta"))
    result["did.bacon"] = bacon(read("castle"))
    return {label: list(map(float, values)) for label, values in result.items()}
