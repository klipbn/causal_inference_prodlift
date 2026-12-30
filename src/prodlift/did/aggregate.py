"""Callaway–Sant'Anna summaries and joint inference for ATT and untreated means."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import t as student

from ..core._panel import PanelArrays
from ..core.checks import Check
from ..core.effect import Interval
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..stats.delta import relative
from ..stats.resample import uniform_band
from ._cells import Float, cluster_sums

Codes = NDArray[np.intp]


@dataclass
class Part:
    value: Float
    influence: Float
    mass: float
    members: Float


def _part(a: PanelArrays, onset: Codes, rows: pd.DataFrame, phi: Float, fixed: bool) -> Part:
    """Differentiate both normalized means including their common denominator."""
    n = len(onset)
    mass = float(rows.weight.sum())
    members = np.zeros(n)
    joint = np.zeros((n, 2))
    for r in rows.itertuples():
        use = (onset == r.start) & np.isfinite(a.Y[:, r.j]) & np.isfinite(a.Y[:, r.k])
        w = a.weights[use, r.j]
        members[use] += w
        joint[:, 0] += phi[:, r.Index] * (r.weight / n)
        if not fixed:
            joint[use, 0] += w * r.att
        joint[use, 1] += w * a.Y[use, r.j]
    att = float(rows.weight @ rows.att / mass)
    value = np.array([att, joint[:, 1].sum() / mass - att])
    if fixed:
        # BJS conditions on the assignment and the target weights.
        joint[:, 1] -= members * (value[0] + value[1])

    joint[:, 1] -= joint[:, 0]
    if not fixed:
        joint -= members[:, None] * value
    return Part(value, joint * (n / mass), mass, members)


def _overall(parts: list[Part], group: bool, fixed: bool) -> Part:
    """Weight groups by mean exposure mass, calendar and event times equally."""
    if len(parts) == 1:
        return parts[0]
    weights = np.array([p.mass if group else 1.0 for p in parts])
    value = np.average([p.value for p in parts], axis=0, weights=weights)
    f = np.zeros_like(parts[0].influence)
    for p, w in zip(parts, weights, strict=True):
        f += w * p.influence
        if group and not fixed:
            f += len(f) * p.members[:, None] * (p.value - value)
    return Part(
        value,
        f / weights.sum(),
        float(weights.sum()),
        sum((p.members for p in parts), np.zeros(len(f))),
    )


def _balance(rows: pd.DataFrame, first: int, horizon: int) -> pd.DataFrame:
    post = rows[rows.event.between(first, horizon)]
    counts = post.groupby("start").size()
    keep = counts[counts == horizon - first + 1].index
    if not len(keep):
        raise NotIdentified(tr("did.support"))
    rows = rows[rows.start.isin(keep) & (rows.event <= horizon)]
    return rows[rows.groupby("event").start.transform("size") == len(keep)]


def cluster_df(count: int) -> float:
    """Use a Student reference for pointwise inference with fewer than 30 clusters."""
    return count - 1 if count < 30 else np.inf


def calibration(count: int, fitted: int) -> tuple[float, float]:
    """Return reference df and the scale for uncorrected cluster means."""
    if fitted:
        return count - fitted, float(np.sqrt(count / (count - fitted)))
    return cluster_df(count), 1.0


def intervals(
    table: pd.DataFrame,
    phi: Float,
    codes: Codes,
    level: float,
    rng: np.random.Generator | None,
    *,
    fitted: int = 0,
    extra: Float | None = None,
) -> Float:
    sums = cluster_sums(phi, codes)
    count = len(sums)
    if extra is not None:
        sums = np.vstack((sums, extra))
    table["se"] = np.linalg.norm(sums, axis=0)
    df, scale = calibration(count, fitted)
    q = student.ppf((1 + level) / 2, df) * scale
    table["low"] = table.att - q * table.se
    table["high"] = table.att + q * table.se
    if rng is not None:
        table["low"], table["high"] = uniform_band(sums, table.att, level=level, rng=rng)
    return sums


@dataclass
class Summary:
    value: float
    se: float
    base: float
    ratio: Interval | None
    checks: tuple[Check, ...]
    influence: Float
    tables: dict[str, pd.DataFrame]


def summarize(
    a: PanelArrays,
    table: pd.DataFrame,
    phi: Float,
    codes: Codes,
    kind: str,
    horizon: int | None,
    first_post: int,
    level: float,
    rng: np.random.Generator | None,
    fixed: bool = False,
    fitted: int = 0,
    extra: dict[str, Float] | None = None,
) -> Summary:
    assert a.cohort is not None
    onset = np.searchsorted(a.periods.astype(object), a.cohort.astype(object))
    rows = table[~table.launch]
    if horizon is not None:
        rows = _balance(rows, first_post, horizon)
    post = rows[rows.event >= 0]
    if post.empty:
        raise NotIdentified(tr("did.support"))
    tables = {"group_time": table.drop(columns=["j", "k", "start"])}
    checks = []
    if kind == "simple":
        overall = _part(a, onset, post, phi, fixed)
    else:
        path, parts, changed = _path(a, onset, rows if kind == "event" else post, phi, kind, fixed)
        phi = np.column_stack([p.influence[:, 0] for p in parts])
        sums = intervals(
            path, phi, codes, level, rng, fitted=fitted, extra=extra[kind] if extra else None
        )
        tables[kind] = path
        if kind == "event":
            tables["event_cov"] = pd.DataFrame(sums.T @ sums)
            parts = [p for t, p in zip(path.event, parts, strict=True) if t >= 0]
            if changed:
                checks.append(Check("did.composition", "warn", params={"summary": True}))
        overall = _overall(parts, kind == "group", fixed)
    joint = cluster_sums(overall.influence, codes)
    cov = joint.T @ joint
    if extra:
        cov += extra["joint"].T @ extra["joint"]
    att, base = overall.value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        df, scale = calibration(len(joint), fitted)
        ratio = relative(att, base, cov * scale**2, level=level, df=df)
    if ratio is None:
        checks.append(Check("stats.unbounded", "warn"))
    return Summary(
        float(att),
        float(np.sqrt(cov[0, 0])),
        float(base),
        None if ratio is None else Interval(*ratio),
        tuple(checks),
        phi,
        tables,
    )


def _path(
    a: PanelArrays, onset: Codes, rows: pd.DataFrame, phi: Float, kind: str, fixed: bool
) -> tuple[pd.DataFrame, list[Part], bool]:
    records = []
    parts = []
    compositions = set()
    for key, subset in rows.groupby("t" if kind == "calendar" else kind):
        part = _part(a, onset, subset, phi, fixed)
        if kind == "group":
            part.mass /= len(subset)
            part.members /= len(subset)
        parts.append(part)
        compositions.add(frozenset(subset.start))
        records.append((key, part.value[0], subset.start.nunique(), np.count_nonzero(part.members)))
    return (
        pd.DataFrame(records, columns=[kind, "att", "cohorts", "units"]),
        parts,
        len(compositions) > 1,
    )
