"""Synthetic difference in differences for absorbing treatments."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import t as student

from ..core._panel import PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ..stats.simplex import solve

Float = NDArray[np.float64]
Index = NDArray[np.intp]
_ASSUMPTIONS = ("sdid.parallel",)


@dataclass
class _Group:
    units: Index
    pre: int
    post: int

    @property
    def cells(self) -> int:
        return len(self.units) * self.post


@dataclass
class _Fit:
    att: float
    omega: Float
    lam: Float


def _fit(co: Float, tr: Float, g: _Group, unit: bool, time: bool) -> _Fit:
    x = co[:, : g.pre]
    target = tr.mean(0)
    noise = np.diff(x, axis=1).std(ddof=1) if x.size - len(x) > 1 else 0.0
    omega = (
        solve(
            x.T, target[: g.pre], ridge=np.sqrt(g.cells) * noise**2 * g.pre, intercept=True
        ).weights
        if unit
        else np.full(len(co), 1 / len(co))
    )
    # A long history has many exact fits. The paper picks one with a ridge of 1e-6 noise,
    # which rounding hides. The least-norm weights are its limit for any SciPy release.
    lam = (
        solve(x, co[:, -g.post :].mean(1), intercept=True).weights
        if time
        else np.full(g.pre, 1 / g.pre)
    )
    # Contrast against one donor before reducing simplex weights.
    # Fixed reduction order keeps repeated estimates independent of BLAS alignment.
    gap = (tr - co[0]).mean(0) - np.einsum("i,ij->j", omega, co - co[0])
    return _Fit(float(gap[-g.post :].mean() - np.sum(lam * gap[: g.pre])), omega, lam)


def _groups(a: PanelArrays) -> tuple[Index, list[_Group]]:
    if not np.isfinite(a.Y).all() or not np.isfinite(a.D).all():
        raise DataProblem(tr("sc.balance"))
    if not np.all(a.weights == a.weights.flat[0]):
        raise DataProblem(tr("sdid.weights"))
    start = np.where(a.D.any(1), a.D.argmax(1), -1)
    donors = np.flatnonzero(start < 0)
    if len(donors) < 2 or len(donors) == len(start) or (np.diff(a.D, axis=1) < 0).any():
        raise NotIdentified(tr("sdid.design"))
    groups = []
    for pre in np.unique(start[start >= 0]):
        ids = np.flatnonzero(start == pre)
        post = int((~a.launch[ids[0], pre:]).sum())
        if pre < 2 or not post:
            raise NotIdentified(tr("sdid.design"))
        groups.append(_Group(ids, int(pre), post))
    return donors, groups


def _jackknife(y: Float, d: Index, groups: list[_Group], fits: list[_Fit]) -> Float:
    # Delete one shared donor across all cohorts, keeping fitted weights fixed.
    cells = sum(g.cells for g in groups)
    att = sum(g.cells * f.att for g, f in zip(groups, fits, strict=True)) / cells
    out = np.full(len(y), att)
    centered = y - y[d[0]]
    for g, f in zip(groups, fits, strict=True):
        if len(g.units) < 2 or np.max(f.omega) >= 1 - 1e-12:
            raise NotIdentified(tr("sdid.jackknife_error"))
        change = centered[:, -g.post :].mean(1) - centered[:, : g.pre] @ f.lam
        treated = change[g.units]
        co = change[d]
        out[d] += g.cells / cells * f.omega / (1 - f.omega) * (co - f.omega @ co)
        out[g.units] += g.cells / cells * (treated.mean() - treated) / (len(treated) - 1)
    return out


def _assignments(d: Index, sizes: list[int]) -> Iterator[tuple[list[Index], Index]]:
    """Cohorts are distinct, but permutations within a cohort are equivalent."""
    if not sizes:
        yield [], d
        return
    for positions in combinations(range(len(d)), sizes[0]):
        idx = list(positions)
        for rest, controls in _assignments(np.delete(d, idx), sizes[1:]):
            yield [d[idx], *rest], controls


def _exact_count(pool: int, sizes: list[int], draws: int) -> int:
    if sizes == [1]:
        return pool
    limit = max(999, draws)
    count = 1
    for size in sizes:
        # Build the binomial coefficient incrementally to bound even a single huge cohort.
        for k in range(1, min(size, pool - size) + 1):
            count = count * (pool - k + 1) // k
            if count > limit:
                return 0
        pool -= size
    return count


def _resample(
    y: Float,
    d: Index,
    groups: list[_Group],
    mode: str,
    draws: int,
    seed: int,
    unit: bool,
    time: bool,
) -> Float:
    rng = np.random.default_rng(seed)
    sizes = [len(g.units) for g in groups]
    n = sum(sizes)
    placebo = mode == "placebo"
    if placebo and len(d) <= n:
        raise NotIdentified(tr("sdid.pool"))
    count = _exact_count(len(d), sizes, draws) if placebo else 0
    exact = _assignments(d, sizes) if count else None
    out = np.empty(count or draws)
    cells = sum(g.cells for g in groups)
    for j in range(len(out)):
        if exact is not None:
            targets, controls = next(exact)
            co = y[controls]
        elif placebo:
            order = rng.permutation(d)
            targets = np.split(order[:n], np.cumsum(sizes)[:-1])
            co = y[order[n:]]
        else:
            targets = [rng.choice(g.units, len(g.units)) for g in groups]
            co = y[rng.choice(d, len(d))]
        out[j] = (
            sum(
                g.cells * _fit(co, y[t], g, unit, time).att
                for g, t in zip(groups, targets, strict=True)
            )
            / cells
        )
    return out


def _replication(groups: list[_Group], fits: list[_Fit], donors: int) -> tuple[float, float]:
    """Return Welch degrees of freedom and the share of variance a resample shows.

    Launch dates and the donor pool add independent noise. Resampling n units
    shows 1 - 1/n of the variance of their mean. A date with one unit shows
    nothing, and a separate check reports it.
    """
    share = np.array([g.cells for g in groups]) / sum(g.cells for g in groups)
    mix = np.sum([s * f.omega for s, f in zip(share, fits, strict=True)], axis=0)
    size = np.array([*(len(g.units) for g in groups), donors], dtype=float)
    spread = float(mix @ mix)
    part = np.r_[share**2 / size[:-1], spread]
    # Concentrated weights leave few effective donors.
    free = np.maximum(np.r_[size[:-1], 1 / spread] - 1, 1)
    use = size > 1
    total = part[use].sum()
    df = total**2 / np.sum(part[use] ** 2 / free[use])
    return float(df), float(part[use] @ (1 - 1 / size[use]) / total)


def _inference(
    att: float,
    values: Float,
    mode: str,
    level: float,
    resolution: float = 0.0,
    replication: tuple[float, float] = (np.inf, 1.0),
) -> tuple[Interval, float, float, float]:
    if mode == "placebo":
        se = float(values.std())
        minimum = 1 / (len(values) + 1)
        scores = np.sort(np.abs(values))
        p = (1 + int(np.count_nonzero(abs(att) - scores <= resolution))) / (len(values) + 1)
        # Invert the strict test p < alpha. A rank exactly at alpha stays inside.
        k = int(level * (len(values) + 1)) + 1
        radius = scores[k - 1] if k <= len(values) else np.inf
        if 0 < abs(att) - radius <= resolution:
            radius = abs(att)
    else:
        minimum = 0.0
        df, shown = replication
        se = float(
            values.std() * np.sqrt(len(values) - 1)
            if mode == "jackknife"
            else values.std(ddof=1) / np.sqrt(shown)
        )
        p = float(2 * student.sf(abs(att) / se, df)) if se else float(att == 0)
        radius = student.ppf((1 + level) / 2, df) * se
    return Interval(att, float(att - radius), float(att + radius)), se, p, minimum


@method(
    id="synth.sdid",
    needs=Panel,
    inference="placebo",
    estimands=("ATT",),
    designs=("single_event", "staged"),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1812.09970",),
    tier="certified",
    coverage=(
        "test_sdid_null.py::test_sdid_null",
        "test_sdid_null.py::test_few_resampled_units",
        "test_synth.py::test_seasonal_placebo",
    ),
    golden=("synth.sdid", "synth.did_2x2"),
)
def sdid(
    panel: Panel,
    *,
    inference: str = "placebo",
    unit_weights: bool = True,
    time_weights: bool = True,
    draws: int = 200,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate cell-weighted cohort ATT (Arkhangelsky et al., 2021).

    Requires parallel trends after weighting, balanced equally weighted
    cells and never-treated donors. Exclude partial launch periods.
    Subtract the weighted historical gap from the mean post gap.
    Disable both weight fits for ordinary DiD. Spatial placebo ranks
    assume exchangeable errors. The interval retains constant shifts
    with p >= 1 - level. Enumerate singleton placebos. For joint placebos,
    enumerate up to max(999, draws) distinct assignments. Above that
    threshold sample draws assignments using seed.
    Other intervals use fixed-weight jackknife or a refitted unit
    bootstrap stratified by cohort, conditioning on cohort sizes. Both need
    replication within every launch date, placebos do not. Student quantiles
    with Welch degrees of freedom replace the normal ones of the paper, and
    the bootstrap variance is corrected for the number of resampled units.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=np.repeat([1,2,3],3), t=[1,2,3]*3,
    ...     y=[0,0,2]+[0]*6, g=[3]*3+[0]*6))
    >>> sdid(Panel(df,"i","t","y",cohort="g")).absolute.value
    2.0
    """
    if (
        inference not in ("bootstrap", "jackknife", "placebo")
        or not 0 < level < 1
        or not isinstance(draws, int)
        or draws < 2
    ):
        raise invalid_field("level / inference / draws")
    a = panel.arrays()
    d, groups = _groups(a)
    # Both simplex regressions absorb unit offsets, as does the time contrast.
    y = a.Y - a.Y[:, :1]
    fits = [_fit(y[d], y[g.units], g, unit_weights, time_weights) for g in groups]
    cells = sum(g.cells for g in groups)
    att = sum(g.cells * f.att for g, f in zip(groups, fits, strict=True)) / cells
    observed = float(sum(a.Y[g.units, -g.post :].sum() for g in groups) / cells)
    values = (
        _jackknife(y, d, groups, fits)
        if inference == "jackknife"
        else _resample(y, d, groups, inference, draws, seed, unit_weights, time_weights)
    )
    return _effect(panel, a, d, groups, fits, cells, att, observed, values, inference, level)


def _hidden_noise(
    groups: list[_Group], fits: list[_Fit], donors: int, mode: str
) -> tuple[Check, ...]:
    """Report designs whose resamples miss a part of the variance."""
    if mode == "bootstrap":
        # Resampling one unit within its cohort always returns the same unit.
        cells = sum(g.cells for g in groups)
        lone = sum(g.cells for g in groups if len(g.units) == 1) / cells
        bad = lone >= 0.5
        check = Check("sdid.lone", "fail" if bad else "warn", bad, lone, 0.5, {"summary": True})
        return (check,) if lone else ()
    treated = sum(len(g.units) for g in groups)
    enough = max(20, 2 * treated)
    # Time weights fit the donors, so donors look less noisy than new units would.
    if mode == "jackknife" and donors < enough and any(np.ptp(f.lam) > 0 for f in fits):
        params = {"treated": treated, "summary": True}
        return (Check("sdid.fitted_time", "warn", False, donors, enough, params),)
    return ()


def _tables(
    panel: Panel, a: PanelArrays, d: Index, groups: list[_Group], fits: list[_Fit]
) -> dict[str, pd.DataFrame]:
    times = panel.data[panel.time].drop_duplicates().sort_values().to_numpy()
    weights = []
    history = []
    rows = []
    for g, f in zip(groups, fits, strict=True):
        t = times[g.pre]
        weights.append(pd.DataFrame({"cohort": t, "unit": a.units[d], "weight": f.omega}))
        history.append(pd.DataFrame({"cohort": t, "time": times[: g.pre], "weight": f.lam}))
        rows.append({"cohort": t, "cells": g.cells, "att": f.att})
    return {
        "weights": pd.concat(weights, ignore_index=True),
        "time_weights": pd.concat(history, ignore_index=True),
        "cohorts": pd.DataFrame(rows),
    }


def _effect(
    panel: Panel,
    a: PanelArrays,
    d: Index,
    groups: list[_Group],
    fits: list[_Fit],
    cells: int,
    att: float,
    observed: float,
    values: Float,
    inference: str,
    level: float,
) -> Effect:
    resolution = np.finfo(float).eps * max(a.Y.shape) * np.max(abs(a.Y[~a.launch]))
    replication = _replication(groups, fits, len(d))
    interval, se, p, minimum = _inference(att, values, inference, level, resolution, replication)
    checks: tuple[Check, ...] = (
        Check("sdid." + inference, "pass", statistic=minimum, params={"summary": True}),
    )
    if minimum >= 0.05:
        checks += (Check("sc.coarse", "warn", params={"summary": True}),)
    checks += _hidden_noise(groups, fits, len(d), inference)
    tables = _tables(panel, a, d, groups, fits)
    tables[inference] = pd.DataFrame({"att": values})
    if inference == "placebo" and len(a.Y) - len(d) == 1:
        tables[inference]["unit"] = a.units[d]
    elif inference == "jackknife":
        tables[inference]["omitted"] = a.units
    return Effect(
        "synth.sdid",
        panel.outcome,
        "ATT",
        interval,
        se=se,
        p_value=p,
        level=level,
        observed=observed,
        counterfactual=observed - att,
        inference=inference,
        checks=checks,
        claim=decide_claim("synth.sdid", "staged" if len(groups) > 1 else "single_event", checks),
        assumptions=_ASSUMPTIONS,
        n={"treated": len(a.Y) - len(d), "donors": len(d), "cells": cells},
        tables=tables,
        meta={"min_p_value": minimum},
    )
