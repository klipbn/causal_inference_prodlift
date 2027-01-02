"""Donor-placebo inference following the placebo principle in arXiv:1812.09970."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import wraps
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..core._panel import Float, PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, EffectTable, Interval
from ..core.errors import ProdliftError, invalid_field

Index = NDArray[np.intp]
F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class _View:
    outcome: str
    data_arrays: PanelArrays

    def arrays(self) -> PanelArrays:
        return self.data_arrays


def _view(a: PanelArrays, outcome: str, rows: Index, targets: Index) -> _View:
    # Copy the entire exposure schedule, including excluded launch cells.
    d = np.zeros_like(a.D[rows])
    launch = np.zeros_like(a.launch[rows])
    d[: len(targets)] = a.D[targets]
    launch[: len(targets)] = a.launch[targets]
    return _View(
        outcome,
        replace(
            a,
            Y=a.Y[rows],
            weights=a.weights[rows],
            D=d,
            launch=launch,
            units=a.units[rows],
            clusters=a.clusters[rows],
            covariates=a.covariates[rows],
            cohort=None,
        ),
    )


def _assignments(arrays: list[PanelArrays], targets: Index, seed: int) -> Iterable[Index]:
    a = arrays[0]
    donors = np.flatnonzero(~np.nan_to_num(a.D).any(1))
    complete = np.asarray(
        np.stack([np.isfinite(b.Y).all(1) for b in arrays]).all(0), dtype=np.bool_
    )
    eligible = donors[complete[donors]]
    k = len(targets)
    if len(eligible) <= k:
        return
    # Draw each group independently. Shifts of a single order share almost all
    # members, so the ranks would rest on a few distinct groups and reject too often.
    # Incomplete controls remain available to the low-rank fit but cannot be
    # pseudo-targets.
    rng = np.random.default_rng(seed)
    for j in range(len(eligible)):
        chosen = eligible[j : j + 1] if k == 1 else rng.permutation(eligible)[:k]
        yield np.concatenate((chosen, donors[~np.isin(donors, chosen)]))


def _report(
    e: Effect, scores: Float, level: float, seed: int, reason: str, resolution: float
) -> Effect:
    base = replace(
        e, level=level, assumptions=(*e.assumptions, "refit_placebo"), meta={**e.meta, "seed": seed}
    )
    if reason:
        check = Check(reason, "fail", critical=True, params={"summary": True})
        return replace(base, checks=(check,))
    att = e.absolute.value
    n = len(scores) + 1
    # Compare in outcome units, including ties near zero where relative
    # error in the contrast alone cannot bound cancellation.
    p = (1 + int(np.count_nonzero(abs(att) - abs(scores) <= resolution))) / n
    # Invert p < alpha. A boundary tie is inside, including the minimum rank.
    index = int(level * n)
    radius = float(np.sort(abs(scores))[index]) if index < len(scores) else np.inf
    if 0 < abs(att) - radius <= resolution:
        radius = abs(att)
    interval = Interval(att, att - radius, att + radius)
    details = {"summary": True, "p": p, "level": level, "low": interval.low, "high": interval.high}
    checks: tuple[Check, ...] = (Check("refit.rank", "pass", statistic=1 / n, params=details),)
    if n <= 20:
        checks = (Check("sc.coarse", "warn", params={"summary": True}), *checks)
    if np.isinf(radius):
        checks = (
            Check("refit.coarse", "warn", params={"summary": True}),
            *checks,
        )
    return replace(
        base,
        absolute=interval,
        inference="refit_placebo",
        se=float(scores.std(ddof=1)),
        p_value=p,
        checks=checks,
        meta={**base.meta, "min_p_value": 1 / n},
        tables={**e.tables, "placebos": pd.DataFrame({"att": scores})},
    )


def refit(fn: F) -> F:
    """Rank ATT against fully retuned, never-treated placebo errors.

    Approximate marginal inference assumes exchangeable prediction errors
    despite removing targets from the donor pool. Each donor replaces a single
    treated unit once. Several treated units are replaced by as many random
    groups, drawn independently. The same assignment and joint fit serve every
    outcome.
    """

    @wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Effect | EffectTable:
        options = kwargs.copy()
        data = args[0] if args else options.pop("panel" if "panel" in options else "panels")
        level = options.get("level", 0.95)
        seed = options.get("seed", 0)
        if not 0 < level < 1:
            raise invalid_field("level")
        result = fn(data, **options)
        joint = isinstance(result, EffectTable)
        effects = list(result) if joint else [result]
        panels: Sequence[Panel] = data if joint else [data]
        arrays = [p.arrays() for p in panels]
        targets = np.flatnonzero(np.nan_to_num(arrays[0].D).any(1))
        rows = []
        reason = ""
        try:
            for order in _assignments(arrays, targets, seed):
                views = [
                    _view(a, p.outcome, order, targets) for a, p in zip(arrays, panels, strict=True)
                ]
                trial = fn(views if joint else views[0], **options)
                rows.append([r.absolute.value for r in (trial if joint else [trial])])
        except (ProdliftError, np.linalg.LinAlgError):
            # Never discard a failed assignment and rank only successful fits.
            reason = "refit.failed"
        if not reason and len(rows) < 2:
            reason = "refit.short"
        scores = np.asarray(rows, dtype=float).reshape(-1, len(effects))
        if not np.isfinite(scores).all():
            reason = "refit.failed"
        output = []
        for i, (e, a) in enumerate(zip(effects, arrays, strict=True)):
            resolution = np.finfo(float).eps * max(a.Y.shape) * np.nanmax(abs(a.Y[~a.launch]))
            output.append(_report(e, scores[:, i], level, seed, reason, resolution))
        return EffectTable(output) if joint else output[0]

    return cast(F, call)
