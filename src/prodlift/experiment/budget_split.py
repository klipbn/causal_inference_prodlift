"""Paired market experiments with separate advertiser caps."""

from collections.abc import Hashable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..core._split import market_rows
from ..core.checks import Check
from ..core.contracts import Mean, Trial
from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import Arm, check_size, contrast, metric_for, treatment


@method(
    id="experiment.budget_split",
    needs=Trial,
    designs=("random",),
    estimands=("ATE",),
    assumptions=("random_assignment", "budget.separate", "budget.pairs"),
    references=("arXiv:2012.08724", "arXiv:1605.09171", "arXiv:2402.07322"),
    tier="validated",
    coverage=("test_budget.py::test_budget_inference",),
    inference="paired_t",
)
def budget_split(
    trial: Trial, *, metric: str, spend: str | None = None, level: float = 0.95, seed: int = 0
) -> Effect:
    """Estimate half-market spend or value with a paired t contrast.

    Following arXiv:2012.08724 each independent advertiser has one row per
    randomized arm. Divide outcomes by twice the traffic share. Supply
    advertiser, budget (full cap), traffic and allocation on each row.
    The split column records isolated spend. For a value outcome explicitly
    identify its corresponding spend metric. Separate ledgers are required.

    Examples
    --------
    >>> from prodlift import sim
    >>> budget_split(sim.market().data,metric="split").relative.value > 0
    True
    """
    arm = treatment(trial, None, level)
    f = trial.rows()
    key = trial.variant
    col = metric_for(trial, metric, Mean).column
    cost = metric_for(trial, spend, Mean).column if spend else col
    if (
        trial.cluster
        or not market_rows(trial)
        or f.advertiser.isna().any()
        or f.duplicated(["advertiser", key]).any()
    ):
        raise DataProblem(tr("budget.rows"))
    a = f[f[key] == arm].set_index("advertiser")
    b = f[f[key] == trial.control].set_index("advertiser")
    if len(a) != len(b) or not a.index.isin(b.index).all():
        raise DataProblem(tr("budget.rows"))
    b = b.loc[a.index]
    check_size(len(a))
    u, v, checks = _normalize(a, b, cost, col, spend is not None, trial, arm)
    diff = u - v
    cov = np.cov(diff, v) / len(a)
    return contrast(
        trial,
        "experiment.budget_split",
        metric,
        arm,
        Arm(float(u.mean()), float(u.var(ddof=1) / len(a)), len(a)),
        Arm(float(v.mean()), cov[1, 1], len(a)),
        level,
        paired=(float(diff.mean()), cov[0, 0], cov[0, 1]),
        checks=tuple(checks),
    )


def _normalize(
    a: pd.DataFrame,
    b: pd.DataFrame,
    cost: str,
    col: str,
    explicit: bool,
    trial: Trial,
    arm: Hashable,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Check]]:
    try:
        x, y = [
            r[["traffic", "budget", "allocation", cost, col]].to_numpy(dtype=float).T
            for r in (a, b)
        ]
    except (ValueError, TypeError) as exc:
        raise DataProblem(tr("budget.rows")) from exc
    if not all(np.isfinite(r).all() and (r[0] > 0).all() and (r[0] < 1).all() for r in (x, y)):
        raise DataProblem(tr("budget.rows"))
    ok = (
        (cost == "split" or explicit)
        and np.allclose(x[0] + y[0], 1, rtol=1e-9, atol=0)
        and np.array_equal(x[1], y[1])
    )
    for traffic, cap, allocation, paid, _ in (x, y):
        ok = (
            ok
            and (cap > 0).all()
            and np.allclose(allocation, cap * traffic, rtol=1e-9, atol=0)
            and (paid >= 0).all()
            and (paid <= allocation).all()
        )
    if ok and trial.expected_split is not None:
        for label, traffic in ((arm, x[0]), (trial.control, y[0])):
            ok = ok and np.allclose(traffic, trial.expected_split.get(label, -1), rtol=1e-9, atol=0)
    checks = (
        [Check("budget.invalid", "fail", critical=True)]
        if not ok
        else [Check("budget.proportional", "pass", critical=True)]
    )
    share = float(min(x[0].min(), y[0].min()))
    if share < 0.1:
        checks.append(Check("budget.small", "warn", statistic=share, threshold=0.1))
    u, v = x[4] / (2 * x[0]), y[4] / (2 * y[0])
    return u, v, checks
