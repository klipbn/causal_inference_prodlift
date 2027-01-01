"""Persistent holdout experiments."""

from collections.abc import Hashable
from dataclasses import replace

from ..core.contracts import Trial
from ..core.effect import Effect, Interval
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import ASSUMPTIONS
from .basic import mean


@method(
    id="experiment.holdout",
    needs=Trial,
    designs=("random",),
    estimands=("ATE",),
    assumptions=(*ASSUMPTIONS, "holdout.clean"),
    references=("doi:10.1093/biomet/34.1-2.28",),
    tier="validated",
    coverage=("test_budget.py::test_budget_inference",),
    inference="welch",
)
def holdout(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Compare cumulative unit outcomes against a persistent clean holdout.

    Trial sums additive events by unit across the supplied window. Include
    inactive users with zeros. Multiply the Welch contrast by treated count
    for the cumulative contribution of all launches to exposed traffic.

    Examples
    --------
    >>> import pandas as pd
    >>> from prodlift import Mean
    >>> t=Trial(pd.DataFrame(dict(d=[0,0,1,1],y=[1,2,3,4])),"d",0,(Mean("m","y"),))
    >>> holdout(t,metric="m").total.value
    4.0
    """
    if trial.cluster:
        raise DataProblem(tr("study.cluster_assignment"))
    e = mean(trial, metric=metric, variant=variant, level=level, seed=seed)
    n = e.n["treated"]
    return replace(
        e,
        method="experiment.holdout",
        assumptions=(*e.assumptions, "holdout.clean"),
        total=Interval(e.absolute.value * n, e.absolute.low * n, e.absolute.high * n),
    )
