"""Independent-arm randomized experiments."""

import math
from collections.abc import Hashable

import numpy as np

from ..core.aggregates import Aggregates
from ..core.contracts import Mean, Quantile, Ratio, Trial
from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats.delta import ratio as delta_ratio
from ._common import (
    ASSUMPTIONS,
    Arm,
    arm_cells,
    check_size,
    contrast,
    metric_for,
    skew_check,
    treatment,
)
from .cluster import cluster

_COVERAGE = ("test_experiment.py::test_unit_inference",)


def moment_arm(data: Aggregates, label: Hashable, m: Mean | Ratio) -> Arm:
    group = data.by_variant(label)
    check_size(group.n)
    means = group.means
    cov = group.cov / (group.n - 1)
    if isinstance(m, Mean):
        i = data.columns.index(m.column)
        return Arm(float(means[i]), float(cov[i, i]), group.n)
    i, j = data.columns.index(m.numerator), data.columns.index(m.denominator)
    value, se = delta_ratio(means[i], means[j], cov[np.ix_([i, j], [i, j])])
    return Arm(value, se**2, group.n)


@method(
    id="experiment.mean",
    delegates=("experiment.cluster",),
    needs=Trial,
    designs=("random",),
    estimands=("ATE",),
    assumptions=ASSUMPTIONS,
    references=("doi:10.1093/biomet/34.1-2.28", "doi:10.1111/j.2517-6161.1954.tb00159.x"),
    tier="certified",
    golden=("experiments.mean", "experiments.mean_rel_fieller_welch"),
    coverage=(*_COVERAGE, "test_stress.py::test_stress"),
    inference="welch",
)
def mean(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Compare independent randomized unit means with Welch's t and Fieller's interval.

    Cluster assignments delegate to cluster. Specify variant when more than one arm differs from trial.control.

    Examples
    --------
    >>> import pandas as pd
    >>> t = Trial(pd.DataFrame(dict(v=[0,0,1,1],y=[4,5,7,8])), "v", 0, (Mean("m","y"),))
    >>> mean(t, metric="m").absolute.value
    3.0
    """
    m = metric_for(trial, metric, Mean)
    if trial.cluster:
        return cluster(trial, metric=metric, variant=variant, level=level, seed=seed)
    arm = treatment(trial, variant, level)
    data = trial.aggregates()
    return contrast(
        trial,
        "experiment.mean",
        metric,
        arm,
        moment_arm(data, arm, m),
        moment_arm(data, trial.control, m),
        level,
        checks=skew_check(arm_cells(trial, m, arm)),
    )


@method(
    id="experiment.ratio",
    delegates=("experiment.cluster",),
    needs=Trial,
    designs=("random",),
    estimands=("ratio_difference",),
    assumptions=(*ASSUMPTIONS, "positive_denominator"),
    references=("arXiv:1803.06336",),
    tier="certified",
    golden=("experiments.ratio",),
    coverage=_COVERAGE,
    inference="delta_welch",
)
def ratio(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Compare ratios of sums by the delta method (Deng et al., 2018).

    Assume independent randomized units and denominators bounded away from zero.
    Cluster assignments delegate to cluster. Specify variant in multi-arm trials.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame(dict(v=[0,0,1,1],y=[4,5,7,8],n=2))
    >>> ratio(Trial(d,"v",0,(Ratio("r","y","n"),)),metric="r").absolute.value
    1.5
    """
    m = metric_for(trial, metric, Ratio)
    if trial.cluster:
        return cluster(trial, metric=metric, variant=variant, level=level, seed=seed)
    arm = treatment(trial, variant, level)
    data = trial.aggregates()
    return contrast(
        trial,
        "experiment.ratio",
        metric,
        arm,
        moment_arm(data, arm, m),
        moment_arm(data, trial.control, m),
        level,
        checks=skew_check(arm_cells(trial, m, arm)),
    )


@method(
    id="experiment.quantile",
    needs=Trial,
    designs=("random",),
    estimands=("QTE",),
    assumptions=(*ASSUMPTIONS, "positive_density"),
    references=("doi:10.1214/aos/1176344552",),
    tier="validated",
    coverage=_COVERAGE,
    inference="bootstrap_wald",
)
def quantile(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
    draws: int = 999,
) -> Effect:
    """Compare quantiles with a unit bootstrap SE and a Wald interval.

    Assume independent randomized units and positive continuous density at q.
    Specify variant in multi-arm trials.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame(dict(v=[0,0,1,1],y=[4,5,7,8]))
    >>> quantile(Trial(d,"v",0,(Quantile("p","y",.5),)),metric="p").absolute.value
    3.0
    """
    m = metric_for(trial, metric, Quantile)
    rows = trial.rows("experiment.quantile")
    arm = treatment(trial, variant, level)
    if not isinstance(draws, int) or draws < 2:
        raise DataProblem(tr("experiment.draws"))
    rng = np.random.default_rng(seed)

    def estimate(label: Hashable) -> Arm:
        y = rows.loc[rows[trial.variant].isin([label]), m.column].to_numpy(dtype=float)
        check_size(len(y))
        # Bound peak allocation independently of the number of replicates.
        batch = max(1, 1_000_000 // len(y))
        samples = np.empty(draws)
        for start in range(0, draws, batch):
            chunk = samples[start : start + batch]
            chunk[:] = np.quantile(
                rng.choice(y, (len(chunk), len(y))), m.q, axis=1, overwrite_input=True
            )
        return Arm(float(np.quantile(y, m.q)), float(samples.var(ddof=1)), len(y))

    return contrast(
        trial,
        "experiment.quantile",
        metric,
        arm,
        estimate(arm),
        estimate(trial.control),
        level,
        df=math.inf,
    )
