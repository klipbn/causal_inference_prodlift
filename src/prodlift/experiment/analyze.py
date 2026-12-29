"""Metric families for a randomized experiment."""

from collections.abc import Iterable

from ..core.contracts import Mean, Quantile, Ratio, Trial
from ..core.effect import Effect, EffectTable
from ..core.errors import DataProblem
from ..core.i18n import tr
from .basic import mean, quantile, ratio
from .cluster import cluster
from .sequential import sequential as monitor
from .variance import cuped, stratified


def _estimate(trial: Trial, m: Mean | Quantile | Ratio) -> Effect:
    name = m.name
    if trial.cluster and isinstance(m, (Mean, Ratio)):
        return cluster(trial, metric=name)
    if isinstance(m, Quantile):
        return quantile(trial, metric=name)
    if trial.strata:
        return stratified(trial, metric=name)
    if m.covariates:
        return cuped(trial, metric=name)
    return (mean if isinstance(m, Mean) else ratio)(trial, metric=name)


def analyze(
    trial: Trial, adjust: str = "holm", sequential: bool = False, *, primary: Iterable[str] = ()
) -> EffectTable:
    """Estimate metrics in declaration order and adjust each family separately.

    List prespecified primary names in primary. By default all outcomes
    form one family. Holm controls family-wise error under dependence.
    Sequential monitoring has no fixed-look p-values and instead uses
    Bonferroni confidence sequences within each family.

    Examples
    --------
    >>> import pandas as pd
    >>> t = Trial(pd.DataFrame(dict(v=[0,0,1,1],y=[1,2,2,3])), "v", 0, (Mean("m","y"),))
    >>> analyze(t)[0].absolute.value
    1.0
    """
    main = {primary} if isinstance(primary, str) else set(primary)
    names = [m.name for m in trial.metrics]
    if not main.issubset(names):
        raise DataProblem(tr("experiment.primary"))
    if sequential and (trial.cluster or trial.strata or adjust != "holm"):
        raise DataProblem(tr("experiment.monitor_family"))
    results: dict[str, Effect] = {}
    for group in (main, set(names) - main):
        if not group:
            continue
        metrics = [m for m in trial.metrics if m.name in group]
        if sequential:
            table = EffectTable(
                monitor(trial, metric=m.name, level=1 - 0.05 / len(group)) for m in metrics
            )
        else:
            table = EffectTable(_estimate(trial, m) for m in metrics).adjust(adjust)
        results.update((m.name, e) for m, e in zip(metrics, table, strict=True))
    return EffectTable(results[name] for name in names)
