"""Joint outcomes on common randomized units."""

from collections.abc import Hashable, Sequence
from dataclasses import replace

from ..core.contracts import Mean, Trial
from ..core.effect import EffectTable
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import ASSUMPTIONS, Arm, check_size, contrast, metric_for, treatment


@method(
    id="experiment.cannibalization",
    needs=Trial,
    designs=("random",),
    estimands=("ATE",),
    assumptions=(*ASSUMPTIONS, "budget.additive"),
    references=("doi:10.1093/biomet/34.1-2.28",),
    tier="validated",
    coverage=("test_budget.py::test_budget_inference",),
    inference="welch",
)
def cannibalization(
    trial: Trial,
    *,
    own: str,
    siblings: Sequence[str],
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> EffectTable:
    """Compare product, siblings and their net change on common units.

    Apply Welch to each component and the unit sum. Its variance includes
    twice every pairwise covariance. Outcomes must have the same scale.

    Examples
    --------
    >>> import pandas as pd
    >>> t=Trial(pd.DataFrame(dict(d=[0,0,1,1],a=[1,2,3,4],b=[2,3,1,2])),"d",0,(Mean("a","a"),Mean("b","b")))
    >>> cannibalization(t,own="a",siblings=["b"])[-1].absolute.value
    1.0
    """
    names = [own, *siblings]
    cols = [metric_for(trial, m, Mean).column for m in names]
    if isinstance(siblings, str) or not siblings or len(set(cols)) != len(cols) or trial.cluster:
        raise DataProblem(tr("budget.additive"))
    arm = treatment(trial, variant, level)
    f = trial.rows()

    def moments(label: Hashable) -> list[Arm]:
        x = f.loc[f[trial.variant] == label, cols].to_numpy(dtype=float)
        check_size(len(x))
        return [
            Arm(float(z.mean()), float(z.var(ddof=1) / len(z)), len(z))
            for z in [*x.T, x.sum(axis=1)]
        ]

    effects = []
    for i, (name, a, b) in enumerate(
        zip([*names, "total"], moments(arm), moments(trial.control), strict=True)
    ):
        e = contrast(trial, "experiment.cannibalization", name, arm, a, b, level)
        effects.append(replace(e, meta={**e.meta, "index": i}))
    return EffectTable(effects)
