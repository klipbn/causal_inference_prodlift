"""Instrumental variable estimate for randomized exposure."""

from collections.abc import Hashable
from dataclasses import replace

import numpy as np

from ..core.contracts import Trial
from ..core.effect import Effect
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._common import ASSUMPTIONS
from ._randomized import binary, result, units


@method(
    id="experiment.cace",
    needs=Trial,
    designs=("random",),
    estimands=("CACE",),
    assumptions=(*ASSUMPTIONS, "exclusion", "monotonicity", "relevance"),
    references=("doi:10.2307/2951620", "doi:10.1509/jmr.15.0297"),
    tier="certified",
    golden=("experiments.mean.effect_size",),
    coverage=("test_factorial.py::test_randomized",),
    inference="wald",
)
def cace(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Divide ITT by the change in exposure probability (Imbens and Angrist).

    Requires independent randomization, exclusion, monotonicity and a strong
    first stage. Estimate delta variance from Y - CACE * exposure in each arm.
    Both itt and first_stage are available in meta.

    Examples
    --------
    >>> import pandas as pd
    >>> from prodlift import Mean
    >>> t=Trial(pd.DataFrame(dict(z=[0,0,1,1],y=[0,2,2,4],d=[0,0,0,1])), "z",0,(Mean("m","y"),),exposed="d")
    >>> cace(t,metric="m").absolute.value
    4.0
    """
    rows, z, y = units(trial, metric, variant, level)
    d = binary(rows, trial.exposed)
    a = z == 1
    first = float(d[a].mean() - d[~a].mean())
    if first <= 0:
        raise NotIdentified(tr("experiment.first_stage"))
    itt = float(y[a].mean() - y[~a].mean())
    value = itt / first
    u = y - value * d
    se = float(np.sqrt(sum(u[i].var(ddof=1) / i.sum() for i in (a, ~a))) / first)
    e = result(trial, "cace", metric, level, len(y), value, se, np.inf)
    return replace(e, meta={**e.meta, "itt": itt, "first_stage": first})
