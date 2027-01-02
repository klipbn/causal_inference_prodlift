"""Instrumental variable estimate for randomized exposure."""

from collections.abc import Hashable
from dataclasses import replace

import numpy as np

from ..core.checks import Check
from ..core.contracts import Trial
from ..core.effect import Effect
from ..core.errors import NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._common import ASSUMPTIONS, skew_check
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
    With first-stage F below 10 the interval can miss the effect too often, so
    the claim drops to association. See itt, first_stage and first_stage_f in meta.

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
    spread = float(sum(d[i].var(ddof=1) / i.sum() for i in (a, ~a)))
    f = first**2 / spread if spread else np.inf
    weak = (Check("experiment.weak", "fail", True, f, 10, {"summary": True}),) if f < 10 else ()
    itt = float(y[a].mean() - y[~a].mean())
    value = itt / first
    u = y - value * d
    se = float(np.sqrt(sum(u[i].var(ddof=1) / i.sum() for i in (a, ~a))) / first)
    checks = (*weak, *skew_check([(1.0, u[a]), (-1.0, u[~a])]))
    e = result(trial, "cace", metric, level, len(y), value, se, np.inf, checks)
    return replace(e, meta={**e.meta, "itt": itt, "first_stage": first, "first_stage_f": f})
