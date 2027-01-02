"""Dose-specific changes relative to zero exposure."""

import numpy as np
import pandas as pd

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._few import few_groups
from .aggregate import Part
from .switchers import _contrast, _result

_ASSUMPTIONS = ("parallel_trends", "no_anticipation", "overlap")


@method(
    id="did.continuous",
    needs=Panel,
    tier="experimental",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:2107.02637",),
    coverage=(
        "test_did.py::test_did",
        "test_did_switchers.py::test_switchers_and_dose",
    ),
)
def continuous(panel: Panel, *, dose: str, level: float = 0.95, seed: int = 0) -> Effect:
    """Estimate ATT at positive doses relative to zero (arXiv:2107.02637).

    Use the last pre and first full post periods at a common launch. A partial
    launch period appears only in tables["launch"]. The dose column records
    assigned intensity at launch. Under parallel untreated trends and no
    anticipation, subtract zero-dose mean change from each exposed mean change.
    The headline pools exposed units. With more than ten levels, report groups
    by empirical decile, labeled by mean dose. Comparing doses causally requires
    stronger parallel trends.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2], t=[1,2]*2, y=[0,3,0,1],
    ...                        d=[0,1,0,0], x=[0,4,0,0]))
    >>> continuous(Panel(df,"i","t","y",treated="d"),dose="x").absolute.value
    2.0
    """
    if not 0 < level < 1:
        raise DataProblem(tr("did.level"))
    a = panel.arrays()
    if np.isnan(a.D).any():
        raise DataProblem(tr("did.complete"))
    starts = np.flatnonzero(a.D.any(axis=0))
    if not starts.size or not starts[0]:
        raise NotIdentified(tr("did.support"))
    t = int(starts[0])
    if not np.all(a.D[:, t:] == a.D[:, [t]]):
        raise DataProblem(tr("did.common"))
    if not isinstance(dose, str) or dose not in panel.data:
        raise DataProblem(tr("did.dose"))
    raw = pd.to_numeric(panel.data[dose], errors="coerce").to_numpy(dtype=float)
    x = raw.reshape(a.D.shape)[:, t]
    active = x > 0
    if not np.isfinite(x).all() or (x < 0).any() or not np.array_equal(active, a.D[:, t]):
        raise DataProblem(tr("did.dose"))
    if active.all():
        raise NotIdentified(tr("did.support"))
    full = t + int(panel.cohort_meaning == "includes_launch")
    if full == len(a.periods):
        raise NotIdentified(tr("did.support"))
    overall = _contrast(a, active, ~active, t - 1, full)
    groups = x
    if len(np.unique(x[active])) > 10:
        groups = np.searchsorted(np.quantile(x[active], np.arange(1, 10) / 10), x)
    parts: dict[int | float, Part] = {}
    for group in np.unique(groups[active]):
        use = active & (groups == group)
        label = float(np.average(x[use], weights=a.weights[use, full]))
        parts[label] = _contrast(a, use, ~active, t - 1, full)
    return _result(
        panel,
        a,
        "did.continuous",
        _ASSUMPTIONS,
        "dose",
        parts,
        overall,
        [Check("did.strong", "warn", params={"summary": True}), *few_groups(a, active, ~active)],
        level,
        _contrast(a, active, ~active, t - 1, t) if full > t else None,
    )
