"""Triple differences with common target standardization."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._cells import pair
from .two_by_two import _groups, _result

_ASSUMPTIONS = ("did.parallel_gap", "no_anticipation", "overlap")


@method(
    id="did.triple",
    needs=Panel,
    tier="validated",
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:2505.09942",),
    coverage=(
        "test_did.py::test_did",
        "test_did_simple_coverage.py::test_pair_coverage",
        "test_did_simple_coverage.py::test_weighted_triple",
    ),
)
def triple(panel: Panel, *, eligible: str, level: float = 0.95, seed: int = 0) -> Effect:
    """Estimate the ATT for eligible units in the adopting group.

    Panel exposure marks group adoption even for ineligible units.
    eligible names a time-invariant binary column. With no anticipation,
    overlap and equal conditional untreated trend gaps across eligibility
    strata, use DR(11,10) + DR(11,01) - DR(11,00) (arXiv:2505.09942).
    Each comparison uses baseline covariates of the same target population.
    For independent observations without covariates, correct every cell for
    the leverage of its units (HC2) when each cell has replication. Equal
    weights give the four sample variances.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame(dict(i=np.arange(8).repeat(2), t=[1,2]*8,
    ...     g=[2]*8+[0]*8, a=[1]*4+[0]*4+[1]*4+[0]*4, y=[0,2]*2+[0]*12))
    >>> triple(Panel(d,"i","t","y",cohort="g"),eligible="a").absolute.value
    2.0
    """
    a = panel.arrays()
    g = _groups(a, level)
    d = panel.data
    if not isinstance(eligible, str) or eligible not in d or not d[eligible].isin([0, 1]).all():
        raise DataProblem(tr("did.eligible"))
    flags = d.groupby(panel.unit, observed=True)[eligible]
    if (flags.nunique() != 1).any():
        raise DataProblem(tr("did.eligible"))
    ok = flags.first().reindex(a.units).to_numpy(dtype=bool)
    target = g & ok
    value = 0.0
    f = np.zeros(len(g))
    groups = (g & ~ok, ~g & ok, ~g & ~ok)
    for control, sign in zip(groups, (1, 1, -1), strict=True):
        if not target.any() or not control.any():
            raise NotIdentified(tr("did.support"))
        use = target | control
        att, part = pair(a, 1, 0, use, target, "dr")
        value += sign * att
        f[use] += sign * part
    return _result(
        panel, a, target, value, f, level, "did.triple", _ASSUMPTIONS, *groups, leverage=True
    )
