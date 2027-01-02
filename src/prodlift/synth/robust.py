"""Hard singular-value thresholding for incomplete donor panels."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ._low_rank import ASSUMPTIONS, COVERAGE, result, sample
from ._refit import refit

_ASSUMPTIONS = (*ASSUMPTIONS, "lr.missing")


@method(
    id="synth.robust",
    needs=Panel,
    inference="refit_placebo",
    estimands=("ATT",),
    designs=("single_event", "staged"),
    assumptions=(*_ASSUMPTIONS, "refit_placebo"),
    references=("arXiv:1711.06940", "doi:10.1109/TIT.2014.2323359", "arXiv:1812.09970"),
    tier="validated",
    coverage=(
        *COVERAGE,
        "test_synth.py::test_refits",
        "test_synth.py::test_many_refitted_targets",
    ),
)
@refit
def robust(panel: Panel, *, rank: int | str = "auto", level: float = 0.95, seed: int = 0) -> Effect:
    """Truncate the donor SVD and regress targets on retained time components.

    Zero-fill missing-at-random donor cells. The inverse observation rate
    cancels in least squares. Auto uses the Gavish-Donoho median threshold
    with at least one component. Target loadings must be stable.

    Rank ATT against retuned donor placebos assuming exchangeable errors.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1,1,2,2],t=[1,2]*2,y=[1,3,1,1],g=[2,2,0,0]))
    >>> round(robust(Panel(df,"i","t","y",cohort="g")).absolute.value,4)
    2.0
    """
    s = sample(panel, level, True)
    donors = s.a.Y[~s.targets]
    _, d, v = np.linalg.svd(np.nan_to_num(donors), full_matrices=False)
    if rank == "auto":
        b = min(donors.shape) / max(donors.shape)
        cutoff = (0.56 * b**3 - 0.95 * b**2 + 1.82 * b + 1.43) * np.median(d)
        # An exact low-rank panel can have a median below SVD roundoff.
        resolution = np.finfo(d.dtype).eps * max(donors.shape) * d[0]
        rank = max(1, int((d > max(cutoff, resolution)).sum()))
    if type(rank) is not int or not 1 <= rank <= len(d):
        raise invalid_field("rank")
    x = v[:rank].T
    pred = np.zeros_like(s.a.Y)
    for i in np.flatnonzero(s.targets):
        pre = s.train[i]
        if not d[rank - 1] or np.linalg.matrix_rank(x[pre]) < rank:
            raise NotIdentified(tr("lr.design"))
        history = s.a.Y[i, pre]
        if rank == 1 and np.all(donors == donors[:, :1]):
            # The time component is constant. Solve its projection exactly
            # without introducing SVD noise into a degenerate placebo rank.
            pred[i] = history[0] + (history - history[0]).mean()
        else:
            pred[i] = x @ np.linalg.lstsq(x[pre], history, rcond=None)[0]
    return result("synth.robust", s, pred, level, {"rank": rank, "outcome": panel.outcome})
