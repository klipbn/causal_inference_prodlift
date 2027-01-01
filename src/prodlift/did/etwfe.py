"""Extended two-way fixed effects."""

import numpy as np
from scipy.special import expit

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ._cells import Float
from ._regression import cells, result, sample, separate
from .att_gt import _ASSUMPTIONS


@method(
    id="did.etwfe",
    tier="certified",
    needs=Panel,
    estimands=("ATT",),
    designs=("staged",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1007/s00181-025-02807-z",),
    golden=("did_mpdta.etwfe_wooldridge",),
    coverage=(
        "test_did.py::test_did",
        "test_regression_coverage.py::test_regression_coverage",
    ),
)
def etwfe(panel: Panel, *, family: str = "gaussian", level: float = 0.95, seed: int = 0) -> Effect:
    """Average post-cell contrasts assuming additive untreated trends on the link scale and no anticipation.

    See 10.1007/s00181-025-02807-z. A partial launch period appears only in
    tables["launch"].

    Examples
    --------
    >>> from prodlift.sim import panel
    >>> etwfe(panel(n=100, periods=10, start=4, seed=17).data).estimand
    'ATT'
    """
    if family == "gaussian":
        return separate(panel, lambda partial: cells(panel, level, False, partial))
    if family not in ("poisson", "logit"):
        raise DataProblem(tr("did.options"))
    return separate(panel, lambda partial: _nonlinear(panel, level, family, partial))


def _mean(eta: Float, family: str) -> tuple[Float, Float]:
    if family == "logit":
        mu = expit(eta)
        return mu, mu * (1 - mu)
    mu = np.exp(np.minimum(eta, 700))
    return mu, mu


def _fit(x: Float, y: Float, w: Float, family: str) -> tuple[Float, Float]:
    """Newton scoring of untreated cohort and time effects on cell means."""
    beta = np.zeros(x.shape[1])
    if family == "poisson":
        beta[0] = np.log(max(np.average(y, weights=w), 1e-10))
    for _ in range(100):
        mu, v = _mean(x @ beta, family)
        info = x.T @ ((w * v)[:, None] * x)
        if np.linalg.matrix_rank(info) < len(beta):
            break
        step = np.linalg.solve(info, x.T @ (w * (y - mu)))
        change = np.max(np.abs(x @ step))
        if change < 1e-11:
            return beta, np.asarray(np.linalg.inv(info), dtype=np.float64)
        beta += step / max(1, change / 2)
    raise NotIdentified(tr("did.support"))


def _nonlinear(panel: Panel, level: float, family: str, partial: bool) -> Effect:
    """Saturate exposed cells and differentiate their untreated predictions."""
    i, t, g, y, w = sample(panel, level, partial=partial)
    if np.any(y < 0) or (family == "logit" and np.any(y > 1)):
        raise DataProblem(tr("did.options"))
    pairs, index = np.unique(np.column_stack((g, t)), axis=0, return_inverse=True)
    # NumPy 2.0.0 preserves a singleton axis in the inverse indices.
    index = index.reshape(-1)
    starts, dates = pairs.T
    mass = np.bincount(index, w)
    means = np.bincount(index, w * y) / mass
    x = np.column_stack(
        (
            np.ones(len(mass)),
            starts[:, None] == np.unique(starts)[1:],
            dates[:, None] == np.unique(dates)[1:],
        )
    )
    pre = dates < starts
    beta, bread = _fit(x[pre], means[pre], mass[pre], family)
    mu, v = _mean(x @ beta, family)
    n = len(panel.arrays().Y)
    scores = np.zeros((n, len(beta)))
    u = pre[index]
    np.add.at(scores, i[u], x[index[u]] * (w[u] * (y[u] - mu[index[u]]))[:, None])
    scores = scores @ bread
    events = np.unique((dates - starts)[~pre])
    shares = (dates - starts)[:, None] == events
    totals = mass @ shares
    c = mass[:, None] * shares / totals
    base = mu @ c
    att = means @ c - base
    prediction = scores @ (x.T @ (v[:, None] * c))
    observed = np.zeros_like(prediction)
    np.add.at(
        observed, i[~u], shares[index[~u]] * (w[~u] * (y[~u] - means[index[~u]]))[:, None] / totals
    )
    count = len(np.unique(panel.arrays().clusters[i]))
    k = len(beta) + int((~pre).sum())
    if count < 2 or len(i) <= k:
        raise NotIdentified(tr("did.support"))
    scale = n * np.sqrt(count / (count - 1) * (len(i) - 1) / (len(i) - k))
    weights = totals / totals.sum()
    return result(
        panel,
        "etwfe",
        level,
        events,
        att,
        scale * (observed - prediction),
        totals,
        (float(base @ weights), scale * prediction @ weights),
    )
