"""Interactive fixed effects with donor principal components."""

import numpy as np
from scipy.signal import lfilter

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ..stats._ar1 import persistence
from ._fit import Float
from ._low_rank import ASSUMPTIONS, COVERAGE, Sample, result, sample


def choose(s: Sample, x: Float, donors: Float, factors: int | str) -> int:
    cap = min(x.shape[1] - 1, int(np.min(s.train[s.targets].sum(1))) - 3)
    if cap < 0:
        raise NotIdentified(tr("sc.short"))
    if factors != "cv":
        if type(factors) is not int or not 0 <= factors <= cap:
            raise invalid_field("factors")
        return factors
    if len(donors) < 2:
        raise NotIdentified(tr("lr.design"))
    # Leave the whole validation unit out of PCA. Selecting on the treated
    # residuals would bias the subsequent variance estimate downwards.
    losses = np.zeros(min(cap, 8, len(donors) - 1) + 1)
    for i, y in enumerate(donors):
        train = np.delete(donors, i, axis=0)
        _, d, v = np.linalg.svd(train, full_matrices=False)
        residual = y.copy()
        leverage = np.full(len(y), 1 / len(y))
        for k in range(len(losses)):
            if k:
                if d[k - 1] <= d[0] * max(train.shape) * np.finfo(float).eps:
                    losses[k:] = np.inf
                    break
                residual -= v[k - 1] * (v[k - 1] @ residual)
                leverage += v[k - 1] ** 2
            # PRESS evaluates all held-out periods for this donor.
            if leverage.max() >= 1 - 1e-10:
                losses[k:] = np.inf
                break
            losses[k] += np.sum((residual / (1 - leverage)) ** 2)
    return int(np.argmin(losses))


def _follows(a: Float, inv: Float, history: Float, share: Float, common: Float) -> bool:
    """Decide whether targets move with the donor mean path beyond the chosen factors.

    A shock too weak to form a factor still moves every unit, and averaging
    many targets removes their own noise but not that shock. Drop the path only
    when donors live on another scale, so that it doubles the typical residual.
    """
    rest = history - history @ (a @ inv).T
    path = share @ (history - common)
    misfit = float(np.linalg.norm(path - a @ (inv @ path)))
    return misfit <= 2 * float(np.sqrt(share @ np.sum(rest**2, axis=1)))


def bootstrap(
    s: Sample, x: Float, seed: int, draws: int, common: Float
) -> tuple[Float, Float, float]:
    """Predict every target and draw errors of the average over each launch date.

    The last value is the share of treated cells predicted without donors.
    """
    rng = np.random.default_rng(seed)
    own = s.a.Y - s.a.Y[:, :1]
    pred = np.zeros_like(own)
    errors = np.zeros(draws)
    alone = 0.0
    weights = np.where(s.post, s.a.weights, 0.0)
    targets = np.flatnonzero(s.targets)
    masks = np.column_stack((s.train, s.post))[targets]
    for mask in np.unique(masks, axis=0):
        rows = targets[(masks == mask).all(axis=1)]
        pre, post = np.split(mask, 2)
        a = x[pre]
        if np.linalg.matrix_rank(a) < x.shape[1]:
            raise NotIdentified(tr("sc.short"))
        inv = np.linalg.pinv(a)
        history = own[rows][:, pre]
        share = weights[rows].sum(axis=1) / weights[rows].sum()
        follows = _follows(a, inv, history, share, common[pre])
        if x.shape[1] == 1 and not follows:
            alone += float(weights[rows].sum() / weights.sum())
        shared = common * follows
        pred[rows] = shared + (x @ (inv @ (history - shared[pre]).T)).T
        # Targets share donor noise and local shocks. Their average shows both,
        # separate residuals would treat them as independent. One short average
        # says little about persistence, so estimate that from every target.
        rest = history - pred[rows][:, pre]
        error = share @ rest
        rho, _ = persistence(a, rest.T)
        # Refit loadings on Gaussian histories, studentize by each fit's residual scale.
        noise = rng.normal(size=(len(x), draws))
        noise[1:] *= np.sqrt(1 - rho**2)
        noise = lfilter([1.0], [1.0, -rho], noise, axis=0)
        delta = inv @ noise[pre]
        scale = np.linalg.norm(noise[pre] - a @ delta, axis=0)
        future = weights[rows].sum(axis=0)[post] @ (noise[post] - x[post] @ delta)
        errors += np.linalg.norm(error) * future / scale
    return pred, errors / weights.sum(), alone


_ASSUMPTIONS = (*ASSUMPTIONS, "lr.gaussian")


@method(
    id="synth.factor",
    needs=Panel,
    inference="parametric_bootstrap",
    estimands=("ATT",),
    designs=("single_event", "staged"),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1017/pan.2016.2",),
    tier="validated",
    coverage=(*COVERAGE, "test_low_rank.py::test_many_factor_targets"),
)
def factor(
    panel: Panel, *, factors: int | str = "cv", draws: int = 999, level: float = 0.95, seed: int = 0
) -> Effect:
    """Regress targets on an intercept and donor factors (Xu, 2017).

    Select up to eight components by donor and period cross-validation.
    With only one donor, specify the number of factors explicitly. The donor
    mean path enters with loading one unless donors live on another scale, so
    a common shock too weak to form a factor is removed as well. A result that
    uses neither the path nor a factor is reported as an association.
    Studentized parametric bootstrap conditions on donor paths and selected
    rank. It assumes Gaussian errors with stable variance and draws them for the
    average target of each launch date, with the first-order autocorrelation
    estimated before launch.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(i=[1]*4+[2]*4,t=[1,2,3,4]*2,y=[1,2,0,3,1,1,1,1],g=[4]*4+[0]*4))
    >>> round(factor(Panel(df,"i","t","y",cohort="g"), factors=0).absolute.value,4)
    2.0
    """
    s = sample(panel, level)
    if type(draws) is not int or draws < 2:
        raise invalid_field("draws")
    y = s.a.Y[~s.targets]
    # Remove unit offsets before averaging so constant rows have exactly zero rank.
    y = y - y[:, :1]
    common = y[0] + (y - y[0]).mean(axis=0)
    y -= y.mean(1, keepdims=True)
    _, d, v = np.linalg.svd(y, full_matrices=False)
    rank = int((d > d[0] * max(y.shape) * np.finfo(float).eps).sum())
    x = np.column_stack([np.ones(y.shape[1]), v[:rank].T])
    k = choose(s, x, y, factors)
    pred, errors, alone = bootstrap(s, x[:, : k + 1], seed, draws, common)
    # Without donors this is a before-and-after comparison.
    bad = alone >= 0.5
    check = Check("lr.alone", "fail" if bad else "warn", bad, alone, 0.5, {"summary": True})
    return result(
        "synth.factor",
        s,
        pred,
        level,
        {"factors": k, "outcome": panel.outcome},
        errors,
        _ASSUMPTIONS,
        offsets=s.a.Y[:, 0],
        notes=(check,) if alone else (),
    )
