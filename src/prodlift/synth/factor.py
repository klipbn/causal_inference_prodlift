"""Interactive fixed effects with donor principal components."""

import numpy as np

from ..core.contracts import Panel
from ..core.effect import Effect
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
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


def bootstrap(s: Sample, x: Float, seed: int, draws: int, reference: Float) -> tuple[Float, Float]:
    rng = np.random.default_rng(seed)
    pred = np.zeros_like(s.a.Y)
    errors = np.zeros(draws)
    for i in np.flatnonzero(s.targets):
        pre, post = s.train[i], s.post[i]
        a = x[pre]
        if np.linalg.matrix_rank(a) < x.shape[1]:
            raise NotIdentified(tr("sc.short"))
        inv = np.linalg.pinv(a)
        history = s.a.Y[i, pre] - s.a.Y[i, 0]
        residual = history - reference[pre]
        if np.linalg.norm(residual) < np.linalg.norm(history):
            pred[i] = reference + x @ (inv @ residual)
        else:
            pred[i] = x @ (inv @ history)
        df = len(a) - x.shape[1]
        sigma = np.linalg.norm(history - pred[i, pre]) / np.sqrt(df)
        # Refit loadings on Gaussian histories, studentize by each fit's residual scale.
        noise = rng.normal(size=(len(a), draws))
        delta = inv @ noise
        scale = np.linalg.norm(noise - a @ delta, axis=0) / np.sqrt(df)
        future = rng.normal(size=(post.sum(), draws))
        errors += sigma * (s.a.weights[i, post] @ (future - x[post] @ delta)) / scale
    return pred, errors / s.a.weights[s.post].sum()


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
    coverage=COVERAGE,
)
def factor(
    panel: Panel, *, factors: int | str = "cv", draws: int = 999, level: float = 0.95, seed: int = 0
) -> Effect:
    """Regress targets on an intercept and donor factors (Xu, 2017).

    Select up to eight components by donor and period cross-validation.
    With only one donor, specify the number of factors explicitly.
    Studentized parametric bootstrap conditions on donor paths and selected
    rank and assumes independent Gaussian target errors with stable variance.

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
    reference = y[0].copy()
    y -= y.mean(1, keepdims=True)
    _, d, v = np.linalg.svd(y, full_matrices=False)
    rank = int((d > d[0] * max(y.shape) * np.finfo(float).eps).sum())
    x = np.column_stack([np.ones(y.shape[1]), v[:rank].T])
    k = choose(s, x, y, factors)
    # With the full donor span, subtracting a donor preserves the regression.
    if k != rank:
        reference.fill(0)
    pred, errors = bootstrap(s, x[:, : k + 1], seed, draws, reference)
    return result(
        "synth.factor",
        s,
        pred,
        level,
        {"factors": k, "outcome": panel.outcome},
        errors,
        _ASSUMPTIONS,
        offsets=s.a.Y[:, 0],
    )
