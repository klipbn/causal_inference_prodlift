"""Historical surrogate regression and sensitivity to failures of surrogacy."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from ..core.checks import Check
from ..core.contracts import Trial
from ..core.effect import Effect
from ..core.registry import method
from .ppi import Array, _require, _result, _sample, _values


def _sensitivity(x: Array, a: NDArray[np.bool_], residual: Array, value: float) -> pd.DataFrame:
    """Allocate lower or upper conditional outcome tails to treated units.

    Use equal-covariance Gaussian discriminant scores for P(A=1|S).
    Integrate the empirical residual quantile function exactly, including
    fractional mass at the cutoff. Mixtures interpolate with independence.
    """
    p = a.mean()
    c, t = x[~a].mean(0), x[a].mean(0)
    centered = x - np.where(a[:, None], t, c)
    direction = np.linalg.pinv(centered.T @ centered / len(x)) @ (t - c)
    prob = expit((x - (c + t) / 2) @ direction + np.log(p / (1 - p)))
    r = np.sort(residual - residual.mean())
    grid = np.linspace(0, 1, len(r) + 1)
    integral = np.r_[0, np.cumsum(r, dtype=float)] / len(r)
    lo = np.interp(prob, grid, integral).mean() / (p * (1 - p))
    hi = -np.interp(1 - prob, grid, integral).mean() / (p * (1 - p))
    mix = np.linspace(-1, 1, 5)
    return pd.DataFrame({"mixture": mix, "ate": value + np.where(mix < 0, -mix * lo, mix * hi)})


@method(
    id="longterm.surrogate_index",
    needs=Trial,
    estimands=("ATE",),
    designs=("random",),
    assumptions=("longterm.surrogacy",),
    references=("arXiv:1603.09326", "arXiv:2603.00580"),
    coverage=("test_longterm.py::test_longterm",),
)
def surrogate_index(
    trial: Trial,
    *,
    history: pd.DataFrame,
    surrogates: Sequence[str],
    outcome: str,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Contrast historical linear predictions across randomized arms.

    Assume independent history with the same conditional outcome mean and
    no treatment path outside the surrogates (arXiv:1603.09326). A direct
    effect is invisible to this index. PPI can recover it from representative
    mature outcomes through the arm-specific residual correction.

    The sensitivity table (arXiv:2603.00580) relaxes independence using
    lower-tail (-1) and upper-tail (+1) couplings. These scenarios assume
    additive exchangeable residuals and Gaussian discriminant scores.
    They are neither confidence limits nor distribution-free bounds.

    Examples
    --------
    >>> from prodlift import Mean, Trial
    >>> df = pd.DataFrame(dict(a=[0,0,1,1],s=[0,1,1,2]))
    >>> t = Trial(df,"a",0,(Mean("s","s"),))
    >>> r = surrogate_index(t,history=df.assign(y=2*df.s),surrogates=["s"],outcome="y")
    >>> round(float(r.absolute.value), 5)
    2.0
    """
    x, a, names = _sample(trial, surrogates, level)
    y, inv, beta, residual = _historical_fit(history, names, outcome)
    arms = (~a, a)
    means = np.array([[1.0, *x[arm].mean(0)] for arm in arms])
    predictions = means @ beta
    scores = (means @ inv) * residual
    cov = scores @ scores.T * len(y) / (len(y) - len(beta))
    cov += np.diag([(x[arm] @ beta[1:]).var(ddof=1) / arm.sum() for arm in arms])
    table = _sensitivity(x, a, residual, predictions[1] - predictions[0])
    checks = [
        Check(
            "longterm.sensitivity", "warn", params={"low": table.ate.min(), "high": table.ate.max()}
        )
    ]
    if np.isin(y, [0, 1]).all() and min(predictions * np.array([arm.sum() for arm in arms])) < 100:
        checks.append(Check("longterm.rare", "warn"))
    return _result(
        "longterm.surrogate_index",
        outcome,
        predictions,
        cov,
        level,
        {"units": len(a), "treated": int(a.sum()), "history": len(y)},
        checks,
        {"sensitivity": table},
        "longterm.surrogacy",
    )


def _historical_fit(
    history: pd.DataFrame, names: Sequence[str], outcome: str
) -> tuple[Array, Array, Array, Array]:
    _require(isinstance(history, pd.DataFrame) and outcome not in names)
    h = _values(history, names)
    y = _values(history, [outcome])[:, 0]
    design = np.column_stack((np.ones(len(h)), h))
    _require(len(h) > design.shape[1] and np.linalg.matrix_rank(design) == design.shape[1])
    inv = np.asarray(np.linalg.pinv(design), dtype=float)
    beta = inv @ y
    residual = y - design @ beta
    return y, inv, beta, residual
