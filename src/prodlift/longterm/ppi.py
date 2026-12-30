"""Prediction-powered inference with representative labels."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from ..core.checks import Check
from ..core.contracts import Mean, Trial
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats.delta import relative

Array = NDArray[np.float64]


def _require(ok: object) -> None:
    if not ok:
        raise DataProblem(tr("longterm.input"))


def _values(df: pd.DataFrame, names: Sequence[str]) -> Array:
    _require(df.columns.is_unique and set(names) <= set(df.columns))
    try:
        x: Array = df[list(names)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataProblem(tr("longterm.input")) from exc
    _require(np.isfinite(x).all())
    return x


def _sample(
    trial: Trial, surrogates: Sequence[str], level: float
) -> tuple[Array, NDArray[np.bool_], list[str]]:
    df = trial.rows()
    names = [surrogates] if isinstance(surrogates, str) else list(surrogates)
    _require(0 < level < 1 and names and trial.variant not in names and trial.cluster is None)
    a = (df[trial.variant] != trial.control).to_numpy(dtype=bool)
    _require(df[trial.variant].nunique() == 2 and min(a.sum(), (~a).sum()) >= 2)
    return _values(df, names), a, names


def _result(
    name: str,
    outcome: str,
    means: Array,
    cov: Array,
    level: float,
    n: dict[str, int],
    checks: list[Check],
    tables: dict[str, pd.DataFrame],
    assumption: str,
) -> Effect:
    transform = np.array([[-1.0, 1.0], [1.0, 0.0]])
    joint = transform @ cov @ transform.T
    value, base = transform @ means
    se = float(np.sqrt(max(joint[0, 0], 0)))
    margin = -ndtri((1 - level) / 2) * se
    ratio = (
        relative(value, base, joint, level=level)
        if abs(base) > -ndtri((1 - level) / 2) * np.sqrt(joint[1, 1])
        else None
    )
    if ratio is None:
        checks.append(Check("stats.unbounded", "warn"))
    return Effect(
        name,
        outcome,
        "ATE",
        Interval(value, value - margin, value + margin),
        relative=Interval(*ratio) if ratio else None,
        observed=means[1],
        counterfactual=base,
        se=se,
        p_value=float(2 * ndtr(-abs(value) / se)) if se else None,
        level=level,
        inference="normal",
        n=n,
        claim=decide_claim(name, "conditional", checks),
        assumptions=(assumption,),
        checks=tuple(checks),
        tables=tables,
    )


def _arm(
    pred: Array, arm: NDArray[np.bool_], mask: NDArray[np.bool_], y: Array
) -> tuple[float, float, float]:
    f = pred[mask]
    variance = float(f.var(ddof=1))
    beta = float(np.cov(f, y)[0, 1]) / variance if variance else 0.0
    share = len(y) / int(arm.sum())
    estimate = y.mean() + beta * (pred[arm].mean() - f.mean())
    var = ((y - beta * f).var(ddof=1) + share * beta**2 * pred[arm].var(ddof=1)) / len(y)
    return estimate, var, (1 - share) * beta


@method(
    id="longterm.ppi",
    needs=Trial,
    tier="validated",
    estimands=("ATE",),
    designs=("random",),
    assumptions=("longterm.representative",),
    references=("arXiv:2311.01453", "arXiv:2609.30528"),
    coverage=("test_longterm.py::test_longterm",),
)
def ppi(
    trial: Trial,
    *,
    metric: str,
    surrogates: Sequence[str],
    labeled: str,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate a randomized contrast from representative labels in each arm.

    PPI++ (arXiv:2311.01453) uses mean(Y_L) + lambda*(mean(f_U)-mean(f_L)).
    A common low-dimensional linear predictor fits within-arm deviations.
    The optimal plug-in weight is the unlabeled fraction times cov(Y,f)/var(f).
    Keep unknown outcomes outside Trial.metrics and mark mature rows with
    a binary column. Use independent units and fixed-dimensional surrogates.

    Examples
    --------
    >>> from prodlift import Mean, Trial
    >>> df = pd.DataFrame(dict(a=[0]*5+[1]*5,s=list(range(5))*2,m=[1,1,1,1,0]*2))
    >>> t = Trial(df.assign(y=df.s+df.a), "a", 0, (Mean("s","s"),))
    >>> round(float(ppi(t,metric="y",surrogates=["s"],labeled="m").absolute.value), 5)
    1.0
    """
    x, a, names = _sample(trial, surrogates, level)
    col = next(
        (m.column for m in trial.metrics if isinstance(m, Mean) and m.name == metric), metric
    )
    _require(col not in names and labeled not in names and col != labeled)
    flags = _values(trial.rows(), [labeled])[:, 0]
    _require(np.isin(flags, [0, 1]).all())
    seen = flags.astype(bool)
    arms = (~a, a)
    labels = [arm & seen for arm in arms]
    _require(all(mask.sum() > len(names) + 1 for mask in labels))
    ys = [_values(trial.rows().loc[mask], [col])[:, 0] for mask in labels]
    design = np.vstack([x[mask] - x[mask].mean(0) for mask in labels])
    slope = np.linalg.lstsq(design, np.concatenate([y - y.mean() for y in ys]), rcond=None)[0]
    pred = x @ slope
    checks = []
    if np.isin(np.concatenate(ys), [0, 1]).all() and min(y.sum() for y in ys) < 100:
        checks.append(Check("longterm.rare", "warn"))
    rows = []
    for arm, mask, y in zip(arms, labels, ys, strict=True):
        rows.append(_arm(pred, arm, mask, y))
    weights = pd.DataFrame(
        rows, columns=["mean", "variance", "weight"], index=["control", "treated"]
    )
    return _result(
        "longterm.ppi",
        metric,
        weights["mean"].to_numpy(),
        np.diag(weights.variance),
        level,
        {"units": len(a), "treated": int(a.sum()), "labeled": int(seen.sum())},
        checks,
        {"weights": weights},
        "longterm.representative",
    )
