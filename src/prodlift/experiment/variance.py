"""Variance reduction for randomized units with pretreatment information."""

from collections.abc import Hashable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from ..core.aggregates import Aggregates, Moments
from ..core.checks import Check, power_check
from ..core.contracts import Mean, Ratio, Trial
from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ..stats.crossfit import folds, predict
from ._common import (
    ASSUMPTIONS,
    Arm,
    Cells,
    arm_cells,
    check_size,
    contrast,
    contributions,
    metric_for,
    skew_check,
    treatment,
)

Array = NDArray[np.float64]
_COVERAGE = ("test_variance.py::test_variance",)
_PRE = (*ASSUMPTIONS, "pretreatment_covariates")


def _metric(t: Trial, name: str) -> Mean | Ratio:
    for m in t.metrics:
        if m.name == name and isinstance(m, (Mean, Ratio)):
            return m
    raise DataProblem(tr("experiment.metric", name=name, kind="Mean / Ratio"))


def _gradient(cols: tuple[str, ...], m: Mean | Ratio, x: Array) -> tuple[float, Array]:
    g = np.zeros_like(x)
    if isinstance(m, Mean):
        i = cols.index(m.column)
        g[i] = 1
        return float(x[i]), g
    i, j = cols.index(m.numerator), cols.index(m.denominator)
    r = x[i] / x[j]
    g[i] = 1 / x[j]
    g[j] -= r / x[j]
    return float(r), g


def _balance(
    a: Moments,
    b: Moments,
    cols: tuple[str, ...],
    features: Sequence[str],
    slopes: dict[str, float],
    effect: float,
) -> tuple[Check, ...]:
    diff = a.means - b.means
    var = np.diag(a.cov / (a.n - 1) + b.cov / (b.n - 1))
    threshold = 0.01 / len(features)
    checks = []
    for f in features:
        i = cols.index(f)
        p = float(2 * ndtr(-abs(diff[i]) / np.sqrt(var[i]))) if var[i] > 0 else float(diff[i] == 0)
        # Only a linear adjustment maps a feature shift to outcome units.
        power = None
        scale = abs(slopes.get(f, 0.0)) * np.sqrt(max(var[i], 0.0))
        if scale > 0:
            shift = abs(effect) / (2 * scale)
            tail = ndtri(threshold / 2)
            power = float(ndtr(tail + shift) + ndtr(tail - shift))
        checks.append(
            power_check(
                "experiment.balance",
                violated=p < threshold,
                critical=True,
                power=power,
                statistic=p,
                threshold=threshold,
                params={"feature": f},
            )
        )
    return tuple(checks)


def _adjust(
    t: Trial,
    m: Mean | Ratio,
    label: Hashable,
    level: float,
    data: Aggregates,
    features: Sequence[str],
    controls: Sequence[str],
    name: str,
    rows: pd.DataFrame | None = None,
) -> Effect:
    a, b = data.by_variant(label), data.by_variant(t.control)
    check_size(a.n)
    check_size(b.n)
    pooled = a._merge(b)
    cols = data.columns
    idx = [cols.index(f) for f in controls]
    _, g = _gradient(cols, m, pooled.means)
    xx = pooled.cov[np.ix_(idx, idx)]
    # Standardize before solving so units of measurement do not determine rank.
    scale = np.sqrt(np.maximum(np.diag(xx), 0))
    scale[scale == 0] = 1
    beta = (
        np.linalg.pinv(xx / scale[:, None] / scale, hermitian=True)
        @ ((pooled.cov[idx] @ g) / scale)
        / scale
    )

    def adjusted(group: Moments) -> Arm:
        value, gradient = _gradient(cols, m, group.means)
        gradient[idx] -= beta
        variance = gradient @ group.cov @ gradient / (group.n - 1)
        offset = beta @ (group.means[idx] - pooled.means[idx])
        return Arm(float(value - offset), max(float(variance), 0.0), group.n)

    treated, control = adjusted(a), adjusted(b)
    slopes = dict(zip(controls, beta, strict=True))
    checks = _balance(a, b, cols, features, slopes, treated.value - control.value)
    checks += skew_check(arm_cells(t, m, label, rows, slopes))
    result = contrast(t, name, m.name, label, treated, control, level, checks=checks)
    return _estimand(result, m)


def _estimand(e: Effect, m: Mean | Ratio) -> Effect:
    if isinstance(m, Ratio):
        return replace(
            e, estimand="ratio_difference", assumptions=(*e.assumptions, "positive_denominator")
        )
    return e


@method(
    id="experiment.cuped",
    needs=Trial,
    designs=("random",),
    estimands=("ATE", "ratio_difference"),
    assumptions=_PRE,
    references=("doi:10.1145/2433396.2433413",),
    tier="certified",
    golden=("experiments.cuped",),
    coverage=_COVERAGE,
    inference="delta_welch",
)
def cuped(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Subtract pooled regression slopes times deviations from pooled covariate means.

    Use pre-assignment metric covariates (missing history counts as zero).
    For ratios with positive denominators regress the pooled delta linearization.
    Balance uses two-sided normal tests with a 1% Bonferroni threshold.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame(dict(v=[0,0,1,1], y=[1,3,4,6], x=[0,1,0,1]))
    >>> cuped(Trial(d,"v",0,(Mean("m","y",("x",)),)),metric="m").absolute.value
    3.0
    """
    m = _metric(trial, metric)
    label = treatment(trial, variant, level)
    features = tuple(dict.fromkeys(m.covariates))
    outcomes = [m.column] if isinstance(m, Mean) else [m.numerator, m.denominator]
    if not features or set(features).intersection([trial.variant, trial.exposed, *outcomes]):
        raise DataProblem(tr("experiment.features"))
    return _adjust(
        trial, m, label, level, trial.aggregates(), features, features, "experiment.cuped"
    )


class _Quadratic:
    """Small nonlinear default requiring no optional dependencies."""

    def fit(self, x: Array, y: Array) -> None:
        self.center = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.beta = np.linalg.lstsq(self._design(x), y, rcond=None)[0]

    def _design(self, x: Array) -> Array:
        z = (x - self.center) / self.scale
        return np.column_stack((np.ones(len(x)), z, z * z))

    def predict(self, x: Array) -> Array:
        return self._design(x) @ self.beta


@method(
    id="experiment.cupac",
    needs=Trial,
    designs=("random",),
    estimands=("ATE",),
    assumptions=(*_PRE, "out_of_fold_predictions"),
    references=("arXiv:2106.07263",),
    tier="validated",
    coverage=_COVERAGE,
    inference="crossfit_welch",
)
def cupac(
    trial: Trial,
    *,
    metric: str,
    features: Sequence[str],
    model: Any = None,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Use held-out predictions as a CUPED control for randomized means.

    Supply numeric pre-assignment features only. Missing values count as zero.
    Up to five folds fit additive quadratic regression or a supplied fit/predict model.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame(dict(v=[0,0,1,1], y=[1,3,4,6], x=[0,1,0,1]))
    >>> cupac(Trial(d,"v",0,(Mean("m","y"),)),metric="m",features=["x"]).n["units"]
    4
    """
    m = metric_for(trial, metric, Mean)
    rows = trial.rows("experiment.cupac")
    label = treatment(trial, variant, level)
    cols = list(dict.fromkeys([features] if isinstance(features, str) else features))
    if (
        not cols
        or set(cols) - set(rows)
        or set(cols).intersection([m.column, trial.variant, trial.exposed])
    ):
        raise DataProblem(tr("experiment.features"))
    frame = rows.loc[
        rows[trial.variant].isin([trial.control, label]), [trial.variant, m.column, *cols]
    ].copy()
    try:
        x = frame[cols].astype(float).fillna(0.0)
    except (ValueError, TypeError) as exc:
        raise DataProblem(tr("experiment.features")) from exc
    if not np.isfinite(x.to_numpy()).all():
        raise DataProblem(tr("experiment.features"))
    frame[cols] = x
    key = "_prediction"
    while key in frame:
        key += "_"
    split = folds(
        len(x), min(5, len(x)), strata=frame[trial.variant], rng=np.random.default_rng(seed)
    )
    frame[key] = predict(
        _Quadratic() if model is None else model, x.to_numpy(), frame[m.column], split
    )
    data = Aggregates.from_frame(frame, [trial.variant], [m.column, *cols, key])
    return _adjust(trial, m, label, level, data, cols, [key], "experiment.cupac", frame)


@method(
    id="experiment.stratified",
    needs=Trial,
    designs=("random",),
    estimands=("ATE", "ratio_difference"),
    assumptions=(*ASSUMPTIONS, "fixed_stratum_weights"),
    references=("doi:10.1111/j.1467-9868.2012.01048.x",),
    tier="validated",
    coverage=_COVERAGE,
    inference="stratified_welch",
)
def stratified(
    trial: Trial,
    *,
    metric: str,
    variant: Hashable | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Standardize arm moments to fixed pooled stratum proportions.

    Combine independent cell variances with squared weights and Satterthwaite
    degrees of freedom. For ratios divide standardized means.

    Examples
    --------
    >>> import pandas as pd
    >>> d = pd.DataFrame(dict(v=[0,0,1,1], y=[1,3,4,6], s=1))
    >>> stratified(Trial(d,"v",0,(Mean("m","y"),),strata="s"),metric="m").absolute.value
    3.0
    """
    m = _metric(trial, metric)
    label = treatment(trial, variant, level)
    if trial.strata is None:
        raise DataProblem(tr("experiment.strata"))
    data = trial.aggregates()
    table = data.table
    cells = [
        table.loc[table[trial.variant].isin([arm]), trial.strata].tolist()
        for arm in (label, trial.control)
    ]
    if set(cells[0]) != set(cells[1]):
        raise DataProblem(tr("experiment.strata"))
    groups = [[data.stats(arm, s) for s in cells[0]] for arm in (label, trial.control)]
    weights = np.array([a.n + b.n for a, b in zip(*groups, strict=True)], dtype=float)
    weights /= weights.sum()
    terms = []
    arms = []
    for group in groups:
        value, g = _gradient(data.columns, m, weights @ np.stack([a.means for a in group]))
        variance = 0.0
        for w, a in zip(weights, group, strict=True):
            check_size(a.n)
            v = max(float(w * w * (g @ a.cov @ g) / (a.n - 1)), 0.0)
            variance += v
            terms.append(v * v / (a.n - 1))
        arms.append(Arm(value, variance, sum(a.n for a in group)))
    df = (arms[0].variance + arms[1].variance) ** 2 / sum(terms) if sum(terms) else np.inf
    checks = skew_check(_strata_cells(trial, m, label, dict(zip(cells[0], weights, strict=True))))
    return _estimand(
        contrast(
            trial,
            "experiment.stratified",
            metric,
            label,
            arms[0],
            arms[1],
            level,
            df=df,
            checks=checks,
        ),
        m,
    )


def _strata_cells(
    t: Trial, m: Mean | Ratio, label: Hashable, weights: dict[Hashable, float]
) -> Cells:
    """Split unit contributions by arm and stratum. Aggregated data have none."""
    if isinstance(t.data, Aggregates):
        return ()
    cells = []
    for sign, arm in ((1.0, label), (-1.0, t.control)):
        rows = t.data[t.data[t.variant].isin([arm])]
        y = contributions(rows, m)
        cells += [(sign * w, y[rows[t.strata].isin([s])]) for s, w in weights.items()]
    return cells
