"""Mediation by a scalar intermediate outcome."""

from dataclasses import replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Claim, Effect, EffectTable, Interval
from ..core.errors import NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ..obs.aipw import _estimate
from ..stats import crossfit
from ..stats._wald import wald
from ..stats.logit import Logit

Array = NDArray[np.float64]
_NAMES = ("direct", "indirect", "total")
_ASSUMPTIONS = ("obs.exchangeability", "obs.positivity", "mediation.ignorability")


def _scores(
    cs: CrossSection, parts: NDArray[np.intp], p: Array, m0: Array, trim: float
) -> tuple[Array, Array]:
    df = cs.data
    d, m, y = (df[c].to_numpy(float) for c in (cs.treatment, cs.mediator, cs.outcome))
    x = np.column_stack((np.ones(len(d)), df[list(cs.covariates)].to_numpy(float)))
    z = np.column_stack((x, m))
    w = np.ones(len(d)) if cs.weight is None else df[cs.weight].to_numpy(float)
    keep = (p >= trim) & (p <= 1 - trim)
    p = np.where(keep, p, 0.5)
    direct = np.empty(len(d))
    shift = np.empty(len(d))
    for fold in np.unique(parts):
        test = parts == fold
        train = ~test if np.any(~test) else test
        a = train & (d == 1)
        b = train & (d == 0)
        if np.ptp(m[a]) == 0 or (np.unique(m).size == 2 and np.ptp(m[b]) == 0):
            raise NotIdentified(tr("mediation.support"))

        def fit(design: Array, target: Array, use: NDArray[np.bool_]) -> Array:
            root = np.sqrt(w[use])
            coef = np.linalg.lstsq(design[use] * root[:, None], target[use] * root, rcond=None)[0]
            return np.asarray(design @ coef, dtype=np.float64)

        mu = fit(z, y, a)
        eta = fit(x, mu, b)
        q = Logit().fit(z[train, 1:], d[train], sample_weight=w[train]).predict(z[test, 1:])
        if np.any(q <= 0):
            raise NotIdentified(tr("mediation.support"))
        # Bayes converts the mediator density ratio to treatment odds.
        correction = d[test] * (1 - q) / q * (y[test] - mu[test])
        direct[test] = (eta - m0)[test] + (
            correction + (1 - d[test]) * (mu - eta - y + m0)[test]
        ) / (1 - p[test])
        a1, a0 = fit(x, m, a), fit(x, m, b)
        shift[test] = (a1 - a0 + d * (m - a1) / p - (1 - d) * (m - a0) / (1 - p))[test]
    mass = w * keep
    mass /= mass.sum()
    return np.column_stack((direct, shift)), mass


def _bootstrap(influence: Array, cluster: Array | None, draws: int, seed: int) -> Array:
    if cluster is not None:
        sums = pd.DataFrame(influence).groupby(cluster).sum().to_numpy()
        influence = sums * np.sqrt(len(sums) / (len(sums) - 1))
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, 3))
    # One multiplier per independent unit, shared by all three contrasts.
    for start in range(0, draws, 64):
        block = samples[start : start + 64]
        block[:] = rng.standard_normal((len(block), len(influence))) @ influence
    return np.asarray(samples.std(axis=0, ddof=1), dtype=np.float64)


@method(
    id="mediation.natural",
    tier="validated",
    needs=CrossSection,
    estimands=_NAMES,
    designs=("random", "self_selected"),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1011.1079",),
    coverage=("test_mediation.py::test_interaction",),
    inference="multiplier_bootstrap",
)
def natural(
    cs: CrossSection,
    *,
    folds: int = 5,
    repeats: int = 5,
    trim: float = 0.01,
    draws: int = 999,
    seed: int = 0,
    level: float = 0.95,
) -> EffectTable:
    """Estimate natural direct, indirect and total effects in that order.

    Under sequential ignorability and overlap, estimate E[Y(1,M(0))]
    by eta + (1-D)(mu-eta)/(1-p) + D(1-q)(Y-mu)/[q(1-p)]
    (arXiv:1011.1079). Here mu is the treated regression on X,M,
    eta its control mean given X, p=P(D=1|X), q=P(D=1|X,M).
    Subtract the augmented control mean and use the median AIPW split.
    Wald intervals use a unit or cluster multiplier bootstrap of the scores.
    Sensitivity assumes hidden confounding inflates the treated mediator
    slope by delta outcome units per mediator unit, holding total fixed.

    Examples
    --------
    >>> df = pd.DataFrame(dict(y=[1,2,3,5]*50,d=[0,0,1,1]*50,m=[0,1,0,1]*50))
    >>> natural(CrossSection(df,"y","d",mediator="m"),folds=1)[0].estimand
    'direct'
    """
    if not cs.mediator or cs.mediator in (*cs.covariates, cs.outcome, cs.treatment):
        raise invalid_field("mediator")
    if not isinstance(draws, int) or draws < 2 or not isinstance(folds, int) or folds < 1:
        raise invalid_field("draws, folds")
    predictions: list[tuple[Array, Array, Array]] = []
    ate = _estimate(
        cs, None, None, folds, repeats, trim, "ATE", seed, level, predictions=predictions
    )
    selected = int(ate.meta["diagnostic_split"])
    cluster = None if cs.cluster is None else cs.data[cs.cluster].to_numpy()
    rng = np.random.default_rng(seed)
    parts = np.zeros(len(cs.data), dtype=np.intp)
    if folds > 1:
        for _ in range(selected + 1):
            parts = crossfit.folds(
                len(parts), folds, cluster=cluster, strata=cs.data[cs.treatment], rng=rng
            )
    p, m0, _ = predictions[selected]
    scores, mass = _scores(cs, parts, p, m0, trim)
    direct, shift = mass @ scores
    total = ate.absolute.value
    values = (direct, total - direct, total)
    di = mass * (scores[:, 0] - direct)
    assert ate.influence is not None
    ti = ate.influence[:, 0]
    influence = np.column_stack((di, ti - di, ti))
    errors = _bootstrap(influence, cluster, draws, seed)
    return _effects(ate, values, shift, errors, influence)


def _effects(
    ate: Effect, values: tuple[float, float, float], shift: float, errors: Array, influence: Array
) -> EffectTable:
    direct, _, total = values
    df = ate.meta.get("df", np.inf)
    limits = [wald(v, s, ate.level, df) for v, s in zip(values, errors.tolist(), strict=True)]
    delta = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    adjusted = direct + delta * shift
    sensitivity = pd.DataFrame({"delta": delta, "direct": adjusted, "indirect": total - adjusted})
    warning = Check("mediation.ignorability", "warn", params={"summary": True})
    return EffectTable(
        replace(
            ate,
            method="mediation.natural",
            estimand=name,
            absolute=Interval(value, low, high),
            se=se if df >= 1 else None,
            p_value=p,
            inference="multiplier_bootstrap",
            claim=Claim.CAUSAL_IF,
            assumptions=_ASSUMPTIONS,
            checks=(warning, *ate.checks),
            tables={**ate.tables, "sensitivity": sensitivity},
            influence=influence[:, i : i + 1],
            meta={**ate.meta, "index": i},
        )
        for i, (name, value, se, (low, high, p)) in enumerate(
            zip(_NAMES, values, errors.tolist(), limits, strict=True)
        )
    )
