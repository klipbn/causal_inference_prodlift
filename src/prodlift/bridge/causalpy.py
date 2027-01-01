"""Bayesian synthetic controls with CausalPy."""

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval
from ..core.errors import invalid_field
from ..core.registry import method
from ..synth._fit import prepare
from ._models import metadata, require


def _predictive(
    gaps: NDArray[np.float64], sigma: NDArray[np.float64], level: float
) -> tuple[Interval, float]:
    """Invert the mixture of conditional Gaussian post means."""
    if (
        gaps.size < 2
        or gaps.shape != sigma.shape
        or not np.isfinite([gaps, sigma]).all()
        or np.any(sigma <= 0)
    ):
        raise invalid_field("draws")

    def quantile(p: float) -> float:
        radius = (abs(ndtri(p)) + 1) * sigma
        return float(
            brentq(
                lambda x: float(ndtr((x - gaps) / sigma).mean()) - p,
                (gaps - radius).min(),
                (gaps + radius).max(),
            )
        )

    tail = (1 - level) / 2
    interval = Interval(float(gaps.mean()), quantile(tail), quantile(1 - tail))
    return interval, float(np.sqrt(gaps.var() + np.mean(sigma**2)))


def _diagnostics(model: Any, hull: bool, weak: bool) -> tuple[Check, ...]:
    checks = [Check("sc.hull", "pass" if hull else "warn", params={"inside": int(hull)})]
    if weak:
        checks.append(Check("bridge.donors", "warn"))
    posterior = model.idata.posterior
    chains = posterior.sizes["chain"]
    converged = False
    if chains >= 2 and posterior.sizes["draw"] >= 4:
        az = require("arviz", "prodlift[bayes]")
        variables = ["beta", "y_hat_sigma"]
        rhat = az.rhat(posterior, var_names=variables).to_dataarray().values
        ess = az.ess(posterior, var_names=variables).to_dataarray().values
        converged = bool(np.all(np.isfinite(rhat) & (rhat <= 1.01)) and np.all(ess >= 100 * chains))
    if not converged:
        checks.append(Check("bridge.sampling", "warn"))
    divergences = int(model.idata.sample_stats["diverging"].sum())
    if divergences:
        checks.append(Check("bridge.divergence", "warn", statistic=divergences))
    return tuple(checks)


def _fit(cp: Any, model: Any, frame: pd.DataFrame, n: int, names: list[str]) -> Any:
    logger = logging.getLogger("pymc")
    level = logger.level
    try:
        logger.setLevel(max(logging.WARNING, logger.getEffectiveLevel()))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Convex hull assumption may be violated.*")
            warnings.filterwarnings("ignore", message="Control units .*pre-treatment correlation.*")
            return cp.SyntheticControl(frame, n, names, ["y"], model=model)
    finally:
        logger.setLevel(level)


@method(
    id="bridge.causalpy.synthetic_control",
    needs=Panel,
    tier="validated",
    coverage=("test_bridge.py::test_predictive",),
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=("stable_weights", "unaffected_donors", "iid_gaussian_errors"),
    references=("https://causalpy.readthedocs.io/en/latest/",),
    inference="posterior_predictive",
)
def synthetic_control(panel: Panel, *, seed: int = 0, level: float = 0.95, **params: Any) -> Effect:
    """Average treated minus synthetic outcomes over full post periods.

    Assumes stable convex weights and unaffected donors. Equal-tailed
    predictive limits include independent Gaussian noise in the post mean.

    Examples
    --------
    >>> from prodlift import Panel
    >>> df = pd.DataFrame(dict(i=np.repeat(range(3),20),t=np.tile(range(20),3),
    ...                        y=np.random.default_rng(1).normal(size=60)))
    >>> p = Panel(df.assign(d=(df.i.eq(0)&df.t.ge(15)).astype(int)),"i","t","y",treated="d")
    >>> synthetic_control(p).estimand
    'ATT'
    """
    cp = require("causalpy", "prodlift[bayes]")
    if panel.weight or not 0 < level < 1 or "random_seed" in params:
        raise invalid_field("weight / level / seed")
    fit, hull = prepare(panel)
    names = [f"x{i}" for i in range(len(fit.donors))]
    frame = pd.DataFrame(fit.arrays.Y[fit.donors].T, columns=names)
    frame["y"] = fit.arrays.Y[fit.target]
    frame = frame.loc[fit.pre | fit.post].reset_index(drop=True)
    opts = {
        "draws": 500,
        "tune": 500,
        "chains": 2,
        "cores": 1,
        **params,
        "random_seed": seed,
        "progressbar": False,
    }
    model = cp.pymc_models.WeightedSumFitter(sample_kwargs=opts)
    pre = frame.iloc[: int(fit.pre.sum())]
    weak = bool((pre[names].corrwith(pre.y).fillna(-1) < 0).any())
    sc = _fit(cp, model, frame, len(pre), names)
    gaps = sc.post_impact.mean("obs_ind").transpose("chain", "draw", "treated_units")
    sigma = model.idata.posterior["y_hat_sigma"].transpose("chain", "draw", "treated_units")
    interval, se = _predictive(
        np.asarray(gaps, float).ravel(),
        np.asarray(sigma, float).ravel() / np.sqrt(fit.post.sum()),
        level,
    )
    observed = float(frame.y.iloc[int(fit.pre.sum()) :].mean())
    return Effect(
        "bridge.causalpy.synthetic_control",
        panel.outcome,
        "ATT",
        interval,
        observed=observed,
        counterfactual=observed - interval.value,
        se=se,
        level=level,
        inference="posterior_predictive",
        checks=_diagnostics(model, hull, weak),
        meta=metadata("causalpy"),
    )


__all__ = ["synthetic_control"]
