"""Independent numerical checks of selected estimation specifications."""

from importlib import import_module
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

from ..core.contracts import CrossSection, Panel
from ..core.effect import Effect
from ..core.errors import DataProblem, MissingExtra
from ..core.i18n import tr
from ..core.registry import method

_PACKAGES = {
    "did.twfe": "pyfixest",
    "did.att_gt": "diff-diff",
    "obs.regression": "linearmodels",
    "obs.dml_plr": "DoubleML",
    "synth.sc": "pysyncon",
}


def _require(condition: object) -> None:
    if not condition:
        raise DataProblem(tr("crosscheck.spec"))


def _synthetic(package: Any, panel: Panel) -> tuple[float, float]:
    a = panel.arrays()
    treated = np.asarray(a.D.any(axis=1), dtype=bool)
    _require(treated.sum() == 1 and len(treated) >= 4)
    post = a.D[treated][0].astype(bool)
    donors = a.Y[~treated]

    def gap(y: Any, pool: Any) -> float:
        # Remove a common time path to condition the QP without changing simplex gaps.
        weights, _ = package.Synth.w_optimize(
            np.eye((~post).sum()),
            (pool[:, ~post] - y[~post]).T / max(1.0, np.std(pool[:, ~post])),
            np.zeros((~post).sum()),
            qp_options={"ftol": 1e-12, "maxiter": 1000},
        )
        _require(np.isclose(weights.sum(), 1) and weights.min() >= -1e-8)
        return float((y[post] - weights @ pool[:, post]).mean())

    placebo = [gap(y, np.delete(donors, i, axis=0)) for i, y in enumerate(donors)]
    return gap(a.Y[treated][0], donors), float(np.std(placebo, ddof=1))


def _panel(package: Any, e: Effect, p: Panel) -> tuple[float, float]:
    a = p.arrays()
    params = e.meta.get("params", {})
    _require(not p.covariates and np.isfinite(a.Y).all() and not a.launch.any())
    if e.method == "synth.sc":
        _require(params.get("match") == "outcomes" and params.get("inference") == "placebo")
        return _synthetic(package, p)
    i, t = np.indices(a.Y.shape)
    df = pd.DataFrame({"y": a.Y.ravel(), "d": a.D.ravel(), "i": i.ravel(), "t": t.ravel() + 1})
    if e.method == "did.twfe":
        _require(not params.get("event"))
        fit = package.feols("y ~ d | i + t", data=df, vcov={"CRV1": "i"})
        return float(fit.coef()["d"]), float(fit.se()["d"])
    _require(params.get("aggregate") == "simple" and not params.get("anticipation"))
    df["g"] = np.where(a.D.any(axis=1), a.D.argmax(axis=1) + 1, 0)[df.i]
    model = package.CallawaySantAnna(
        control_group="never_treated" if params["control"] == "never" else "not_yet_treated",
        estimation_method=params["method"],
        base_period=params["base"],
        cband=False,
    )
    fit = model.fit(df, outcome="y", unit="i", time="t", first_treat="g")
    return float(fit.att), float(fit.se)


def _section(package: Any, e: Effect, cs: CrossSection) -> tuple[float, float]:
    params = e.meta.get("params", {})
    _require(cs.treatment)
    df = cs.data
    x = df[list(cs.covariates)].to_numpy(dtype=float)
    d = df[cs.treatment].to_numpy(dtype=float)
    y = df[cs.outcome].to_numpy(dtype=float)
    if e.method == "obs.regression":
        _require(e.estimand == "ATE")
        x = x - x.mean(axis=0)
        design = np.column_stack([np.ones(len(y)), d, x])
        if not params.get("pooled"):
            design = np.column_stack([design, x * d[:, None]])
        fit = package.IV2SLS(y, design, None, None).fit(cov_type="robust")
        return float(fit.params.iloc[1]), float(fit.std_errors.iloc[1])
    _require(params.get("outcome_model") == params.get("treatment_model") == "LinearRegression")
    folds = np.asarray(params.get("folds"))
    _require(folds.shape == y.shape)
    splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in np.unique(folds)]
    learner = import_module("sklearn.linear_model").LinearRegression
    model = package.DoubleMLPLR(
        package.DoubleMLData.from_arrays(x, y, d),
        learner(),
        learner(),
        n_folds=len(splits),
        draw_sample_splitting=False,
    )
    model.set_sample_splitting(splits)
    model.fit()
    return float(model.coef[0]), float(model.se[0])


@method(
    id="bridge.crosscheck",
    needs=Effect,
    kind="diagnostic",
    references=("arXiv:1803.09015", "arXiv:1608.00060", "arXiv:1208.2301"),
    assumptions=("same sample and estimation specification",),
    golden=(
        "did_mpdta.twfe",
        "did_castle.cohort_first_post_year.cs_never_dr",
        "synth.sc_outcomes_only.att",
        "observational.nhefs.g_formula_ate",
        "dml.plr",
    ),
)
def crosscheck(effect: Effect, data: Panel | CrossSection) -> pd.DataFrame:
    """Refit an unweighted specification and report absolute gaps in prodlift SEs.

    Pass the original data in the original order. For outcome-only synthetic
    control use the sample SD of donor placebo gaps when no SE is available.
    Panels with denominator weights are unsupported.
    PLR requires explicit fold labels and default LinearRegression learners.
    Agreement checks implementation, not identification.

    Examples
    --------
    >>> import prodlift as pl
    >>> df = pd.DataFrame(dict(y=[1,3,2,6,3,4], d=[0,0,0,1,1,1]))
    >>> cs = CrossSection(df,"y","d")
    >>> crosscheck(pl.obs.regression(cs),cs).package.iloc[0]
    'linearmodels'
    """
    _require(isinstance(effect, Effect) and effect.method in _PACKAGES)
    panel = effect.method.startswith(("did.", "synth."))
    _require(isinstance(data, Panel if panel else CrossSection))
    _require(data.weight is None and data.cluster is None and data.outcome == effect.outcome)
    if isinstance(data, Panel):
        _require(data.denominator is None)
    if effect.method == "obs.dml_plr":
        _require(effect.meta.get("default_linear_regression") is True)
    if "fingerprint" in effect.meta:
        _require(data.fingerprint() == effect.meta["fingerprint"])
    name = _PACKAGES[effect.method]
    try:
        package = import_module(name.lower().replace("-", "_"))
    except ImportError as exc:
        raise MissingExtra(tr("other.missing", package=name)) from exc
    estimate, se = (
        _panel(package, effect, data)
        if isinstance(data, Panel)
        else _section(package, effect, data)
    )
    scale = se if effect.se is None and effect.method == "synth.sc" else effect.se
    if (
        scale is None
        or scale <= 0
        or se < 0
        or not np.isfinite([estimate, se, scale, effect.absolute.value]).all()
    ):
        raise DataProblem(tr("crosscheck.scale"))
    delta = abs(estimate - effect.absolute.value) / scale
    return pd.DataFrame(
        [
            {
                "package": name,
                "version": version(name),
                "estimate": estimate,
                "se": se,
                "scale": scale,
                "delta_se": delta,
                "explanation": tr("crosscheck.review") if delta > 0.1 else "",
            }
        ]
    )
