"""Optional formula regression adapter."""

from importlib import import_module
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

from ..core.effect import Effect, Interval
from ..core.errors import DataProblem, MissingExtra, invalid_field
from ..core.i18n import tr
from ..core.registry import method


@method(
    id="bridge.pyfixest.feols",
    needs=pd.DataFrame,
    estimands=("coefficient",),
    assumptions=("linear conditional mean", "correct covariance specification"),
    references=("https://pyfixest.org/reference/estimation.api.feols.feols.html",),
    tier="validated",
    golden=("did_mpdta.twfe",),
    coverage=("test_other_bridges.py::test_ols",),
)
def feols(
    formula: str, data: pd.DataFrame, *, term: str | None = None, level: float = 0.95, **params: Any
) -> Effect:
    """Report one slope from OLS after absorbing optional fixed effects.

    Assumes a linear conditional mean and correctly specified covariance.
    Specify term for multiple slopes. Inference uses pyfixest's degrees of
    freedom and covariance settings. Association alone cannot identify a cause.

    Examples
    --------
    >>> d = pd.DataFrame(dict(x=range(6), y=[0,2,1,4,3,6]))
    >>> feols("y ~ x", d).absolute.value > 0
    True
    """
    try:
        fit = import_module("pyfixest").feols
    except ImportError as exc:
        raise MissingExtra(tr("other.missing", package="pyfixest")) from exc
    if not 0 < level < 1 or not isinstance(data, pd.DataFrame):
        raise invalid_field("level, data")
    model = fit(formula, data=data, **params)
    if not hasattr(model, "coef") or not isinstance(coefs := model.coef(), pd.Series):
        raise DataProblem(tr("other.term"))
    slopes = coefs.drop("Intercept", errors="ignore")
    if term is None and len(slopes) == 1:
        term = slopes.index[0]
    if term is None or term not in coefs:
        raise DataProblem(tr("other.term"))
    beta = float(coefs.loc[term])
    se = float(model.se().loc[term])
    p = float(model.pvalue().loc[term])
    lo, hi = map(float, model.confint(alpha=1 - level).loc[term])
    if not np.isfinite([beta, se, p, lo, hi]).all():
        raise DataProblem(tr("other.term"))
    return Effect(
        "bridge.pyfixest.feols",
        formula.split("~")[0].strip(),
        "coefficient",
        Interval(beta, lo, hi),
        se=se,
        p_value=p,
        level=level,
        inference="pyfixest",
        meta={"term": term, "package": "pyfixest", "package_version": version("pyfixest")},
    )


__all__ = ["feols"]
