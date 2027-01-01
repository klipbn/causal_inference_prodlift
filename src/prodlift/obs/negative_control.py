"""Negative outcome controls for observational contrasts."""

from dataclasses import replace
from typing import Any

from scipy.special import ndtr, ndtri

from ..core import registry
from ..core.checks import Check, power_check
from ..core.contracts import CrossSection
from ..core.errors import invalid_field
from ..core.registry import method


@method(
    id="obs.negative_control",
    needs=CrossSection,
    kind="diagnostic",
    designs=("self_selected",),
    tier="validated",
    assumptions=("obs.unaffected",),
    references=("doi:10.1097/EDE.0b013e3181d61eeb",),
    coverage=("test_negative_control.py::test_negative_control_size",),
)
def negative_control(
    cs: CrossSection,
    outcome: str,
    *,
    estimator: str = "obs.aipw",
    reference: float | None = None,
    **params: Any,
) -> Check:
    """Refit the same estimator on an unaffected outcome sharing confounders.

    Following Lipsitch et al. (2010), reject when the interval excludes zero.
    Power uses half the primary estimate (reference) on a comparable scale.
    A null result cannot establish absence of confounding.

    Examples
    --------
    >>> import pandas as pd
    >>> df=pd.DataFrame(dict(d=[0,1]*100,y=range(200),z=[1,4,2,5]*50))
    >>> negative_control(CrossSection(df,"y","d"),"z",folds=1).status
    'fail'
    """
    if outcome in (cs.outcome, cs.treatment, *cs.covariates) or outcome not in cs.data:
        raise invalid_field("outcome")
    if not estimator.startswith("obs.") or registry.lookup(estimator).kind != "estimator":
        raise invalid_field("estimator")
    fit = registry._functions[estimator]
    if params.get("mode") == "design":
        raise invalid_field("mode")
    e = fit(replace(cs, outcome=outcome), **params)
    ci = e.absolute
    rejected = ci.low > 0 or ci.high < 0
    power = None
    if e.se and e.se > 0:
        if reference is None:
            reference = fit(cs, **params).absolute.value
        shift = abs(reference) / (2 * e.se)
        cutoff = ndtri((1 + e.level) / 2)
        power = float(ndtr(shift - cutoff) + ndtr(-shift - cutoff))
    return power_check(
        "obs.negative_control",
        violated=rejected,
        power=power,
        critical=True,
        statistic=ci.value,
        threshold=0,
        params={"outcome": outcome, "low": ci.low, "high": ci.high, "summary": True},
    )
