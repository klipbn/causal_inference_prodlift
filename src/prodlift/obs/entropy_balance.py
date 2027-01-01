"""Covariate balancing weights."""

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.registry import method
from ._calibration import ASSUMPTIONS, calibrate


@method(
    id="obs.entropy_balance",
    needs=CrossSection,
    estimands=("ATT", "ATE", "ATO"),
    designs=("self_selected",),
    assumptions=ASSUMPTIONS,
    references=("doi:10.1093/pan/mpr025",),
    tier="validated",
    golden=("observational.nsw.entropy_balancing_ess",),
    inference="normal",
    coverage=("test_balance.py::test_balance_inference", "test_obs.py::test_few_clusters"),
)
def entropy_balance(
    cs: CrossSection,
    *,
    estimand: str = "ATT",
    level: float = 0.95,
    seed: int = 0,
    post_treatment: tuple[str, ...] = (),
) -> Effect:
    """Minimize relative entropy subject to covariate balance (Hainmueller, 2012).

    Newton solves sum(control * exp(X beta) * X) = sum(treated * X)
    including an intercept for ATT. ATE calibrates each arm to the sample.
    ATO uses the binary entropy dual (logistic overlap weights).

    Requires overlap, conditional exchangeability and a correct tilt model.
    Sandwich inference includes weight estimation and optional clustering.

    Examples
    --------
    >>> import pandas as pd
    >>> data = pd.DataFrame(dict(y=[0,1,2,3],d=[0,0,1,1],x=[0,1,0,1]))
    >>> entropy_balance(CrossSection(data,"y","d",("x",))).absolute.value
    2.0
    """
    return calibrate(cs, "obs.entropy_balance", estimand, level, post_treatment)
