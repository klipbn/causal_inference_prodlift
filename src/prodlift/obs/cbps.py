"""Covariate balancing weights."""

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.registry import method
from ._calibration import ASSUMPTIONS, calibrate


@method(
    id="obs.cbps",
    needs=CrossSection,
    estimands=("ATT", "ATE", "ATO"),
    designs=("self_selected",),
    assumptions=ASSUMPTIONS,
    references=("doi:10.1111/rssb.12027",),
    inference="normal",
    coverage=("test_balance.py::test_balance_inference",),
)
def cbps(
    cs: CrossSection,
    *,
    estimand: str = "ATE",
    level: float = 0.95,
    seed: int = 0,
    post_treatment: tuple[str, ...] = (),
) -> Effect:
    """Fit just-identified logistic CBPS (Imai and Ratkovic, 2014).

    Solve sum(X * (D-p) * g(p) / (p*(1-p))) = 0 with p = expit(X beta).
    g is 1 for ATE, p for ATT and p*(1-p) for overlap (ATO).

    Requires overlap, conditional exchangeability and a correct tilt model.
    Sandwich inference includes weight estimation and optional clustering.

    Examples
    --------
    >>> import pandas as pd
    >>> data = pd.DataFrame(dict(y=[0,1,2,3],d=[0,0,1,1],x=[0,1,0,1]))
    >>> cbps(CrossSection(data,"y","d",("x",))).absolute.value
    2.0
    """
    return calibrate(cs, "obs.cbps", estimand, level, post_treatment)
