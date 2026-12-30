"""Regression kink design."""

from typing import Literal

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.registry import method
from .sharp import Bandwidth, _estimate


@method(
    id="rdd.kink",
    needs=CrossSection,
    estimands=("RKD",),
    designs=("threshold",),
    assumptions=("rdd.continuity", "rdd.smooth_slope"),
    references=("doi:10.3982/ECTA11224",),
    tier="experimental",
    coverage=("test_rdd_extensions.py::test_threshold_inference",),
    inference="nn",
)
def kink(
    cs: CrossSection,
    *,
    h: Bandwidth | Literal["cer"] = "auto",
    b: Bandwidth = "auto",
    kernel: str = "triangular",
    p: int = 2,
    inference: str | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate the right minus left derivative in original score units.

    Notes
    -----
    Requires a smooth counterfactual slope and no sorting (Card et al.,
    2015). Use coefficient one divided by h in both the local polynomial
    and its bias projection. This is the reduced-form slope change per
    unit score, assuming a unit policy kink for a causal interpretation.

    Examples
    --------
    >>> from prodlift import sim, rdd
    >>> rdd.kink(sim.threshold(effect=0).data).estimand
    'RKD'
    """
    return _estimate(cs, h, b, kernel, p, inference, level, seed, 1)
