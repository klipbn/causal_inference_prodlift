"""Additive bias threshold."""

from dataclasses import dataclass
from math import isfinite

from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method


@dataclass(frozen=True)
class TippingPoint:
    shift: float
    message: str


@method(
    id="sens.tipping_point",
    needs=Effect,
    kind="diagnostic",
    tier="validated",
    coverage=("test_sens.py::test_null_diagnostics",),
    assumptions=("sens.additive",),
    references=("doi:10.1111/rssb.12348",),
)
def tipping_point(effect: Effect | float, minimum: float = 0.0) -> TippingPoint:
    """Find the infimum downward additive bias crossing the decision threshold.

    Examples
    --------
    >>> tipping_point(4.,1.).shift
    3.0
    """
    value = effect.absolute.value if isinstance(effect, Effect) else effect
    if not isfinite(value - minimum):
        raise invalid_field("effect, minimum")
    shift = max(0.0, value - minimum)
    return TippingPoint(
        shift, tr("sens.below" if value < minimum else "sens.shift", shift=shift, minimum=minimum)
    )
