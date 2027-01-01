"""Risk ratio sensitivity."""

from dataclasses import dataclass
from math import isfinite, sqrt

from ..core.effect import Effect, Interval
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method


@dataclass(frozen=True)
class EValue:
    point: float
    limit: float
    message: str

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        return tr("sens.ev", lang, point=self.point, limit=self.limit)


def _ev(rr: float) -> float:
    r = max(rr, 1 / rr)
    return r + sqrt(r * (r - 1))


@method(
    id="sens.evalue",
    needs=Effect,
    kind="diagnostic",
    tier="certified",
    coverage=("test_sens.py::test_null_diagnostics",),
    assumptions=("sens.rr",),
    references=("doi:10.7326/M16-2607",),
    golden=("sensitivity.evalue",),
)
def evalue(effect: Effect | Interval | float) -> EValue:
    """Return VanderWeele–Ding E-values on the risk ratio scale.

    Supply a positive RR, an RR interval or an Effect with estimand RR.

    Examples
    --------
    >>> evalue(1.8).point
    3.0
    """
    if isinstance(effect, Effect):
        if effect.estimand.lower() not in ("rr", "risk_ratio"):
            raise invalid_field("RR")
        effect = effect.absolute
    r, lo, hi = effect if isinstance(effect, Interval) else (effect,) * 3
    if not 0 < lo <= r <= hi or not isfinite(hi):
        raise invalid_field("RR")
    point = _ev(r)
    limit = _ev(min(hi, max(1.0, lo)))
    return EValue(point, limit, tr("sens.ev", point=point, limit=limit))
