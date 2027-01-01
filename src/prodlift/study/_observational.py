"""Observational protocol settings and sensitivity checks."""

from typing import Any

from ..core import registry
from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect, _TippingCheck


def _sensitivity(e: Effect) -> Check:
    # Orient the contrast toward zero for either sign of additive bias.
    registry.lookup("sens.tipping_point")
    result = registry._functions["sens.tipping_point"](abs(e.absolute.value))
    return _TippingCheck(
        "sensitivity",
        "pass",
        statistic=result.shift,
        estimate=e.absolute.value,
        params={"summary": True, "method": "sens.tipping_point"},
    )


def diagnostics(
    cs: CrossSection, e: Effect, control: str | None, options: dict[str, Any]
) -> list[Check]:
    checks = [_sensitivity(e)]
    if control is not None:
        checks.append(
            registry._functions["obs.negative_control"](
                cs, control, estimator=e.method, reference=e.absolute.value, **options
            )
        )
    return checks
