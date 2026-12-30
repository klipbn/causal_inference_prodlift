"""Observational protocol settings and sensitivity checks."""

from typing import Any

from ..core import registry
from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect


def diagnostics(
    cs: CrossSection, e: Effect, control: str | None, options: dict[str, Any]
) -> list[Check]:
    # Orient the contrast toward zero for either sign of additive bias.
    shift = registry._functions["sens.tipping_point"](abs(e.absolute.value)).shift
    checks = [
        Check(
            "sensitivity",
            "pass",
            statistic=shift,
            params={"summary": True, "method": "sens.tipping_point"},
        )
    ]
    if control is not None:
        checks.append(
            registry._functions["obs.negative_control"](
                cs, control, estimator=e.method, reference=e.absolute.value, **options
            )
        )
    return checks
