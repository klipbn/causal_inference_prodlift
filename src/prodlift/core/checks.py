"""Diagnostics and the common rule for tests of identifying assumptions."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .i18n import tr

Status = Literal["pass", "warn", "fail", "skip"]


@dataclass(frozen=True)
class Check:
    """A diagnostic with a machine-readable outcome and localized explanation."""

    id: str
    status: Status
    critical: bool = False
    statistic: float | None = None
    threshold: float | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    def text(self, lang: str | None = None) -> str:
        """Render a diagnostic without losing a low-power warning."""
        values = {"statistic": self.statistic, "threshold": self.threshold, **self.params}
        message = tr(self.id, lang, **values)
        if self.status == "skip" and "reason" in self.params:
            reason = tr(f"refute.{self.params['reason']}", lang, **values)
            return tr("refute.skip", lang, name=message, reason=reason)
        if self.status == "warn" and self.params.get("weak"):
            floor = self.params.get("min_p")
            key = "check.weak"
            if self.threshold is not None and floor is not None and floor > self.threshold:
                key = "check.discrete"
            elif "power" in self.params and self.params["power"] is None:
                key = "check.unknown_power"
            stop = "" if message.endswith((".", "?", "!")) else "."
            return f"{message}{stop} {tr(key, lang, **values)}"
        return message


def power_check(
    id: str,
    *,
    violated: bool,
    power: float | None,
    critical: bool = False,
    statistic: float | None = None,
    threshold: float | None = None,
    params: Mapping[str, Any] | None = None,
) -> Check:
    """Require at least 50% power against a violation half the estimated change.

    Examples
    --------
    >>> power_check("trend", violated=False, power=0.49).status
    'warn'
    """
    strong = power is not None and 0.5 <= power <= 1
    status: Status = "fail" if violated else "pass" if strong else "warn"
    details = {**(params or {}), "power": power, "weak": status == "warn"}
    return Check(id, status, critical, statistic, threshold, details)
