"""End-of-panel lag diagnostic, independent of estimator selection."""

import numpy as np

from ..core._panel import PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel


def delay_checks(panel: Panel, a: PanelArrays, checks: list[Check]) -> None:
    if panel.maturity is not None:
        checks.extend(c for c in panel.issues() if c.id == "delay.count")
        return
    if a.Y.shape[1] < 2:
        return
    # Match the same units within each arm to avoid compositional changes.
    for group in (0, 1):
        use = (a.D[:, -1] == group) & (np.isfinite(a.Y[:, -2:]) & ~a.launch[:, -2:]).all(axis=1)
        if not use.any():
            return
        means = np.average(a.Y[use, -2:], axis=0, weights=a.weights[use, -2:])
        if means[-1] >= means[0]:
            return
    checks.append(Check("study.delay", "warn", params={"summary": True}))
