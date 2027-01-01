"""Sensitivity to departures from parallel trends."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.effect import Effect
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._cells import Float
from ._honest import relative, smoothness


@dataclass(frozen=True)
class HonestResult:
    """Intervals and smallest supplied M covering zero, if any."""

    table: pd.DataFrame
    breakdown: float | None

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        if self.breakdown is None:
            return tr("summary.no_break", lang)
        return tr("summary.break", lang, m=self.breakdown)


@method(
    id="did.honest",
    needs=Effect,
    tier="certified",
    kind="diagnostic",
    designs=("staged",),
    assumptions=("bounded_trend_deviations", "joint_normality"),
    references=("doi:10.1093/restud/rdad018",),
    golden=("honest.published_R_HonestDiD_2014",),
    coverage=("test_honest_coverage.py::test_honest_coverage",),
)
def honest(
    effect: Effect,
    *,
    kind: str = "relative",
    m: tuple[float, ...] = (0.5, 1, 1.5, 2),
    horizon: int = 0,
) -> HonestResult:
    """Invert C-LF or construct fixed-length intervals (Rambachan and Roth, 2023).

    Assume jointly Gaussian event estimates. Relative bounds each post step
    by M times the largest absolute pre step. Smoothness bounds absolute
    second differences by M. Breakdown is evaluated on the supplied grid.

    Examples
    --------
    >>> from prodlift.core.effect import Interval
    >>> path = pd.DataFrame(dict(event=[-2,0],att=[0,0]))
    >>> e = Effect("did.twfe","y","ATT",Interval(0,-1,1),meta={"base":"universal"},
    ...            tables={"event":path}, influence=np.eye(2))
    >>> honest(e, m=(1,)).breakdown
    1.0
    """
    beta, sigma, pre = _inputs(effect)
    post = len(beta) - pre
    if (
        kind not in ("relative", "smoothness")
        or type(horizon) != int
        or not 0 <= horizon < post
        or not len(m)
        or not all(np.isfinite(x) and x >= 0 for x in m)
    ):
        raise DataProblem(tr("did.honest.options"))
    args = (beta, sigma, pre, horizon, 1 - effect.level)
    bounds = [relative(*args, x) for x in m] if kind == "relative" else smoothness(*args, m)
    table = pd.DataFrame(bounds, columns=["low", "high"])
    table.insert(0, "m", m)
    hits = table.loc[(table.low <= 0) & (table.high >= 0), "m"]
    return HonestResult(table, None if hits.empty else float(hits.min()))


def _inputs(effect: Effect) -> tuple[Float, Float, int]:
    path = effect.tables.get("event")
    cov = effect.tables.get("event_cov")
    phi = effect.influence
    if (
        effect.meta.get("base") != "universal"
        or effect.meta.get("anticipation", 0)
        or path is None
        or not {"event", "att"} <= set(path)
    ):
        raise DataProblem(tr("did.honest.input"))
    if cov is not None:
        sigma = cov.to_numpy(float)
    elif (
        phi is not None
        and phi.ndim == 2
        and len(phi)
        and effect.n.get("clusters", len(phi)) == len(phi)
    ):
        sigma = phi.T @ phi / len(phi) ** 2
    else:
        raise DataProblem(tr("did.honest.input"))
    if sigma.shape != (len(path),) * 2:
        raise DataProblem(tr("did.honest.input"))
    # att_gt includes the deterministic reference, whereas TWFE omits it.
    ref = path.event.to_numpy() == -1
    if ref.any():
        if (
            ref.sum() != 1
            or np.flatnonzero(ref)[0] != (path.event < -1).sum()
            or path.att[ref].item() != 0
            or ("se" in path and path.se[ref].item() != 0)
            or sigma[ref].any()
            or sigma[:, ref].any()
        ):
            raise DataProblem(tr("did.honest.input"))
        path = path.loc[~ref]
        sigma = sigma[np.ix_(~ref, ~ref)]
    beta = path.att.to_numpy(float)
    pre = int((path.event < 0).sum())
    post = len(beta) - pre
    if (
        not pre
        or not post
        or not np.array_equal(path.event, np.r_[np.arange(-pre - 1, -1), np.arange(post)])
        or not np.isfinite(beta).all()
    ):
        raise DataProblem(tr("did.honest.input"))
    if (
        not np.isfinite(sigma).all()
        or not np.allclose(sigma, sigma.T)
        or np.linalg.eigvalsh(sigma).min() <= 0
    ):
        raise DataProblem(tr("did.honest.input"))
    return beta, sigma, pre
