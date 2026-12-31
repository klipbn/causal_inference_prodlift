"""Omitted variable bias in classical least squares."""

from dataclasses import dataclass
from math import copysign, isfinite, sqrt

import numpy as np
import pandas as pd
from scipy.stats import t

from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ..stats.linear import LinearFit


@dataclass(frozen=True)
class OvbResult:
    estimate: float
    se: float
    rv: float
    rv_alpha: float
    partial_r2: float
    bounds: pd.DataFrame
    message: str

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        return tr("sens.rv", lang, rv=self.rv)


def _bound(k: float, rd: float, fy: float, b: float, se: float, df: float) -> dict[str, float]:
    dz = k * rd / (1 - rd)
    if not 0 <= dz < 1 or k < 0:
        raise invalid_field("k")
    zx = dz * rd / (1 - k * rd)
    if zx >= 1:
        raise invalid_field("k")
    yz = (sqrt(k) + sqrt(zx)) ** 2 / (1 - zx) * fy
    if yz >= 1:
        raise invalid_field("k")
    adj = b - copysign(se * sqrt(df * yz * dz / (1 - dz)), b)
    error = se * sqrt((1 - yz) / (1 - dz) * df / (df - 1))
    return {
        "k": k,
        "r2dz_x": dz,
        "r2yz_dx": yz,
        "adjusted_estimate": adj,
        "adjusted_se": error,
        "adjusted_t": adj / error,
    }


def _rv(f: float) -> float:
    return 2 * f / (sqrt(f * f + 4) + f)


@method(
    id="sens.ovb",
    needs=LinearFit,
    kind="diagnostic",
    tier="certified",
    coverage=("test_sens.py::test_null_diagnostics",),
    assumptions=("sens.linear",),
    references=("doi:10.1111/rssb.12348",),
    golden=("sensitivity.darfur", "sensitivity.darfur_bounds_female"),
)
def ovb(
    effect_or_fit: Effect | LinearFit,
    benchmark: str | None = None,
    k: tuple[float, ...] = (1, 2, 3),
) -> OvbResult:
    """Compute Cinelli–Hazlett robustness values at 5% under iid OLS.

    Put treatment last in the retained design. Effects need classical SE
    and residual df in meta. Named benchmarks require the original fit.

    Examples
    --------
    >>> from prodlift.stats.linear import ols
    >>> ovb(ols([1,2,4,4],[[1,0],[1,1],[1,2],[1,3]])).rv > 0
    True
    """
    fit = effect_or_fit
    rows = []
    if isinstance(fit, Effect):
        if benchmark is not None or fit.se is None:
            raise invalid_field("OLS fit")
        b, se, df = fit.absolute.value, fit.se, float(fit.meta.get("df", 0))
    else:
        if fit.cluster is not None or not np.all(fit.weights == 1) or fit.df <= 1:
            raise invalid_field("OLS")
        b, df = float(fit.coef[-1]), fit.df
        a = fit.bread
        se = sqrt(a[-1, -1] * (fit.resid @ fit.resid) / df)
        if benchmark is not None:
            if benchmark not in fit.retained_names[:-1] or not k:
                raise invalid_field("benchmark")
            j = fit.retained_names.index(benchmark)
            rd = a[j, -1] ** 2 / (a[j, j] * a[-1, -1])
            fy = fit.coef[j] ** 2 / (a[j, j] * (fit.resid @ fit.resid)) if se else 0
            rows = [_bound(i, rd, fy, b, se, df) for i in k] if se else []
    if not (isfinite(b) and isfinite(se) and isfinite(df) and se > 0 and df > 1):
        raise invalid_field("estimate, se, df")
    f = abs(b / se) / sqrt(df)
    crit = t.ppf(0.975, df - 1) / sqrt(df - 1)
    rv = _rv(f)
    alpha = _rv(max(0, f - crit)) if f * crit <= 1 + crit**2 else (f * f - crit**2) / (1 + f * f)
    msg = tr("sens.rv", rv=rv)
    if rows:
        msg += " " + tr("sens.bound", name=benchmark, k=k[-1], value=rows[-1]["adjusted_estimate"])
    return OvbResult(b, se, rv, alpha, f * f / (1 + f * f), pd.DataFrame(rows), msg)
