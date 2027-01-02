"""Independent historical calibration of delayed panel outcomes."""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd

from .checks import Check
from .effect import Interval, _rounded
from .errors import DataProblem, NotIdentified
from .i18n import tr


@dataclass(frozen=True)
class Maturity:
    """Horizon mean or second minus first arm in sorted order, with a 95% CI.

    The table is indexed by cohort (and variant for A/B). Age counts closed
    days, capped at H. Share is cumulative expected value divided by final
    value, undefined for zero totals. Ready dates use the first closed day
    reaching 95%. Negative events can make shares exceed one.
    """

    table: pd.DataFrame
    at_risk: pd.Series
    matured: Interval
    se: float
    checks: tuple[Check, ...]
    _lags: np.ndarray[Any, Any] | None = field(default=None, repr=False)

    @property
    def share(self) -> pd.Series:
        return self.table["share"]

    @property
    def ready_at(self) -> pd.Series:
        return self.table["ready_at"]

    def summary(self, lang: str | None = None) -> str:
        """Report the horizon estimate and any diagnostic warnings."""
        return "\n".join(
            [
                tr("maturity.result", lang, **_rounded(self.matured, lang)),
                *(x.text(lang) for x in self.checks),
            ]
        )


@dataclass(frozen=True)
class Adjustment:
    factor: np.ndarray[Any, Any]
    # Each row is a calibration cohort's contribution to d log(factor).
    sensitivity: np.ndarray[Any, Any]


def calibrated_hash(raw: str, adjustment: Adjustment | None) -> str:
    """Audit the actual calibration, including uncertainty, without future data."""
    if adjustment is None:
        return raw
    digest = sha256(raw.encode("utf-8"))
    digest.update(adjustment.factor.tobytes())
    digest.update(adjustment.sensitivity.tobytes())
    return digest.hexdigest()


def prepare(
    m: Maturity, times: pd.Index, correct: bool, cutoff: Any
) -> tuple[np.ndarray[Any, Any], Adjustment | None, Check]:
    if (
        not isinstance(m, Maturity)
        or isinstance(m.table.index, pd.MultiIndex)
        or not m.table.index.is_unique
    ):
        raise DataProblem(tr("delay.input"))
    age = m.table.age.reindex(times)
    h = len(m.at_risk)
    if age.isna().any() or not age.between(1, h).all():
        raise DataProblem(tr("delay.input"))
    young = age.to_numpy() < h
    count = int(young.sum())
    if young.all() and not correct:
        raise NotIdentified(tr("delay.short"))
    check = Check(
        "delay.count",
        "warn" if count else "pass",
        statistic=count,
        params={
            "count": 0 if correct else count,
            "corrected": count if correct else 0,
            "summary": True,
        },
    )
    if not correct or not count:
        return young, None, check
    # Freeze the training sample before the original panel, even for later windows.
    idx = m.table.index
    end = idx + (pd.Timedelta(days=h) if isinstance(idx, pd.DatetimeIndex) else h)
    use = (end <= cutoff) & (m.table.age.to_numpy() == h)
    n = int(use.sum())
    if n < 2 or m._lags is None:
        raise NotIdentified(tr("delay.short"))
    prefix = m._lags[use].cumsum(axis=1)
    total = prefix[:, -1:]
    partial = prefix[:, age.to_numpy(dtype=int) - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = total.sum() / partial.sum(axis=0)
        score = total / total.sum() - partial / partial.sum(axis=0)
    if not np.isfinite(factor).all() or (factor <= 0).any() or not np.isfinite(score).all():
        raise NotIdentified(tr("delay.short"))
    return young, Adjustment(factor, score * np.sqrt(n / (n - 1))), check
