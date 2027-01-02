"""Shared inputs and reporting for accounting decompositions."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..core.errors import DataProblem, MissingExtra
from ..core.i18n import _localized, tr

Keys = str | Sequence[str]


@dataclass(frozen=True)
class Contributions:
    """Signed contributions indexed by component and overall observed change.

    For segment searches only selected components are listed.

    Examples
    --------
    >>> Contributions(pd.DataFrame({"contribution":[1.]}),1.).claim
    'accounting'
    """

    table: pd.DataFrame
    total: float
    meta: dict[str, str] = field(default_factory=dict)
    claim: ClassVar[str] = "accounting"

    def summary(self, lang: str | None = None) -> str:
        """Report the observed change and listed contributions."""
        lines = [tr("explain.total", lang, total=self.total)]
        for key, value in self.table.contribution.items():
            name = tr(f"explain.{key}", lang) if self.table.index.name == "component" else key
            lines.append(f"{name} {_localized(value, '+.6g', lang)}")
        return "\n".join(lines) if len(lines) > 1 else lines[0] + "\n" + tr("explain.none", lang)

    def plot(self) -> Any:
        """Draw signed horizontal bars on a Matplotlib axis."""
        try:
            plt = import_module("matplotlib.pyplot")
        except ImportError as exc:
            raise MissingExtra(tr("plot.missing")) from exc
        _, ax = plt.subplots()
        ax.barh(self.table.index.astype(str), self.table.contribution)
        ax.set_title(tr("explain.total", total=self.total))
        return ax


def result(
    names: Sequence[str], values: Sequence[float], total: float, index: str = "factor"
) -> Contributions:
    if not np.isfinite(total) or not np.isfinite(values).all():
        raise DataProblem(tr("explain.invalid"))
    return Contributions(
        pd.DataFrame({"contribution": values}, index=pd.Index(names, name=index)), float(total)
    )


def keys(by: Keys) -> list[str]:
    names = [by] if isinstance(by, str) else list(by)
    if not names or len(set(names)) != len(names):
        raise DataProblem(tr("explain.invalid"))
    return names


def frame(data: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    names = keys(by + cols)
    if data.empty or not data.columns.is_unique or not set(names) <= set(data.columns):
        raise DataProblem(tr("explain.invalid"))
    out = data[names].copy()
    try:
        out[cols] = out[cols].astype(float)
    except (TypeError, ValueError) as exc:
        raise DataProblem(tr("explain.invalid")) from exc
    if out.isna().any().any() or not np.isfinite(out[cols]).all().all():
        raise DataProblem(tr("explain.invalid"))
    return out


def indexed(data: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    out = frame(data, by, cols)
    if not by:
        return out.reset_index(drop=True)
    if out.duplicated(by).any():
        raise DataProblem(tr("explain.unique"))
    return out.set_index(by)
