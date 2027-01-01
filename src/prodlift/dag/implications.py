"""Observable conditional independences and Gaussian partial correlations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.special import stdtr

from ..core.checks import Check, power_check
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..stats.multiplicity import adjust
from .identify import path

if TYPE_CHECKING:
    from .graph import Graph


@dataclass(frozen=True)
class Independence:
    """The restriction a independent of b conditional on given."""

    a: str
    b: str
    given: tuple[str, ...] = ()

    def summary(self, lang: str | None = None) -> str:
        """Display the restriction in mathematical notation."""
        return f"{self.a} ⟂ {self.b}" + (" | " + ", ".join(self.given) if self.given else "")


def implications(g: Graph) -> tuple[Independence, ...]:
    result = []
    for a, b in combinations(sorted(g.observed), 2):
        if b in g._parents[a] or a in g._parents[b]:
            continue
        adj = g._moral({a, b})
        # Every minimal separator lies in the ancestral graph. Keep
        # one deterministic inclusion-minimal witness per observable pair.
        z = set(adj) - g.latent - {a, b}
        if path(adj, a, b, z):
            continue
        for v in sorted(z):
            if not path(adj, a, b, z - {v}):
                z.remove(v)
        result.append(Independence(a, b, tuple(sorted(z))))
    return tuple(result)


def _partial(item: Independence, data: pd.DataFrame) -> tuple[float, float]:
    cols = [item.a, item.b, *item.given]
    df = len(data) - len(item.given) - 2
    if df <= 0 or not data.columns.is_unique or not set(cols) <= set(data.columns):
        raise DataProblem(tr("dag.data", cols=", ".join(cols)))
    try:
        values = data[cols].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise DataProblem(tr("dag.data", cols=", ".join(cols))) from exc
    values = values - values.mean(axis=0)
    if not np.isfinite(values).all() or np.linalg.matrix_rank(values) < len(cols):
        raise DataProblem(tr("dag.data", cols=", ".join(cols)))
    xy = values[:, :2]
    if item.given:
        z = values[:, 2:]
        xy = xy - z @ np.linalg.lstsq(z, xy, rcond=None)[0]
    r = float(np.corrcoef(xy.T)[0, 1])
    t = abs(r) * np.sqrt(df / max(1 - r * r, np.finfo(float).eps))
    return r, float(2 * stdtr(df, -t))


def test_data(items: tuple[Independence, ...], data: pd.DataFrame) -> tuple[Check, ...]:
    """Use t = r sqrt((n-k-2)/(1-r²)) under the Gaussian null."""
    if not items:
        return ()
    stats = [_partial(item, data) for item in items]
    corrected = adjust([p for _, p in stats])
    return tuple(
        power_check(
            "dag.independence",
            violated=q <= 0.05,
            power=None,
            statistic=float(q),
            threshold=0.05,
            params={"restriction": item.summary(), "r": r, "p": p},
        )
        for item, (r, p), q in zip(items, stats, corrected, strict=True)
    )
