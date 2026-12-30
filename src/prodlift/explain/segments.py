"""Permutation screening for disjoint slices."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from ._common import Contributions, Keys, frame, keys, result


@method(
    id="explain.segments",
    needs=pd.DataFrame,
    kind="diagnostic",
    estimands=("change",),
    assumptions=("exchangeable rows under the null",),
    references=("https://github.com/transferwise/wise-pizza",),
    tier="validated",
    golden=(),
    coverage=("test_explain.py::test_detection",),
)
def segments(
    before: pd.DataFrame,
    after: pd.DataFrame,
    by: Keys,
    metric: str,
    *,
    seed: int = 0,
    permutations: int = 199,
    alpha: float = 0.025,
) -> Contributions:
    """Search for disjoint contributions to a change in the overall mean.

    Under the null, rows must be exchangeable between periods. Screen
    single levels and pairs by absolute contribution divided by the square
    root of pooled count. Greedily maximize summed scores minus a penalty
    per slice equal to the permutation maximum threshold. Only discoveries
    are listed. Total includes unselected rows.

    Examples
    --------
    >>> d=pd.DataFrame(dict(g=[0,1],x=[1,2]))
    >>> segments(d,d,"g","x").table.empty
    True
    """
    if not 0 < alpha < 1 or permutations < 1:
        raise DataProblem(tr("explain.permutation"))
    groups = keys(by)
    data = pd.concat([frame(d, groups, [metric]) for d in (before, after)], ignore_index=True)
    n = len(data)
    values = data[metric].to_numpy()
    weights = np.repeat([-1 / len(before), 1 / len(after)], [len(before), len(after)])
    rng = np.random.default_rng(seed)
    shuffled = rng.permuted(np.broadcast_to(weights, (permutations, n)), axis=1)
    changes = np.vstack([weights, shuffled]) * values
    maxima = np.zeros(permutations)
    candidates = []
    for size in (1, 2):
        for cols in combinations(groups, size):
            for rows in data.groupby(list(cols), observed=True, sort=False).indices.values():
                if len(rows) == n:
                    continue
                delta = changes[:, rows].sum(axis=1)
                scores = np.abs(delta) / np.sqrt(len(rows))
                np.maximum(maxima, scores[1:], out=maxima)
                name = ", ".join(f"{k}={data[k].iat[rows[0]]}" for k in cols)
                candidates.append((scores[0], name, delta[0], rows))
    used = np.zeros(n, dtype=bool)
    labels = []
    parts = []
    for score, name, value, rows in sorted(candidates, key=lambda c: -c[0]):
        if (1 + np.count_nonzero(maxima >= score)) / (permutations + 1) > alpha:
            break
        if not used[rows].any():
            labels.append(name)
            parts.append(value)
            used[rows] = True
    return result(labels, parts, changes[0].sum(), "segment")
