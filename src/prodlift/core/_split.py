"""Shared assignment diagnostic for experiments and planning."""

import math

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from ._tables import invalid
from .aggregates import Aggregates
from .checks import Check
from .contracts import Trial
from .errors import NotIdentified
from .i18n import tr


def market_rows(trial: Trial) -> bool:
    """Recognize paired advertiser ledgers, where row counts are not traffic."""
    return isinstance(trial.data, pd.DataFrame) and {
        "advertiser",
        "budget",
        "traffic",
        "allocation",
    } <= set(trial.data)


class InsufficientClusters(NotIdentified):
    """A requested contrast lacks enough independent assignments."""

    def __init__(self, reason: str) -> None:
        self.check = Check("study." + reason, "fail", critical=True)
        super().__init__(tr(self.check.id))


def cluster_issue(trial: Trial, rows: pd.DataFrame, *, ratio: bool) -> str | None:
    """Check replication in the selected arms before computing uncertainty."""
    if not trial.cluster:
        return None
    counts = rows.groupby(trial.variant, observed=True)[trial.cluster].nunique()
    if counts.min() < 2:
        return "cluster_replication"
    if ratio and counts.sum() < 30:
        return "cluster_ratio"
    return None


def split_check(trial: Trial, alpha: float = 0.05) -> Check:
    """Count independent assignments and compare with planned probabilities."""
    v = trial.variant
    if isinstance(trial.data, Aggregates):
        counts = trial.data.table.groupby(v, observed=True)["n"].sum()
    else:
        rows = trial.rows()
        if trial.cluster:
            if rows.groupby(trial.cluster, observed=True)[v].nunique().max() > 1:
                raise invalid("cluster")
            rows = rows.drop_duplicates(trial.cluster)
        counts = rows.groupby(v, observed=True).size()
    split = trial.expected_split
    if split is None:
        split = {label: 1 / len(counts) for label in counts.index}
    if (
        not 0 < alpha < 1
        or len(split) < 2
        or trial.control not in split
        or not set(counts.index) <= set(split)
        or not all(p > 0 for p in split.values())
        or not math.isclose(sum(split.values()), 1.0)
    ):
        raise invalid("expected_split, alpha")
    observed = counts.reindex(list(split), fill_value=0).to_numpy(dtype=float)
    expected = np.array(list(split.values())) * observed.sum()
    p = float(chisquare(observed, expected).pvalue)
    return Check("design.srm", "fail" if p < alpha else "pass", True, p, alpha)
