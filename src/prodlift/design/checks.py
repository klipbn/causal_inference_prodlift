"""Randomization diagnostics."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from ..core._split import split_check
from ..core._tables import invalid
from ..core.checks import Check
from ..core.contracts import Quantile, Trial
from ..core.registry import method
from .power import scores


@method(
    id="design.srm",
    needs=Trial,
    kind="diagnostic",
    coverage=("test_design.py::test_diagnostics",),
    tier="certified",
    golden=("experiments.srm_50000_vs_50700",),
    references=("doi:10.1145/3292500.3330722",),
    assumptions=("independent_units",),
)
def srm(trial: Trial, *, alpha: float = 0.05) -> Check:
    """Pearson test of independent counts against expected_split or equal shares.

    The statistic is the upper-tail p-value. Use sufficiently large expected counts.

    Examples
    --------
    >>> from prodlift import Mean
    >>> d = pd.DataFrame(dict(v=[0,1]*10,y=range(20)))
    >>> srm(Trial(d,"v",0,(Mean("m","y"),))).status
    'pass'
    """
    return split_check(trial, alpha)


@method(
    id="design.aa",
    needs=Trial,
    kind="diagnostic",
    coverage=("test_design.py::test_diagnostics",),
    tier="validated",
    references=(
        "https://www.microsoft.com/en-us/research/publication/controlled-experiments-on-the-web-survey-and-practical-guide/",
    ),
    assumptions=("random_assignment",),
)
def aa(trial: Trial, draws: int = 1000, *, seed: int = 0) -> Check:
    """Audit independent-unit SEs by balanced random splits of exchangeable history.

    Randomize whole clusters when present. Compare mean or linearized ratio
    contrasts to 1.96 pooled standard errors. Flag null rejection rates above
    10% at nominal 5%. Constant scores carry no information.

    Examples
    --------
    >>> from prodlift import Mean
    >>> d = pd.DataFrame(dict(v=[0,1]*50,y=range(100)))
    >>> aa(Trial(d,"v",0,(Mean("m","y"),))).status
    'pass'
    """
    rows = trial.rows("aa")
    if draws < 1 or any(isinstance(m, Quantile) for m in trial.metrics):
        raise invalid("draws, Mean/Ratio")
    groups = pd.factorize(rows[trial.cluster])[0] if trial.cluster else np.arange(len(rows))
    k = len(np.unique(groups))
    if k < 4:
        raise invalid("aa")
    names = [m.name for m in trial.metrics]
    x = np.column_stack([scores(m, trial) for m in trial.metrics if not isinstance(m, Quantile)])
    x -= x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise invalid("aa (SD)")
    totals = np.zeros((k, len(names)))
    np.add.at(totals, groups, x)
    sizes = np.bincount(groups)
    hits = np.zeros(len(names))
    rng = np.random.default_rng(seed)
    critical = ndtri(0.975)
    for _ in range(draws):
        a = rng.permutation(k)[: k // 2]
        n = sizes[a].sum()
        factor = 1 / n + 1 / (len(rows) - n)
        hits += np.abs(totals[a].sum(axis=0)) * np.sqrt(factor) > critical * sd
    rates = dict(zip(names, (hits / draws).tolist(), strict=True))
    failed = [name for name, rate in rates.items() if rate > 0.1]
    return Check(
        "design.aa",
        "fail" if failed else "pass",
        False,
        max(rates.values()),
        0.1,
        {"failed": failed, "rates": rates},
    )
