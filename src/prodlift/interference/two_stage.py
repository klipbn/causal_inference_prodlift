"""Randomized cluster saturation experiments."""

import numpy as np
import pandas as pd

from ..core.contracts import CrossSection
from ..core.effect import EffectTable
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from .exposure import STAGES, _data, _effect

NAMES = ("direct", "indirect", "total", "overall")


@method(
    id="interference.two_stage",
    needs=CrossSection,
    estimands=NAMES,
    designs=("random",),
    assumptions=STAGES,
    references=("doi:10.1198/016214508000000292",),
    tier="validated",
    coverage=("test_interference.py::test_two_stage",),
)
def two_stage(cs: CrossSection, saturation: str, *, level: float = 0.95) -> EffectTable:
    """Estimate equally weighted cluster contrasts following Hudgens and Halloran.

    Randomize clusters between two fixed treatment fractions (column saturation),
    then randomize within each cluster. Assume no between-cluster spillovers.
    Return the paired direct effect at high saturation, indirect effect among
    controls, total (high treated versus low controls) and overall policy effect.
    Independent cluster means use Welch intervals.

    Examples
    --------
    >>> df = pd.DataFrame(dict(g=np.repeat(range(6),2), s=[0]*6+[.5]*6,
    ...                        z=[0]*6+[0,1]*3,y=[1,1,2,2,3,3,2,4,3,5,4,6]))
    >>> cs = CrossSection(df,"y","z",cluster="g")
    >>> [e.absolute.value for e in two_stage(cs,"s")]
    [2.0, 1.0, 3.0, 2.0]
    """
    z, y = _data(cs, level)
    if not cs.cluster or saturation not in cs.data:
        raise DataProblem(tr("interference.saturation"))
    g, labels = pd.factorize(cs.data[cs.cluster])
    s = pd.to_numeric(cs.data[saturation], errors="coerce").to_numpy(dtype=float)
    size = np.bincount(g)
    treated = np.bincount(g, weights=z)
    rates = treated / size
    if not np.allclose(rates[g], s, rtol=0, atol=1e-12):
        raise DataProblem(tr("interference.saturation"))
    high = rates == np.max(rates)
    if len(np.unique(rates)) != 2 or np.max(rates) >= 1 or min(high.sum(), (~high).sum()) < 2:
        raise NotIdentified(tr("interference.saturation"))
    controls = np.bincount(g, weights=y * (1 - z)) / (size - treated)
    active = np.bincount(g, weights=y * z, minlength=len(labels))[high] / treated[high]
    overall = np.bincount(g, weights=y) / size
    pairs = [
        (active - controls[high], None),
        (controls[high], controls[~high]),
        (active, controls[~high]),
        (overall[high], overall[~high]),
    ]
    effects = []
    for i, (a, b) in enumerate(pairs):
        value = a.mean()
        var = a.var(ddof=1) / len(a)
        df = len(a) - 1
        if b is not None:
            value -= b.mean()
            other = b.var(ddof=1) / len(b)
            if var + other:
                df = (var + other) ** 2 / (var**2 / df + other**2 / (len(b) - 1))
            var += other
        effects.append(_effect(cs, NAMES[i], value, var, df, level, STAGES, i))
    return EffectTable(effects)
