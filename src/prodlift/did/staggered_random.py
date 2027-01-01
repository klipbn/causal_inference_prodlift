"""Design-based adjustment for randomized adoption dates."""

import numpy as np
from scipy.stats import t as student

from ..core._panel import Float, PanelArrays, random_waves
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method

_ASSUMPTIONS = ("random_assignment", "no_anticipation", "did.random_timing")


def _adjust(a: PanelArrays) -> tuple[float, float, float, int, int]:
    onset = np.where(a.D.any(axis=1), a.D.argmax(axis=1), len(a.periods))
    dates, groups, sizes = np.unique(onset, return_inverse=True, return_counts=True)
    end = int(dates[-1])
    # The last wave supplies the reference trajectory until it adopts.
    total = int(sizes @ (end - dates))
    target: Float = np.zeros(len(onset))
    # Limit nuisance dimension for small cohorts with long histories.
    history = np.minimum(dates[:-1], np.sqrt(sizes[:-1]).astype(int))
    offsets = np.r_[0, history.cumsum()]
    contrasts: Float = np.zeros((len(onset), offsets[-1]))
    for j, start in enumerate(dates[:-1]):
        group = groups == j
        target[group] = sizes[j] * a.Y[group, start:end].sum(axis=1) / total
        window = slice(start - history[j], start)
        cols = slice(offsets[j], offsets[j + 1])
        contrasts[group, cols] = a.Y[group, window]
        last = groups == len(dates) - 1
        contrasts[last, cols] = -a.Y[last, window]
        target[last] -= sizes[j] * a.Y[last, start:end].sum(axis=1) / total
    # Stacking centered rows scaled by 1/sqrt(n_g*(n_g-1)) gives
    # sum_g S_g/n_g as the Gram matrix, including shared reference terms.
    rows = np.column_stack((target, contrasts))
    means = np.array([rows[groups == j].mean(axis=0) for j in range(len(dates))])
    scale = np.sqrt(sizes * (sizes - 1))[groups]
    residual = (rows - means[groups]) / scale[:, None]
    inverse = np.linalg.pinv(residual[:, 1:])
    weights = np.r_[1.0, -inverse @ residual[:, 0]]
    gaps = means.sum(axis=0)
    # The fitted adjustment shifts each unit's weight and shrinks its residual.
    share = 1 / sizes[groups]
    pull = share - (gaps[1:] @ inverse) / scale
    free = 1 - share - np.einsum("ij,ji->i", residual[:, 1:], inverse)
    error = pull * scale * (residual @ weights)
    use = free > 1e-9
    return (
        float(gaps @ weights),
        float(np.sqrt(np.sum(error[use] ** 2 / free[use]))),
        float(means[:-1, 0].sum()),
        end,
        len(onset) - len(dates) - int(np.linalg.matrix_rank(residual[:, 1:])),
    )


@method(
    id="did.staggered_random",
    needs=Panel,
    tier="validated",
    coverage=(
        "test_staggered_random.py::test_random_rollout",
        "test_staggered_random.py::test_short_waves",
    ),
    estimands=("ATT",),
    designs=("random",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:2102.01291",),
    inference="neyman",
)
def staggered_random(panel: Panel, *, level: float = 0.95, seed: int = 0) -> Effect:
    """Estimate the treated-cell mean effect under randomized rollout.

    Requires complete randomization of adoption dates across independent
    units, no anticipation and no spillovers. Only periods with untreated
    controls enter the target. Following Roth and Sant'Anna (arXiv:2102.01291),
    subtract beta'X from the raw contrast, where X compares each cohort's
    recent pre-period means with the last cohort (up to floor(sqrt(n_g))
    periods). Minimize plug-in Neyman variance over these adjustments.
    That variance treats the fitted adjustment as known and is too small for
    short waves. The reported one corrects every unit for its leverage (HC2)
    and uses Student quantiles with the remaining degrees of freedom.

    Examples
    --------
    >>> from prodlift import sim
    >>> staggered_random(sim.panel(600,10,start=4).data).se > 0
    True
    """
    if not 0 < level < 1:
        raise DataProblem(tr("did.options"))
    a = panel.arrays()
    if not random_waves(a):
        raise NotIdentified(tr("did.waves"))
    value, se, observed, end, df = _adjust(a)
    half = student.ppf((1 + level) / 2, df) * se
    checks = panel.issues()
    name = "did.staggered_random"
    return Effect(
        name,
        panel.outcome,
        "ATT",
        Interval(value, value - half, value + half),
        se=se,
        p_value=float(2 * student.sf(abs(value / se), df)) if se else None,
        level=level,
        inference="neyman",
        observed=observed,
        counterfactual=observed - value,
        n={
            "units": len(a.units),
            "treated": int(a.D[:, :end].any(axis=1).sum()),
            "periods": end,
            "rows": len(a.units) * end,
        },
        checks=checks,
        claim=decide_claim(name, "random", checks),
        assumptions=_ASSUMPTIONS,
        meta={"fingerprint": panel.fingerprint(), "assignment": "random"},
    )
