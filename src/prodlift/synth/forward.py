"""Forward selection with spatial randomization inference."""

import numpy as np
import pandas as pd

from ..core._panel import PanelArrays
from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified, invalid_field
from ..core.i18n import tr
from ..core.registry import method
from ._fit import Float, Mask

_ASSUMPTIONS = ("forward.parallel", "forward.exchangeable")


def _select(y: Float, i: int, pre: Mask, weights: Float) -> tuple[list[int], list[float], Float]:
    w = weights[pre]
    means = np.average(y[:, pre], axis=1, weights=w)
    x = (y[:, pre] - means[:, None]) * np.sqrt(w)
    residual = x[i].copy()
    total = residual @ residual
    x[i] = 0
    norms = np.linalg.norm(x, axis=1)
    x /= np.where(norms > 0, norms, 1)[:, None]
    selected: list[int] = []
    r2: list[float] = []
    for _ in range(min(len(y) - 1, len(w) - 1)):
        # Partial out prior choices. Squared projection gives the exact RSS reduction.
        ss = np.einsum("ij,ij->i", x, x)
        projection = x @ residual
        gain = np.divide(projection**2, ss, out=np.zeros_like(ss), where=ss > 1e-24)
        # In the last dimension every independent candidate interpolates.
        j = int((ss > 1e-24).argmax() if len(selected) == len(w) - 2 else gain.argmax())
        if gain[j] <= np.finfo(float).eps * total:
            break
        selected.append(j)
        q = x[j] / np.sqrt(ss[j])
        residual -= (q @ residual) * q
        x -= np.outer(x @ q, q)
        x[j] = 0
        r2.append(float(1 - residual @ residual / total))
    centered = y[selected] - means[selected, None]
    scale = np.sqrt(w)
    beta = np.linalg.lstsq(
        centered[:, pre].T * scale[:, None], (y[i, pre] - means[i]) * scale, rcond=None
    )[0]
    return selected, r2, means[i] + beta @ centered


def _placebos(
    y: Float, weights: Float, i: int, pre: Mask, post: Mask, pred: Float
) -> tuple[Float, float]:
    n = len(y)
    scores = np.empty(n)
    for j in range(n):
        estimated = pred if j == i else _select(y, j, pre, weights[j])[2]
        scores[j] = np.average(y[j, post] - estimated[post], weights=weights[j, post])
    magnitude = np.abs(scores)
    p = float(
        np.mean(
            (magnitude >= magnitude[i]) | np.isclose(magnitude, magnitude[i], rtol=1e-12, atol=0)
        )
    )
    return scores, p


def _design(a: PanelArrays) -> tuple[int, Mask, Mask]:
    if not np.isfinite(a.Y).all() or not np.isfinite(a.D).all():
        raise DataProblem(tr("sc.balance"))
    targets = np.flatnonzero(a.D.any(axis=1))
    n = len(a.Y)
    if len(targets) != 1 or n < 2 or (np.diff(a.D, axis=1) < 0).any():
        raise NotIdentified(tr("sc.design"))
    i = int(targets[0])
    pre = a.D[i] == 0
    post = ~pre & ~a.launch[i]
    if pre.sum() < 2 or not post.any():
        raise NotIdentified(tr("forward.periods"))
    return i, pre, post


@method(
    id="synth.forward",
    needs=Panel,
    inference="placebo",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1287/mksc.2022.0212",),
    tier="validated",
    coverage=("test_forward.py::test_forward_null",),
)
def forward(panel: Panel, *, level: float = 0.95, seed: int = 0) -> Effect:
    """Select the largest positive pre-launch R² gain at each step.

    Fit an intercept and unrestricted slopes using each candidate target's
    cell weights. ATT is the weighted post-launch mean prediction error.
    Requires unaffected donors and stable parallel movement with the selected
    controls. Under exchangeable assignments and the sharp null, rank absolute
    ATT across all assignments, repeating selection each time. No CI is inferred.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1]*3+[2]*3,t=[1,2,3]*2,y=[1,2,5,1,2,3],g=[3]*3+[0]*3))
    >>> round(forward(Panel(df,"i","t","y",cohort="g")).absolute.value, 6)
    2.0
    """
    if not 0 < level < 1:
        raise invalid_field("level")
    a = panel.arrays()
    n = len(a.Y)
    i, pre, post = _design(a)
    selected, r2, pred = _select(a.Y, i, pre, a.weights[i])
    gap = a.Y[i] - pred
    scores, p = _placebos(a.Y, a.weights, i, pre, post, pred)
    checks = _placebo_checks(n)
    path = pd.DataFrame(
        {
            "time": panel.data[panel.time].drop_duplicates().sort_values().to_numpy(),
            "observed": a.Y[i],
            "counterfactual": pred,
            "gap": gap,
            "pre": pre,
            "post": post,
            "launch": a.launch[i],
        }
    )
    return Effect(
        "synth.forward",
        panel.outcome,
        "ATT",
        Interval(float(scores[i]), np.nan, np.nan),
        observed=float(np.average(a.Y[i, post], weights=a.weights[i, post])),
        counterfactual=float(np.average(pred[post], weights=a.weights[i, post])),
        p_value=p,
        level=level,
        inference="placebo",
        checks=checks,
        claim=decide_claim("synth.forward", "single_event", checks),
        assumptions=_ASSUMPTIONS,
        n={"treated": 1, "donors": n - 1, "pre": int(pre.sum()), "post": int(post.sum())},
        tables={
            "selection": pd.DataFrame(
                {"step": np.arange(1, len(selected) + 1), "unit": a.units[selected], "r2": r2}
            ),
            "path": path,
            "placebos": pd.DataFrame(
                {"unit": a.units, "att": scores, "treated": np.arange(n) == i}
            ),
        },
        meta={"min_p_value": 1 / n},
    )


def _placebo_checks(n: int) -> tuple[Check, ...]:
    checks: tuple[Check, ...] = (
        Check("sc.placebo", "pass", statistic=1 / n, params={"summary": True}),
    )
    if n <= 20:
        checks += (Check("sc.coarse", "warn", params={"summary": True}),)
    return checks
