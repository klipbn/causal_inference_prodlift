"""Synthetic control with a fixed predictor metric."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import invalid_field
from ..core.registry import method
from ._fit import Fit, prepare

_ASSUMPTIONS = ("sc.support", "sc.stability")


def _placebos(f: Fit) -> tuple[pd.DataFrame, float | None]:
    ids = f.arrays.units[np.r_[f.target, f.donors]]
    ratios = [f.ratio()]
    if len(f.donors) > 1:
        ratios.extend(f.placebo(j).ratio() for j in range(len(f.donors)))
    table = pd.DataFrame({"unit": ids[: len(ratios)], "rmspe_ratio": ratios})
    if len(ratios) == 1:
        return table, None
    return table, float(np.mean(np.asarray(ratios) >= ratios[0] - 1e-9))


def _effect(panel: Panel, f: Fit, hull: bool, level: float) -> Effect:
    a, i = f.arrays, f.target
    placebo, p = _placebos(f)
    path = pd.DataFrame(
        {
            "time": panel.data[panel.time].drop_duplicates().sort_values().to_numpy(),
            "observed": a.Y[i],
            "counterfactual": f.counterfactual,
            "gap": f.gap,
            "pre": f.pre,
            "post": f.post,
            "launch": a.launch[i],
        }
    )
    weights = pd.DataFrame({"unit": a.units[f.donors], "weight": f.weights})
    checks = (
        Check("sc.hull", "pass" if hull else "warn", params={"inside": int(hull)}),
        Check("sc.pre_rmspe", "pass", statistic=f.rmspe(f.pre)),
        Check("sc.effective_donors", "pass", statistic=float(1 / (f.weights @ f.weights))),
        Check("sc.max_weight", "pass", statistic=float(np.max(f.weights))),
    )
    meta = {c.id.split(".")[1]: c.statistic for c in checks[1:]}
    meta.update(in_hull=hull, min_p_value=1 / len(placebo) if p is not None else None)
    return Effect(
        "synth.sc",
        panel.outcome,
        "ATT",
        Interval(f.mean(f.gap, f.post), np.nan, np.nan),
        observed=f.mean(a.Y[i], f.post),
        counterfactual=f.mean(f.counterfactual, f.post),
        level=level,
        p_value=p,
        inference="placebo" if p is not None else "none",
        claim=decide_claim("synth.sc", "single_event", checks),
        checks=checks,
        assumptions=_ASSUMPTIONS,
        n={
            "treated": 1,
            "donors": len(weights),
            "pre": int(f.pre.sum()),
            "post": int(f.post.sum()),
        },
        tables={"weights": weights, "path": path, "placebo": placebo},
        meta=meta,
    )


@method(
    id="synth.sc",
    needs=Panel,
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=_ASSUMPTIONS,
    references=("doi:10.1198/jasa.2009.ap08746", "doi:10.1257/jel.20191450"),
    tier="experimental",
    coverage=("test_sc_placebo.py::test_sc_null",),
    golden=("synth.sc_outcomes_only", "synth.basque_outcomes_only", "synth.placebo_in_space"),
)
def sc(
    panel: Panel,
    *,
    match: str = "outcomes",
    predictors: ArrayLike | pd.DataFrame | None = None,
    v: ArrayLike | None = None,
    inference: str = "placebo",
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Minimize squared pre-treatment distance over convex donor weights.

    Requires a balanced panel, one treated unit, unaffected donors and
    stable interpolation. Target cell weights weight history and post ATT.
    For predictors supply rows in Panel.arrays().units order or a DataFrame
    indexed by unit, and a fixed positive semidefinite V (or its diagonal).
    Only use pre-treatment information. Exhaustive spatial placebos give a
    rank p-value with at least two donors and no confidence bounds.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2], t=[1,2]*2, y=[1,3,1,1], g=[2,2,0,0]))
    >>> sc(Panel(df, "i", "t", "y", cohort="g")).absolute.value
    2.0
    """
    if not 0 < level < 1 or inference != "placebo":
        raise invalid_field("level / inference")
    f, hull = prepare(panel, match, predictors, v)
    return _effect(panel, f, hull, level)
