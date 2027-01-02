"""Synthetic control with a fixed predictor metric."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ..core.checks import Check
from ..core.contracts import Panel
from ..core.effect import Effect, decide_claim
from ..core.errors import invalid_field
from ..core.registry import method
from ._fit import Fit, prepare
from ._inference import Result, infer

_ASSUMPTIONS = ("sc.support", "sc.stability")


def _effect(
    panel: Panel, result: Result, hull: bool, level: float, mode: str, bound: float
) -> Effect:
    f = result.model
    a, i = f.arrays, f.target
    path = _path(panel, f)
    weights = pd.DataFrame({"unit": a.units[f.donors], "weight": f.weights})
    checks: tuple[Check, ...] = (
        Check("sc.hull", "pass" if hull else "warn", params={"inside": int(hull)}),
        Check("sc.pre_rmspe", "pass", statistic=f.rmspe(f.pre)),
        Check("sc.effective_donors", "pass", statistic=float(1 / (f.weights @ f.weights))),
        Check("sc.max_weight", "pass", statistic=float(np.max(f.weights))),
    )
    meta = {c.id.split(".")[1]: c.statistic for c in checks[1:]}
    meta.update(in_hull=hull, min_p_value=result.minimum)
    if result.minimum is not None:
        checks += (
            Check(
                "sc." + mode,
                "pass",
                statistic=result.minimum,
                params={"summary": True, "bound": bound},
            ),
        )
        if result.minimum >= 0.05:
            checks += (Check("sc.coarse", "warn", params={"summary": True}),)
    else:
        checks += (Check("lr.none", "warn", params={"summary": True}),)
    if "placebo" in result.tables and mode == "placebo":
        ratios = result.tables["placebo"].rmspe_ratio
        if tied := int(np.isinf(ratios).sum()):
            params = {"summary": True, "units": len(ratios)}
            checks += (Check("sc.exact", "warn", statistic=tied, params=params),)
    return Effect(
        "synth.sc",
        panel.outcome,
        "ATT",
        result.interval,
        se=result.se,
        observed=f.mean(a.Y[i], f.post),
        counterfactual=f.mean(f.counterfactual, f.post),
        level=level,
        p_value=result.p,
        inference=mode if result.p is not None else "none",
        claim=decide_claim("synth.sc", "single_event", checks),
        checks=checks,
        assumptions=_ASSUMPTIONS,
        n={
            "treated": 1,
            "donors": len(weights),
            "pre": int(f.pre.sum()),
            "post": int(f.post.sum()),
        },
        tables={"weights": weights, "path": path, **result.tables},
        meta=meta,
    )


@method(
    id="synth.sc",
    needs=Panel,
    inference="placebo",
    estimands=("ATT",),
    designs=("single_event",),
    assumptions=_ASSUMPTIONS,
    references=(
        "doi:10.1198/jasa.2009.ap08746",
        "doi:10.1257/jel.20191450",
        "arXiv:1712.09089",
        "arXiv:1812.10820",
        "arXiv:2610.32383",
    ),
    tier="certified",
    coverage=(
        "test_sc_placebo.py::test_sc_null",
        "test_synth_inference.py::test_split_ar",
    ),
    golden=(
        "synth.sc_outcomes_only",
        "synth.basque_outcomes_only",
        "synth.placebo_in_space",
        "synth.conformal_moving_block",
    ),
)
def sc(
    panel: Panel,
    *,
    match: str = "outcomes",
    predictors: ArrayLike | pd.DataFrame | None = None,
    v: ArrayLike | None = None,
    inference: str = "placebo",
    ar_bound: float = 0.7,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Minimize squared pre-treatment distance over convex donor weights.

    Requires a balanced panel, one treated unit, unaffected donors and
    stable interpolation. Target cell weights weight history and post ATT.
    For predictors supply rows in Panel.arrays().units order or a DataFrame
    indexed by unit, and a fixed positive semidefinite V (or its diagonal).
    Only use pre-treatment information. If several weightings match the history
    equally well, the most even one is used. Exhaustive spatial placebos give a
    rank p-value with at least two donors and no confidence bounds. Units whose
    history is matched exactly tie with each other.

    With uniform target weights and outcome matching, placebo_time ranks
    absolute mean gaps from expanding histories under exchangeable launch dates.
    Conformal inversion assumes constant effects and cyclically invariant
    errors and reports the hull of accepted grid points with refined edges.
    The ttest uses three cross-fitted blocks under weak dependence.
    Time_split trains on the first half and extrapolates an affine gap
    from the second. It assumes conditionally Gaussian errors independent
    of training, with AR(1) persistence bounded by ar_bound (0 for iid).
    Positive bounds give conservative intervals. For corrected estimates
    the path includes the fitted bias correction.

    Examples
    --------
    >>> df = pd.DataFrame(dict(i=[1,1,2,2], t=[1,2]*2, y=[1,3,1,1], g=[2,2,0,0]))
    >>> sc(Panel(df, "i", "t", "y", cohort="g")).absolute.value
    2.0
    """
    if not 0 < level < 1:
        raise invalid_field("level / inference")
    f, hull = prepare(panel, match, predictors, v)
    return _effect(panel, infer(f, inference, level, ar_bound), hull, level, inference, ar_bound)


def _path(panel: Panel, f: Fit) -> pd.DataFrame:
    a, i = f.arrays, f.target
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
    return path
