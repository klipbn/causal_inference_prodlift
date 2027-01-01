"""Weak-identification robust fuzzy regression discontinuity."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect, Interval, decide_claim
from ..core.errors import DataProblem, NotIdentified
from ..core.i18n import tr
from ..core.registry import method
from ..stats._interval_set import _quadratic
from .sharp import Bandwidth, _fit, sharp

_ASSUMPTIONS = ("rdd.continuity", "rdd.monotone")


def _result(
    cs: CrossSection, reduced: Effect, jump: float, scores: np.ndarray, full: bool
) -> Effect:
    y = reduced.absolute.value
    assert reduced.influence is not None
    u = reduced.influence[:, 1]
    law = student(reduced.meta["df"]) if "df" in reduced.meta else norm
    z = law.isf((1 - reduced.level) / 2)
    variance = float(scores @ scores)
    f = jump**2 / variance if variance else (np.inf if jump else 0.0)
    parts = _quadratic(
        jump**2 - z * z * variance, 2 * (z * z * (u @ scores) - y * jump), y * y - z * z * (u @ u)
    ).parts
    if full:
        parts = ((reduced.absolute.low, reduced.absolute.high),)
    checks = list(cs.issues())
    if f < 10 or not jump:
        checks.insert(0, Check("iv.weak", "fail", True, f, 10, {"summary": True}))
    if len(parts) != 1:
        checks.append(Check("iv.disconnected", "fail", True, params={"summary": True}))
    lo, hi = parts[0] if len(parts) == 1 else (np.nan, np.nan)
    value = y / jump if jump else np.nan
    influence = (u - value * scores)[:, None] / jump if jump else None
    widths = reduced.tables["bandwidth"].loc[[1], ["h", "b"]]
    return Effect(
        "rdd.fuzzy",
        cs.outcome,
        "LATE",
        Interval(value, lo, hi),
        se=float(np.linalg.norm(influence)) if influence is not None and f >= 10 else None,
        p_value=reduced.p_value,
        level=reduced.level,
        n=reduced.n,
        inference=reduced.inference if full else "Anderson-Rubin " + reduced.inference,
        claim=decide_claim("rdd.fuzzy", "threshold", tuple(checks)),
        checks=tuple(checks),
        assumptions=reduced.assumptions + ("rdd.monotone",),
        influence=influence,
        tables={
            "anderson_rubin": pd.DataFrame(parts, columns=["low", "high"]),
            "bandwidth": widths,
        },
        meta={"ar": parts, "first_stage": jump, "first_stage_f": f, "reduced_form": y},
    )


@method(
    id="rdd.fuzzy",
    needs=CrossSection,
    estimands=("LATE",),
    designs=("threshold",),
    assumptions=_ASSUMPTIONS,
    references=("arXiv:1911.09511", "arXiv:2301.08958"),
    tier="validated",
    coverage=(
        "test_rdd_extensions.py::test_threshold_inference",
        "test_rdd_extensions.py::test_strong_fuzzy",
    ),
    inference="Anderson-Rubin",
)
def fuzzy(
    cs: CrossSection,
    *,
    h: Bandwidth | Literal["cer"] = "auto",
    b: Bandwidth = "auto",
    kernel: str = "triangular",
    p: int = 1,
    inference: str | None = None,
    level: float = 0.95,
    seed: int = 0,
) -> Effect:
    """Estimate the ratio of bias-corrected outcome and participation jumps.

    Notes
    -----
    Requires continuity, exclusion and monotone take-up at the cutoff.
    Following arXiv:2301.08958 invert tests of zero jump in Y - t D with
    common widths and joint scores. The full set is in tables["anderson_rubin"].
    Disconnected sets have NaN summary bounds. Zero take-up jump gives
    no point estimate. With full compliance use sharp inference directly.

    Examples
    --------
    >>> from prodlift import sim, rdd
    >>> rdd.fuzzy(sim.threshold(fuzzy=.2).data).estimand
    'LATE'
    """
    if not cs.treatment or not cs.data[cs.treatment].isin([0, 1]).all():
        raise DataProblem(tr("rdd.binary"))
    reduced = sharp(cs, h=h, b=b, kernel=kernel, p=p, inference=inference, level=level, seed=seed)
    if np.array_equal(cs.data[cs.treatment], cs.data[cs.running] >= cs.cutoff):
        assert reduced.influence is not None
        return _result(cs, reduced, 1.0, np.zeros(len(reduced.influence)), True)
    if reduced.inference in ("wild_cluster", "permutation"):
        raise NotIdentified(tr("rdd.groups"))
    widths = reduced.tables["bandwidth"].loc[1]
    d, scores, *_ = _fit(cs, widths.h, widths.b, p, kernel, reduced.inference, outcome=cs.treatment)
    return _result(cs, reduced, float(d[1]), scores[:, 1], False)
