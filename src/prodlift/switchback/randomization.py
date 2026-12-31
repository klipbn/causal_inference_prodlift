"""Conditional switchback randomization tests."""

from dataclasses import replace
from typing import Literal

import numpy as np

from ..core.checks import Check, power_check
from ..core.contracts import Panel
from ..core.errors import DataProblem
from ..core.i18n import tr
from ..core.registry import method
from .design import Float, SwitchbackDesign
from .effect import _markets


def _draw(z: Float, balanced: bool, n: int, rng: np.random.Generator) -> Float:
    """Redraw free blocks, conditioning on fixed blocks and realized totals."""
    shape = (n, *z.shape)
    if balanced:
        # Conditioning on the realized majority also works for odd block counts.
        return rng.permuted(np.broadcast_to(z, shape), axis=2)
    return rng.integers(2, size=shape).astype(float)


def _focal(
    y: Float, z: Float, starts: tuple[int, ...], m: int, effect: bool
) -> tuple[Float, Float]:
    # Equal numbers of blocks per section keep balanced permutations exchangeable.
    ends = (*starts, y.shape[1])
    width = next(
        (
            w
            for w in range(1, len(ends))
            if all(ends[i + w] - ends[i] > m for i in range(len(ends) - w))
        ),
        len(starts),
    )
    if effect:
        indices = list(range(0, len(ends) - width, width))
        labels = z[:, indices]
        scores = np.zeros_like(labels)
        for j, i in enumerate(indices):
            stable = (z[:, i : i + width] == labels[:, [j]]).all(axis=1)
            scores[stable, j] = y[stable, ends[i] + m : ends[i + width]].mean(axis=1)
            labels[~stable, j] = np.nan
        return labels, scores
    # Hold the next section fixed. Concentrate power at the first excluded lag.
    indices = list(range(0, len(starts) - width, width + 1))
    scores = z[:, indices].copy()
    for j, i in enumerate(indices):
        t = ends[i + 1] + m
        scores[:, j] = y[:, t]
        if ends[i + 1 + width] > t + 1:
            scores[:, j] -= y[:, t + 1 : ends[i + 1 + width]].mean(axis=1)
    return z[:, indices], scores


def _conditional(
    labels: Float, scores: Float, balanced: bool, draws: int, rng: np.random.Generator, center: bool
) -> tuple[float, float | None]:
    if not center and len(labels) == 1 and 2**labels.size <= min(draws, 4096):
        # A Monte Carlo tail can cross alpha even when no exact tail can.
        row = labels[0]
        bits = np.arange(2**row.size)[:, None] >> np.arange(row.size)
        assignments = bits & 1
        if balanced:
            assignments = assignments[assignments.sum(axis=1) == row.sum()]
        exact = ((2 * assignments - 1) * scores).sum(axis=1)
        actual = ((2 * row - 1) * scores[0]).sum()
        # A feasible complement always ties in a two-sided test.
        ties = 1 + int(row.size > 0 and (not balanced or 2 * row.sum() == row.size))
        return float(np.mean(abs(exact) >= abs(actual))), ties / len(exact)
    observed = 0.0
    simulated = np.zeros(draws)
    for row, values in zip(labels, scores, strict=True):
        keep = np.isfinite(row)
        if not keep.any():
            continue
        x = values[keep]
        if center and len(x) > 1:
            x = x - x.mean()
        z = row[keep][None, :]
        observed += float(((2 * z - 1) * x).sum())
        simulated += ((2 * _draw(z, balanced, draws, rng)[:, 0] - 1) * x).sum(axis=1)
    return float((1 + np.count_nonzero(abs(simulated) >= abs(observed))) / (draws + 1)), None


def _anticipation(
    y: Float,
    z: Float,
    starts: tuple[int, ...],
    balanced: bool,
    draws: int,
    rng: np.random.Generator,
) -> float:
    # Independent markets have their own jointly imputable prefixes. Include
    # the outcome just before the first differing block, never a later one.
    lead = z[:, 1:]
    alt = _draw(lead, balanced, draws, rng)
    same = alt == lead
    common = np.ones_like(same)
    common[:, :, 1:] = np.logical_and.accumulate(same[:, :, :-1], axis=2)
    x = y[:, np.array(starts[1:]) - 1] - y[:, [0]]
    values = common * x
    obs = (values * (2 * lead - 1)).sum(axis=(1, 2))
    sim = (values * (2 * alt - 1)).sum(axis=(1, 2))
    # Pairwise comparisons require the factor two (Liu & Zhong, §4).
    return min(1.0, float(2 * (1 + np.count_nonzero(abs(sim) >= abs(obs))) / (draws + 1)))


def _inputs(
    panel: Panel, design: SwitchbackDesign, carryover: int, lang: str | None
) -> tuple[Float, Float]:
    a = panel.arrays()
    offset = len(a.periods) - design.schedule.shape[1]
    if offset > 0 and not a.D[:, :offset].any():
        a = replace(
            a,
            Y=a.Y[:, offset:],
            D=a.D[:, offset:],
            weights=a.weights[:, offset:],
            periods=a.periods[offset:],
        )
    starts = design.starts
    if (
        len(starts) != design.n_blocks
        or len(starts) < 2
        or starts[0] != 0
        or min(np.diff((*starts, len(a.periods)))) <= 0
        or carryover >= len(a.periods)
    ):
        raise DataProblem(tr("switchback.test_input", lang))
    balanced = design.assignment == "balanced"
    y, d, _ = _markets(a, starts, balanced)
    if not np.array_equal(design.schedule, d):
        raise DataProblem(tr("switchback.test_input", lang))
    return y, d[:, starts]


@method(
    id="switchback.randomization_test",
    needs=Panel,
    kind="diagnostic",
    designs=("random",),
    assumptions=("known assignment", "independent markets"),
    references=("arXiv:2602.23257",),
    tier="experimental",
    coverage=("test_switchback_randomization.py::test_switchback_randomization",),
)
def randomization_test(
    panel: Panel,
    design: SwitchbackDesign,
    carryover: int = 0,
    draws: int = 2000,
    *,
    null: Literal["effect", "carryover", "anticipation"] = "effect",
    seed: int = 0,
    lang: str | None = None,
) -> Check:
    """Test a sharp null by conditional randomization (Liu & Zhong, §§3–4).

    The default tests no total effect under bounded carryover and no
    anticipation. Carryover tests lag m+1 under no anticipation, contrasting
    the first eligible outcome with later outcomes when available. Anticipation
    tests future influence allowing arbitrary past effects. Markets must be
    independent. The schedule may follow an untreated baseline in panel.
    Check.statistic is a two-sided p-value. Single-market carryover
    enumerates all binary vectors when they fit in min(draws, 4096),
    retaining the realized count for balanced designs. Otherwise use
    Monte Carlo with the observed draw included. With six free blocks
    in a balanced market even the smallest exact tail exceeds 5%.
    For exact tests params["min_p"] gives the design lower bound on p.
    If it exceeds alpha, conditional power is zero for every alternative.
    Nonrejection does not establish power.

    Examples
    --------
    >>> import pandas as pd
    >>> from prodlift import Panel, switchback
    >>> plan = switchback.design(12, 1, 0)
    >>> df = pd.DataFrame(dict(i=0, t=range(12), d=plan.schedule[0], y=1.0))
    >>> switchback.randomization_test(Panel(df,"i","t","y",treated="d"),plan).statistic
    1.0
    """
    _validate_test(panel, design, null, carryover, draws, seed, lang)
    y, z = _inputs(panel, design, carryover, lang)
    starts = design.starts
    balanced = design.assignment == "balanced"
    rng = np.random.default_rng(seed)
    min_p = None
    if null == "anticipation":
        p = _anticipation(y, z, starts, balanced, draws, rng)
    else:
        labels, scores = _focal(y, z, starts, carryover, null == "effect")
        p, min_p = _conditional(labels, scores, balanced, draws, rng, center=null == "effect")
    return power_check(
        "switchback.test_" + null,
        violated=p <= 0.05,
        power=0.0 if min_p is not None and min_p > 0.05 else None,
        critical=null != "effect",
        statistic=p,
        threshold=0.05,
        params={"p_value": p, "carryover": carryover, "min_p": min_p},
    )


def _validate_test(
    panel: Panel,
    design: SwitchbackDesign,
    null: str,
    carryover: int,
    draws: int,
    seed: int,
    lang: str | None,
) -> None:
    if (
        not isinstance(panel, Panel)
        or not isinstance(design, SwitchbackDesign)
        or null not in ("effect", "carryover", "anticipation")
        or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer))
            for v in (carryover, draws, seed)
        )
        or carryover < 0
        or draws < 1
        or seed < 0
        or design.assignment not in ("random", "balanced")
    ):
        raise DataProblem(tr("switchback.test_input", lang))
