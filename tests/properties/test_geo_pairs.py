import numpy as np
import pandas as pd
import pytest

import prodlift as pl


def test_pairs() -> None:
    rng = np.random.default_rng(42)
    x = rng.uniform(5, 15, 40)
    y = 2 * x + rng.normal(size=40)

    def fit(trim: float | None) -> pl.Effect:
        f = pd.DataFrame(
            {
                "pair": list(range(40)) * 2,
                "d": [0] * 40 + [1] * 40,
                "y": np.r_[np.ones(40), 1 + y],
                "x": np.r_[np.ones(40), 1 + x],
            }
        )
        trial = pl.Trial(
            f.sample(frac=1, random_state=3),
            "d",
            0,
            (pl.Mean("y", "y"), pl.Mean("x", "x")),
            strata="pair",
        )
        return pl.geo.trimmed_match(trial, "y", "x", trim=trim)

    assert fit(0).absolute.value == pytest.approx(y.sum() / x.sum())
    y[:2] += 500
    raw, robust = fit(0), fit(None)
    print(raw.absolute, robust.absolute)
    assert abs(robust.absolute.value - 2) < abs(raw.absolute.value - 2) / 2
    x[:] = 0
    with pytest.raises(pl.NotIdentified):
        fit(None)


def test_tbr_shift_and_scale() -> None:
    panel = pl.sim.panel(n=40, periods=12, start=8, treated=2, staggered=False).data
    e = pl.geo.tbr(panel, 100)
    f = panel.data.copy()
    f[panel.outcome] += 10
    shifted = pl.geo.tbr(
        pl.Panel(
            f, panel.unit, panel.time, panel.outcome, cohort=panel.cohort, treated=panel.treated
        ),
        200,
    )
    assert shifted.absolute == pytest.approx(e.absolute)
    assert shifted.iroas == pytest.approx(np.array(e.iroas) / 2)
    assert pl.geo.tbr(panel, 0).iroas is None


@pytest.mark.parametrize("pre", [2, 5])
def test_tbr_history(pre: int) -> None:
    panel = pl.sim.panel(n=21, periods=pre + 2, start=pre, treated=1, staggered=False).data
    plan = pl.Study(panel, question="Lift?", assignment="single_event").plan()
    row = plan.table.set_index("method").loc["geo.tbr"]
    if pre < 3:
        assert row.status == "excluded"
    else:
        assert row.runs > 0
