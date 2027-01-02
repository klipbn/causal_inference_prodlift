import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from tests.compare import same


def frame() -> pd.DataFrame:
    i, t = np.indices((80, 6)).reshape(2, -1)
    y, x = np.random.default_rng(42).normal(size=(2, len(i)))
    return pd.DataFrame(
        {"i": i, "t": t, "y": y, "x": x, "g": np.choose(i % 3, [0, 3, 5]), "c": i // 4}
    )


@pytest.mark.parametrize("method", ["reg", "ipw", "dr"])
@pytest.mark.parametrize("control", ["never", "not_yet"])
def test_equivariance(method: str, control: str) -> None:
    d = frame()

    def run(data: pd.DataFrame) -> lift.Effect:
        return lift.did.att_gt(
            lift.Panel(data, "i", "t", "y", cohort="g", covariates=("x",), cluster="c"),
            method=method,
            control=control,
        )

    e = run(d)
    f = run(d.assign(y=7 - 2 * d.y).sample(frac=1, random_state=1))
    a, b = e.tables["group_time"], f.tables["group_time"]
    np.testing.assert_allclose(b.att, -2 * a.att, atol=1e-10)
    np.testing.assert_allclose(b.se, 2 * a.se)
    assert e.influence is not None
    np.testing.assert_allclose(
        a.se, np.linalg.norm(e.influence.reshape(20, 4, -1).sum(1), axis=0) / 80
    )


def test_launch_and_base() -> None:
    d = frame()
    d.t = pd.to_datetime(d.t, unit="D")
    d.g = pd.to_datetime(d.g.replace(0, np.nan), unit="D")
    p = lift.Panel(d, "i", "t", "y", cohort="g", cohort_meaning="includes_launch")
    e = lift.did.att_gt(p, base="universal", anticipation=1)
    a = e.tables["group_time"]
    assert set(a.base) == set(d.t.unique()[[1, 3]])
    assert a.launch.sum() == 2
    assert e.absolute.value == pytest.approx(a.att[a.t > a.group].mean())


def test_switch_off() -> None:
    d = frame()
    d["z"] = (d.t == 3).astype(float)
    with pytest.raises(lift.NotIdentified):
        lift.did.att_gt(lift.Panel(d, "i", "t", "y", treated="z"))


def test_ratio_and_replay() -> None:
    d = pd.DataFrame(
        {
            "i": np.repeat(np.arange(4), 2),
            "t": [1, 2] * 4,
            "g": [2] * 4 + [0] * 4,
            "y": [1, 2, 6, 3, 0, 1, 4, 5],
            "den": [1, 2, 2, 3, 2, 3, 2, 5],
            "w": [1, 1, 2, 2, 1, 1, 1, 1],
        }
    )
    panel = lift.Panel(d, "i", "t", "y", cohort="g", denominator="den", weight="w")
    e = lift.did.att_gt(panel, level=0.9)
    assert e.absolute.value == pytest.approx((8 / 8 - 13 / 5) - (6 / 8 - 4 / 4))
    assert same(lift.rerun(e, panel), e)
    assert lift.rerun(e, panel, level=0.95).absolute.high > e.absolute.high


@pytest.mark.parametrize("method", ["dr", "reg", "ipw"])
def test_unit_influence(method: str) -> None:
    d = frame()

    def estimate(delta: float) -> lift.Effect:
        data = d.assign(w=1 + delta * (d.i == 1))
        return lift.did.att_gt(
            lift.Panel(data, "i", "t", "y", cohort="g", weight="w", covariates=("x",)),
            method=method,
        )

    eps = 1e-4
    slope = (estimate(eps).tables["group_time"].att - estimate(-eps).tables["group_time"].att) / (
        2 * eps
    )
    phi = estimate(0).influence
    assert phi is not None
    np.testing.assert_allclose(slope, phi[1] / 80, atol=1e-8)
