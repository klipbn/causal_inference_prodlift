import numpy as np
import pandas as pd
import pytest

import prodlift as lift


@pytest.mark.parametrize("launch", [False, True])
def test_composition(launch: bool) -> None:
    i, t = np.indices((90, 8)).reshape(2, -1)
    g = np.choose(i % 3, [0, 3, 5])
    d = pd.DataFrame({"i": i, "t": t, "g": g, "y": 10 + g * (t >= g)})
    panel = lift.Panel(
        d,
        "i",
        "t",
        "y",
        cohort="g",
        cohort_meaning="includes_launch" if launch else "first_full_period",
    )
    raw = lift.did.att_gt(panel, aggregate="event")
    balanced = lift.did.att_gt(panel, aggregate="event", balance_horizon=2)
    path = raw.tables["event"].query("event>=0")
    np.testing.assert_allclose(path.att, [4, 4, 4, 3, 3][int(launch) :])
    assert list(path.units) == [60, 60, 60, 30, 30][int(launch) :]
    assert list(path.cohorts) == [2, 2, 2, 1, 1][int(launch) :]
    fixed = balanced.tables["event"]
    post = fixed[fixed.event >= 0]
    assert list(post.event) == list(range(int(launch), 3))
    assert post.units.eq(60).all()
    np.testing.assert_allclose(post.att, [4] * len(post))
    assert fixed.cohorts.eq(2).all()
    assert balanced.relative and balanced.relative.value == pytest.approx(0.4)
    assert any(c.id == "did.composition" and c.status == "warn" for c in raw.checks)
    assert not any(c.id == "did.composition" for c in balanced.checks)
    for lang in ("ru", "en"):
        assert "balance_horizon" in raw.summary(lang)
        assert "balance_horizon" not in balanced.summary(lang)
    with pytest.raises(lift.NotIdentified):
        lift.did.att_gt(panel, aggregate="event", balance_horizon=5)


def test_uniform() -> None:
    panel = lift.sim.panel(n=400, periods=8, start=3, seed=3).data
    e = lift.did.att_gt(panel, aggregate="event", base="universal", bands="uniform", seed=42)
    path = e.tables["event"]
    assert e.meta["base"] == "universal"
    assert e.influence is not None
    np.testing.assert_allclose(np.linalg.norm(e.influence, axis=0) / 400, path.se, atol=1e-12)
    assert (path.high - path.low >= 3.92 * path.se - 1e-12).all()
    assert path.loc[path.event == -1, "att"].item() == 0
    pd.testing.assert_frame_equal(lift.rerun(e, panel).tables["event"], path)


def test_joint_cluster_inference() -> None:
    from prodlift.stats.delta import relative

    i, t = np.indices((24, 6)).reshape(2, -1)
    g = np.choose(i % 3, [0, 2, 4])
    y = 20 + np.random.default_rng(5).normal(size=len(i)) + g * (t >= g)
    d = pd.DataFrame({"i": i, "t": t, "g": g, "y": y, "c": i // 4})

    def run(cluster: int, step: float) -> lift.Effect:
        data = d.assign(w=1 + step * (d.c == cluster))
        return lift.did.att_gt(
            lift.Panel(data, "i", "t", "y", cohort="g", weight="w", cluster="c"), aggregate="event"
        )

    def values(e: lift.Effect) -> np.ndarray:
        return np.r_[e.absolute.value, e.counterfactual, e.tables["event"].att.to_numpy()]

    e = run(0, 0)
    h = 1e-4
    slopes = np.stack([(values(run(c, h)) - values(run(c, -h))) / (2 * h) for c in range(6)])
    cov = slopes.T @ slopes
    np.testing.assert_allclose(e.tables["event_cov"], cov[2:, 2:], atol=1e-8)
    assert e.counterfactual is not None
    expected = relative(e.absolute.value, e.counterfactual, cov[:2, :2] * 6 / 5, level=0.95, df=5)
    assert expected is not None and e.relative is not None
    np.testing.assert_allclose(e.relative, expected, rtol=1e-8)
