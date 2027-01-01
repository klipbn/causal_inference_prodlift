import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.obs import match


def sample(n: int = 1000) -> lift.CrossSection:
    rng = np.random.default_rng(12)
    x = rng.normal(size=n)
    d = rng.binomial(1, 1 / (1 + np.exp(-x)))
    return lift.CrossSection(
        pd.DataFrame({"x": x, "g": np.arange(n) % 2, "d": d, "y": 3 * x + 2 * d}),
        "y",
        "d",
        ("x", "g"),
    )


@pytest.mark.parametrize("estimand", ["ATE", "ATT", "ATO"])
@pytest.mark.parametrize("metric", ["mahalanobis", "propensity"])
def test_linear(estimand: str, metric: str) -> None:
    cs = sample()
    e = match(cs, estimand=estimand, metric=metric, neighbors=2, exact=("g",))
    assert e.absolute.value == pytest.approx(2)
    p = e.tables["pairs"]
    assert (p.control % 2 == p.treated % 2).all()
    assert p.groupby("target").size().eq(2).all()


def test_design_and_caliper() -> None:
    cs = sample()
    p = match(cs, mode="design", caliper=0.01)
    cs.data["y"] = np.nan
    pd.testing.assert_frame_equal(p, match(cs, mode="design", caliper=0.01))
    assert len(p) < cs.data.d.sum()
    assert p.distance.max() <= 0.01
    e = match(sample(), estimand="ATT", caliper=0.01)
    pd.testing.assert_frame_equal(p, e.tables["pairs"])
    assert e.meta["unmatched_fraction"] > 0 and e.estimand != "ATT"
    with pytest.raises(lift.NotIdentified):
        match(cs, mode="design", caliper=0)


def test_distances_and_targets() -> None:
    cs = sample(100)
    frame = cs.data
    x = frame[["x", "g"]].to_numpy()
    controls = np.flatnonzero(frame.d == 0)
    inv = np.linalg.inv(np.cov(x.T))
    e = match(cs, bias_adjust=False)
    for row in e.tables["pairs"].itertuples():
        pool = np.flatnonzero(frame.d != frame.d[row.target])
        delta = x[pool] - x[row.target]
        distances = np.sqrt(np.sum((delta @ inv) * delta, axis=1))
        assert row.distance == pytest.approx(distances.min())
        assert row.donor == pool[distances.argmin()]
    p = match(cs, mode="design", metric="propensity")
    assert len(p) == len(x) - len(controls)
    assert p.distance.between(0, 1).all()
    assert set(p.donor) <= set(controls)
    with pytest.raises(lift.DataProblem):
        match(cs, exact=("y",))
    with pytest.raises(lift.NotIdentified):
        match(cs, neighbors=len(x))
