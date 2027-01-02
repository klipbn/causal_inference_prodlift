import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.uplift import gates, learner, segments
from tests.compare import same


def sample() -> lift.CrossSection:
    rng = np.random.default_rng(18)
    x = np.repeat(np.arange(5), 200)
    d = rng.binomial(1, 0.5, len(x))
    return lift.CrossSection(
        pd.DataFrame({"x": x, "d": d, "y": rng.normal(size=len(x)) + d * (x == 4) * 4}),
        "y",
        "d",
        ("x",),
    )


def test_identifies_extremes() -> None:
    cs = sample()
    table = gates(cs, cs.data.x)
    assert table[-1].meta["heterogeneity_p"] < 0.05
    assert table[0].tables["profiles"]["x"].tolist() == [0, 4]
    assert table[-1].absolute.value > 3
    raw = segments(cs, "x", shrink=False, adjust="holm")
    assert raw[-1].meta["special"]
    assert raw[-1].absolute.value == raw[-1].meta["raw"]
    for e in [raw[-1], table[-1]]:
        assert same(lift.rerun(lift.Effect.from_json(e.to_json()), cs), e)


def test_overlap_and_bad_groups() -> None:
    cs = sample()
    model = learner(cs)
    e = gates(cs, model, groups=2)[0]
    assert any(c.status == "warn" and c.text("ru") != c.text("en") for c in e.checks)
    e.to_json()
    with pytest.raises(lift.DataProblem):
        segments(cs, "d")
    with pytest.raises(lift.DataProblem):
        gates(cs, np.ones(len(cs.data)))


def test_split_median() -> None:
    cs = sample()
    rng = np.random.default_rng(45)
    lowest = cs.data[cs.data.x == 0]
    arms = [lowest.loc[lowest.d == d, "y"].to_numpy() for d in (0, 1)]
    means = [np.array([rng.permutation(y)[: len(y) // 2].mean() for _ in range(7)]) for y in arms]
    expected = np.median(means[1] - means[0])
    assert gates(cs, cs.data.x, repeats=7, seed=45)[0].absolute.value == pytest.approx(expected)


def test_binary_signal_with_empty_arms() -> None:
    x = np.repeat(np.arange(5), 200)
    d = np.tile([0, 1], 500)
    y = d * (x == 4)
    cs = lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
    table = segments(cs, "x")
    assert table[-1].meta["special"]
    assert all(e.meta["raw_se"] > 0 for e in table)
    result = gates(cs, x)
    assert result[-1].meta["heterogeneity_p"] < 0.05
    assert result[0].absolute.high > 0


def test_small_groups_detect_signal() -> None:
    x = np.repeat(np.arange(5), 10)
    d = np.tile([0, 1], 25)
    y = np.random.default_rng(42).normal(size=len(x)) + 12 * d * (x == 4)
    cs = lift.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
    assert segments(cs, "x")[-1].meta["special"]
    assert gates(cs, x)[0].meta["heterogeneity_p"] < 0.05
