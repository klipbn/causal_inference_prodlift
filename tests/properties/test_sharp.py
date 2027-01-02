import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student

import prodlift as pl
from prodlift.rdd import sharp
from prodlift.rdd._local import neighbors
from tests.compare import same


@pytest.mark.parametrize("kernel", ["uniform", "triangular", "epanechnikov"])
@pytest.mark.parametrize("p", [0, 1, 2])
def test_reproduction(kernel: str, p: int) -> None:
    x = np.arange(-30, 31) / 32
    y = 2 + x ** (p + 1) * (1 + (x >= 0) * 3) + 5 * (x >= 0)
    cs = pl.CrossSection(pd.DataFrame({"x": x + 2, "y": y}), "y", running="x", cutoff=2)
    e = sharp(cs, h=0.6, b=0.85, kernel=kernel, p=p)
    assert e.absolute.value == pytest.approx(5)
    assert abs(e.tables["estimates"].iloc[0].coef - 5) > 1e-3
    assert same(pl.rerun(e, cs), e)


def test_ties() -> None:
    x = np.array([1, 2, 2, 2, 3, 3, 3, 3, 3], float)
    y = np.arange(len(x), dtype=float)
    for i, v in enumerate(neighbors(x, y)):
        d = abs(x - x[i])
        mask = (d <= np.sort(d)[3]) & (np.arange(len(x)) != i)
        assert v == pytest.approx(np.sqrt(mask.sum() / (1 + mask.sum())) * (y[i] - y[mask].mean()))


def test_cluster() -> None:
    cs = pl.sim.threshold(seed=5).data
    frame = cs.data.assign(g=np.arange(len(cs.data)) % 40)
    clustered = pl.CrossSection(frame, "y", running="x", cluster="g")
    e = sharp(clustered, h=0.55, b=0.8)
    assert e.inference == "cluster" and e.n["clusters"] == 40
    assert e.se != pytest.approx(sharp(cs, h=0.55, b=0.8).se)
    assert np.linalg.norm(e.influence[:, 1]) == pytest.approx(e.se)


def test_invalid() -> None:
    cs = pl.sim.threshold().data
    with pytest.raises(pl.NotIdentified):
        sharp(cs, h=0.00001, b=0.5)
    with pytest.raises(pl.DataProblem):
        sharp(cs, h=-1, b=0.5)


@pytest.mark.parametrize("kernel", ["uniform", "triangular", "epanechnikov"])
@pytest.mark.parametrize("groups", [25, 40])
def test_joint_scores(kernel: str, groups: int) -> None:
    frame = pl.sim.threshold(seed=10).data.data
    frame["group"] = np.arange(len(frame)) % groups
    cs = pl.CrossSection(frame, "y", running="x", cluster="group")
    x = frame.x.to_numpy()
    y = frame.y.to_numpy()
    expected = np.zeros((len(frame), 2))
    for sign in [-1, 1]:
        idx = (sign * x > 0) & (abs(x) < 0.7)
        z = x[idx] / 0.7
        w = {"uniform": np.ones_like(z), "triangular": 1 - abs(z), "epanechnikov": 1 - z * z}[
            kernel
        ]
        # With equal bandwidths, bias correction reproduces the quadratic intercept.
        for col in (0, 1):
            design = np.vander(z, col + 2, increasing=True)
            op = np.linalg.solve(design.T @ (w[:, None] * design), design.T * w)
            expected[idx, col] = sign * op[0] * (y[idx] - design @ (op @ y[idx]))
    hc = sharp(cs, h=0.7, b=0.7, kernel=kernel, inference="hc0")
    np.testing.assert_allclose(hc.influence, expected, atol=1e-12)

    def jumps(rows: np.ndarray) -> np.ndarray:
        """Refit both polynomials on the given rows."""
        total = np.zeros(2)
        for sign in [-1, 1]:
            idx = rows & (sign * x > 0) & (abs(x) < 0.7)
            z = x[idx] / 0.7
            w = {"uniform": np.ones_like(z), "triangular": 1 - abs(z), "epanechnikov": 1 - z * z}[
                kernel
            ]
            for col in (0, 1):
                design = np.vander(z, col + 2, increasing=True)
                total[col] += (
                    sign
                    * np.linalg.solve(design.T @ (w[:, None] * design), design.T @ (w * y[idx]))[0]
                )
        return total

    full = jumps(np.ones(len(x), dtype=bool))
    left_out = np.array([full - jumps((frame.group != k).to_numpy()) for k in range(groups)])
    cluster = sharp(cs, h=0.7, b=0.7, kernel=kernel)
    np.testing.assert_allclose(
        cluster.influence.T @ cluster.influence, left_out.T @ left_out, atol=1e-12
    )


@pytest.mark.parametrize(
    "g,method",
    [
        (5, "permutation"),
        (6, "wild_cluster"),
        (25, "wild_cluster"),
        (29, "wild_cluster"),
        (30, "cluster"),
        (40, "cluster"),
    ],
)
def test_cluster_rule(g: int, method: str) -> None:
    frame = pl.sim.threshold(seed=10).data.data.astype("float32")
    frame["group"] = np.arange(len(frame)) % g
    cs = pl.CrossSection(frame, "y", running="x", cluster="group")
    e = sharp(cs, h=0.7, b=0.7, kernel="uniform", seed=42)
    assert e.inference == method
    if g >= 30:
        half = student.ppf(0.975, g - 3) * e.se
        assert e.absolute.high - e.absolute.value == pytest.approx(half, rel=1e-9)
    if g == 5:
        assert np.isinf(e.absolute.high) and e.p_value >= 2 / 32
    if 6 <= g < 30:
        assert same(pl.rerun(e, cs), e)
        assert e.absolute != pl.rerun(e, cs, seed=41).absolute
        assert (e.absolute.low <= 0 <= e.absolute.high) == (e.p_value > 0.05)


def test_sign_inversion() -> None:
    from itertools import product

    frame = pl.sim.threshold(seed=10, effect=0).data.data
    frame["g"] = np.arange(len(frame)) % 5
    cs = pl.CrossSection(frame, "y", running="x", cluster="g")
    result = sharp(cs, h=0.55, b=0.8, level=0.8)
    signs = np.array(list(product([-1, 1], repeat=5)))
    pseudo = result.absolute.value + 5 * (result.influence[:, 1] - result.influence[:, 1].mean())

    def probability(null: float) -> float:
        sums = abs(signs @ (pseudo - null))
        return float(np.mean(sums >= sums[-1] - 1e-12))

    assert probability(0) == result.p_value
    for edge, step in [(result.absolute.low, -1e-6), (result.absolute.high, 1e-6)]:
        assert probability(edge - step) > 0.2
        assert probability(edge + step) < 0.2


def districts(right: int, left: int = 30, take_up: float = 1.0) -> pl.CrossSection:
    """Whole districts pass the threshold, so each holds one score."""
    rng = np.random.default_rng(8)
    score = np.r_[-rng.uniform(0.05, 1, left), rng.uniform(0.05, 1, right)]
    c = np.repeat(np.arange(left + right), 12)
    d = (score[c] >= 0) * (rng.random(len(c)) < take_up)
    y = score[c] + 0.5 * rng.normal(size=len(score))[c] + rng.normal(size=len(c))
    frame = pd.DataFrame({"s": score[c], "y": y, "c": c, "d": d.astype(int)})
    return pl.CrossSection(frame, "y", "d", running="s", cluster="c")


def test_smaller_side_sets_the_degrees_of_freedom() -> None:
    e = sharp(districts(8), h=1, b=1)
    half = student.ppf(0.975, 8 - 3) * e.se
    assert e.inference == "cluster" and e.meta["df"] == 5
    assert e.absolute.high - e.absolute.value == pytest.approx(half, rel=1e-9)
    assert e.p_value == pytest.approx(2 * student.sf(abs(e.absolute.value) / e.se, 5), rel=1e-9)
    # Full compliance and the inversion of the same scores must agree.
    full = pl.rdd.fuzzy(districts(8), h=1, b=1)
    assert same(full.absolute, e.absolute)
    partial = pl.rdd.fuzzy(districts(8, take_up=0.95), h=1, b=1)
    assert partial.absolute.low < partial.absolute.value < partial.absolute.high


def test_one_cluster_cannot_carry_a_side() -> None:
    frame = districts(8).data
    rng = np.random.default_rng(9)
    lone = frame.assign(
        c=np.where(frame.s > 0, 99, frame.c), s=frame.s + 0.01 * rng.uniform(size=len(frame))
    )
    with pytest.raises(pl.NotIdentified, match="Without one of its clusters"):
        sharp(pl.CrossSection(lone, "y", running="s", cluster="c"), h=1, b=1)
