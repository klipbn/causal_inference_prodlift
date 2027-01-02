"""Cluster experiments where one arm holds few clusters or a skewed metric."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

import prodlift as lift
from prodlift.core.checks import Check
from prodlift.experiment.cluster import _cr2, _ratio_arm
from tests.compare import same


def trial(treated: int, clusters: int, size: int = 5, seed: int = 2, ratio: bool = False):
    rng = np.random.default_rng(seed)
    c = np.repeat(np.arange(clusters), size)
    y = rng.normal(size=clusters)[c] + rng.normal(size=len(c)) + 10
    d = pd.DataFrame({"c": c, "z": (c < treated).astype(int), "y": y, "d": 1.0})
    m = lift.Ratio("m", "y", "d") if ratio else lift.Mean("m", "y")
    share = treated / clusters
    return lift.Trial(d, "z", 0, (m,), cluster="c", expected_split={0: 1 - share, 1: share})


def note(e: lift.Effect, name: str) -> Check | None:
    return next((c for c in e.checks if c.id == "experiment." + name), None)


@pytest.mark.parametrize("ratio", [False, True])
@pytest.mark.parametrize(("treated", "clusters"), [(4, 40), (36, 40), (10, 100)])
def test_equal_clusters_reproduce_welch(treated: int, clusters: int, ratio: bool) -> None:
    """With equal clusters the correction is Welch's test on cluster means."""
    t = trial(treated, clusters, ratio=ratio)
    e = lift.experiment.cluster(t, metric="m")
    means = t.rows().groupby(["z", "c"]).y.mean()
    ref = ttest_ind(means[1], means[0], equal_var=False)
    low, high = ref.confidence_interval()
    assert e.inference == "cluster_welch" and e.claim == "causal"
    assert e.p_value == pytest.approx(ref.pvalue, rel=1e-9)
    assert (e.absolute.low, e.absolute.high) == pytest.approx((low, high), rel=1e-9)
    assert note(e, "few_clusters") is None
    assert same(lift.rerun(e, t), e)


@pytest.mark.parametrize("ratio", [False, True])
def test_replicated_arms_keep_the_standard_error(ratio: bool) -> None:
    """Enough clusters in both arms leave CR1 and t(G-1) in place."""
    e = lift.experiment.cluster(trial(20, 40, ratio=ratio), metric="m")
    assert e.inference == ("cluster_delta" if ratio else "cluster")


def test_few_large_clusters_count_as_few() -> None:
    """Twenty clusters per arm do not help when two of them hold most users."""
    t = trial(20, 40)
    d = t.rows()
    heavy = pd.concat([d, *[d[d.c.isin([0, 1, 20, 21])]] * 30])
    assert lift.experiment.cluster(replace(t, data=heavy), metric="m").inference == "cluster_welch"


@pytest.mark.parametrize(("treated", "covered"), [(2, 0.87), (3, 0.92)])
def test_two_or_three_clusters_are_reported(treated: int, covered: float) -> None:
    e = lift.experiment.cluster(trial(treated, 40), metric="m")
    check = note(e, "few_clusters")
    assert check is not None and check.status == "warn" and check.statistic == covered
    for lang in ("en", "ru"):
        assert f"{covered:.0%}" in e.summary(lang) and str(treated) in check.text(lang)


def test_skewed_clusters_are_reported() -> None:
    """One cluster in twenty places an order, and only five clusters are treated."""
    t = trial(5, 100)
    d = t.rows()
    rare = replace(t, data=d.assign(y=(d.c % 20 == 0) * 1.0 + 0.01 * d.y))
    check = note(lift.experiment.cluster(rare, metric="m"), "skew_clusters")
    assert check is not None and check.status == "warn" and check.params["units"] > 100
    assert note(lift.experiment.cluster(t, metric="m"), "skew_clusters") is None
    half = replace(rare, data=rare.data.assign(z=rare.data.c // 20 % 2), expected_split=None)
    assert note(lift.experiment.cluster(half, metric="m"), "skew_clusters") is None


@pytest.mark.parametrize("ratio", [False, True])
def test_shift_does_not_move_the_corrected_interval(ratio: bool) -> None:
    c = np.arange(40)
    d = pd.DataFrame({"c": c, "z": (c < 5).astype(int), "y": c % 7 + c % 2, "d": 1 + c % 3})
    m = lift.Ratio("m", "y", "d") if ratio else lift.Mean("m", "y")
    t = lift.Trial(d, "z", 0, (m,), cluster="c", expected_split={0: 7 / 8, 1: 1 / 8})
    moved = replace(t, data=d.assign(y=d.y + 2**48 * (d.d if ratio else 1)))
    a, b = (lift.experiment.cluster(x, metric="m") for x in (t, moved))
    assert a.inference == "cluster_welch"
    assert (a.absolute, a.se, a.p_value) == (b.absolute, b.se, b.p_value)


@pytest.mark.parametrize("sizes", [[3, 3, 3, 3], [1, 2, 7], [1, 1, 20, 4, 9], [5, 30]])
def test_closed_form_matches_the_matrix_definition(sizes: list[int]) -> None:
    """Build CR2 and its degrees of freedom from projections, as Bell and McCaffrey do."""
    rng = np.random.default_rng(3)
    c = np.repeat(np.arange(len(sizes)), sizes)
    y = rng.normal(size=len(sizes))[c] + rng.normal(size=len(c))
    n = len(c)
    hat = np.full((n, n), 1 / n)
    maker = np.eye(n) - hat
    weights = np.zeros((len(sizes), n))
    for g in range(len(sizes)):
        own = np.flatnonzero(c == g)
        values, vectors = np.linalg.eigh(maker[np.ix_(own, own)])
        weights[g, own] = (vectors / np.sqrt(values) @ vectors.T).sum(axis=1) / n
    roots = np.linalg.eigvalsh(maker @ weights.T @ weights @ maker)
    variance, df = _cr2(_ratio_arm(y, np.ones(n), c))
    assert variance == pytest.approx(np.sum((weights @ maker @ y) ** 2), rel=1e-9)
    assert df == pytest.approx(roots.sum() ** 2 / np.sum(roots**2), rel=1e-9)


def test_dominant_cluster_has_one_degree_of_freedom() -> None:
    """Two residuals of one mean always mirror each other, whatever the sizes."""
    for share in (0.5, 0.1, 1e-9):
        arm = _ratio_arm(np.array([1.0, 3.0]), np.array([share, 1 - share]), np.arange(2))
        assert _cr2(arm)[1] == pytest.approx(1, rel=1e-6)
