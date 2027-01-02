import numpy as np
import pytest

from prodlift.stats.linear import Ridge, ols, tsls


def test_weight_scaling() -> None:
    x, y, z, w = np.random.default_rng(9).normal(size=(4, 100))
    w = np.exp(w)
    d = z + y
    for kappa in (0.0, 1.0):
        fit = tsls(y, d, x, z, weights=w, kappa=kappa)
        other = tsls(y, d, x, z, weights=7 * w, kappa=kappa)
        np.testing.assert_allclose(fit.cov, other.cov)
        if not kappa:
            np.testing.assert_allclose(fit.coef, ols(y, np.c_[x, d], weights=w).coef)
    a = np.c_[x, z, x]
    pred = Ridge().fit(a, y + 4 * x, w).predict(a)
    np.testing.assert_allclose(pred, Ridge().fit(a * 100, y + 4 * x, 5 * w).predict(a * 100))
    assert np.mean((pred - 4 * x) ** 2) < 0.4


def test_twoway_cluster_relabeling() -> None:
    i = np.arange(120)
    a, b = i // 6, (i % 6).astype(float)
    x, y = np.random.default_rng(42).normal(size=(2, len(i)))
    large = a + 2**53
    for groups in ((large, b), list(zip(large.tolist(), b.tolist(), strict=True))):
        fit = ols(y, x, absorb=(np.maximum(a, 1),), cluster=groups, vcov="twoway")
        assert fit.k == 20
        ref = ols(y, x, cluster=(a, b), vcov="twoway")
        actual = ols(y, x, cluster=groups, vcov="twoway")
        np.testing.assert_allclose(actual.cov, ref.cov, rtol=1e-12)


def test_absorbed_offset_keeps_rank() -> None:
    g = np.repeat(np.arange(4), 4)
    x = np.arange(16) % 4
    y = 2 * x + np.tile([1, -1, -1, 1], 4)
    fit = ols(y, np.c_[x + 10**11, x**2], absorb=(g,), cluster=g, vcov="cluster")
    assert fit.k == 2
    np.testing.assert_allclose(fit.coef, [-1, 1], atol=1e-12, rtol=0)


def test_weighted_within_rank_uses_each_projected_column() -> None:
    rng = np.random.default_rng(73)
    rows = rng.permutation(120)[:97]
    g = rows // 6
    t = rows % 6
    w = rng.uniform(0.2, 2, len(g))
    y, x, z = rng.integers(-10, 11, size=(3, len(g)))
    offset = (g - 3 * t) * 10**11
    ref = ols(y, np.c_[x, z], weights=w, absorb=(g, t), cluster=g, vcov="cluster")
    scales = np.array([2.0**-40, 2.0**40])
    design = np.c_[(x + offset) * scales[0], z * scales[1], offset, x + g]
    fit = ols(y + offset, design, weights=w, absorb=(g, t), cluster=g, vcov="cluster")
    assert fit.names == ("x0", "x1", "x2", "x3")
    assert fit.retained_names == ("x0", "x1")
    assert fit.k == ref.k == 8
    np.testing.assert_allclose(fit.coef * scales, ref.coef, atol=1e-10, rtol=0)
    np.testing.assert_allclose(fit.cov * np.outer(scales, scales), ref.cov, atol=1e-10, rtol=0)


def test_three_absorbed_offsets() -> None:
    rng = np.random.default_rng(14)
    g, t, a = rng.integers(5, size=(3, 150))
    x, y = rng.integers(-5, 6, size=(2, len(g)))
    offset = (g + 2 * t - a) * 10**11
    ref = ols(y, x, absorb=(g, t, a))
    fit = ols(y, np.c_[x + offset, offset], absorb=(g, t, a))
    assert fit.names == ("x0", "x1")
    assert fit.retained_names == ("x0",)
    assert fit.k == ref.k == 14
    np.testing.assert_allclose(fit.coef, ref.coef, atol=1e-10, rtol=0)


def test_absorbed_roundoff_does_not_increase_rank() -> None:
    rng = np.random.default_rng(88)
    g, t, a = rng.integers(5, size=(3, 150))
    x, y = rng.normal(size=(2, len(g)))
    for fe in [(g, t), (g, t, a)]:
        z = np.sum([rng.normal(size=5)[k] for k in fe], axis=0)
        fit = ols(y, np.c_[x, z], absorb=fe)
        assert fit.names == ("x0", "x1")
        assert fit.retained_names == ("x0",)


def test_many_levels_match_explicit_dummies() -> None:
    rng = np.random.default_rng(42)
    groups = rng.integers(60, size=(3, 480))
    x, y = rng.normal(size=(2, 480))
    design = np.column_stack([x, *(np.eye(60)[g] for g in groups)])
    expected, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    fit = ols(y, x, absorb=groups)
    assert fit.k == rank
    np.testing.assert_allclose(fit.coef, expected[:1], atol=1e-8, rtol=0)


def test_exact_group_offsets_with_small_within_spread() -> None:
    g = np.arange(1024) // 4
    x = np.arange(len(g)) % 4
    fit = ols(x, x + (g % 2) * 2**50, absorb=(g,))
    np.testing.assert_allclose(fit.coef, [1], atol=1e-12, rtol=0)


def test_two_effects_keep_reversible_small_interaction() -> None:
    g, t = divmod(np.arange(16), 4)
    x = (g % 2) * (t % 2) * 2.0**-20
    z = (g // 2) * (t // 2)
    offset = 2**31 * (t % 2)
    for shift in (offset, offset + 2**30 * (g % 2), -offset):
        np.testing.assert_array_equal((x + shift) - shift, x)
        fit = ols(x + z, np.c_[x + shift, z], absorb=(g, t), cluster=g, vcov="cluster")
        assert fit.names == ("x0", "x1")
        assert fit.retained_names == ("x0", "x1") and fit.k == 6
        np.testing.assert_allclose(fit.coef, [1, 1], atol=1e-8, rtol=0)


def test_two_effects_report_unresolvable_variation() -> None:
    g, t = divmod(np.arange(16), 4)
    x = (g % 2) * (t % 2) * 2.0**-20
    z = (g // 2) * (t // 2)
    fit = ols(x + z, np.c_[x + 2**35 * (t % 2), z], absorb=(g, t))
    assert fit.names == ("x0", "x1")
    assert fit.retained_names == ("x1",)
    assert "precision" in fit.checks[0].text("en")
    assert "точност" in fit.checks[0].text("ru")


def test_mixed_scale_additive_column_and_local_interaction() -> None:
    rng = np.random.default_rng(317)
    g, t = divmod(rng.permutation(48), 6)
    x = (g % 2) * (t % 2) * 2.0**-30
    offset = np.where(t == 0, 2.0**42, 0.0)
    additive = rng.normal(size=8)[g] * 2.0**24 + rng.normal(size=6)[t] * 0.1
    w = rng.uniform(0.2, 2, len(g))
    fit = ols(x, np.c_[additive, x + offset], weights=w, absorb=(g, t))
    assert fit.names == ("x0", "x1")
    assert fit.retained_names == ("x1",) and fit.k == 14
    np.testing.assert_allclose(fit.coef, [1], atol=1e-10, rtol=0)


def test_fe_precision_warning_with_retained_column() -> None:
    g, t = np.indices((8, 6)).reshape(2, -1)
    x = (g % 2) * (t % 2) * 2.0**-14
    for shift in (0, 2**38):
        fit = ols(x + shift, x, absorb=(g, t))
        assert fit.coef[0] == pytest.approx(0 if shift else 1)
        assert bool(fit.checks) == bool(shift)
        if shift:
            assert fit.checks[0].status == "warn"
            assert "precision" in fit.checks[0].text("en")
            assert "точност" in fit.checks[0].text("ru")


@pytest.mark.parametrize("ways", [1, 2, 3])
def test_exact_shift_preserves_clustered_fit(ways: int) -> None:
    g, t = divmod(np.arange(16), 4)
    z = (g // 2) * (t // 2)
    x = (g % 2) * (t % 2) * 2.0**-20
    shift = 2.0**31 * ((g if ways == 1 else t) % 2)
    if ways == 2:
        x = (g % 2) * (t % 2) * 0.01 + 0.00001 * ((g == 0) & (t == 0))
        shift = 2.0**38 * ((g == 0) * 1 - (t == 0) * 1)
    fe = (g, t, (g + t) % 3)[:ways]
    np.testing.assert_array_equal(x + shift - shift, x)
    fit = ols(x + z, np.c_[x + shift, z], absorb=fe, cluster=g, vcov="cluster")
    assert fit.retained_names == ("x0", "x1")
    assert fit.k == (2, 6, 8)[ways - 1]
    np.testing.assert_allclose(fit.coef, [1, 1], atol=1e-8, rtol=0)
    assert any(check.id == "linear.precision" for check in fit.checks)


def test_three_effects_preserve_local_variation_outside_shifted_period() -> None:
    g, t = divmod(np.random.default_rng(42).permutation(16), 4)
    x = (g % 2) * (t % 2) * 2.0**-20
    z = (g // 2) * (t // 2)
    offset = 2.0**38 * (t == 0)
    fit = ols(x + z, np.c_[x + offset, z], absorb=(g, t, (g + t) % 3))
    np.testing.assert_allclose(fit.coef, [1, 1], atol=1e-8, rtol=0)
    assert fit.retained_names == ("x0", "x1")
