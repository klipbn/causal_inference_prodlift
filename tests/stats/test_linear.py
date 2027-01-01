import numpy as np
import pytest
from statsmodels.regression.linear_model import WLS
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

from prodlift.core.errors import NotIdentified
from prodlift.stats.linear import ols, tsls


@pytest.mark.parametrize("weighted", [False, True])
def test_sandwich(weighted: bool) -> None:
    rng = np.random.default_rng(23)
    x = rng.normal(size=(300, 4))
    y = rng.normal(size=len(x))
    w = rng.uniform(0.2, 2, len(x)) if weighted else None
    a, b = np.arange(len(x)) % 20, np.arange(len(x)) // 20
    ref = WLS(y, x, weights=1 if w is None else w).fit()
    for kind in ("classic", "HC0", "HC1", "HC2", "HC3", "cluster", "twoway"):
        groups = (a, b) if kind == "twoway" else a
        fit = ols(y, x, weights=w, cluster=groups, vcov=kind)
        if kind == "twoway":
            expected = cov_cluster_2groups(ref, a, b)[0]
        elif kind == "classic":
            expected = ref.cov_params()
        else:
            expected = (
                ref.get_robustcov_results(kind, groups=a).cov_params()
                if kind == "cluster"
                else ref.get_robustcov_results(kind).cov_params()
            )
        np.testing.assert_allclose(fit.cov, expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            fit.influence, ref.model.pinv_wexog.T * ref.wresid[:, None], atol=1e-12
        )
    test = ols(y, x, weights=w, vcov="classic").test(np.eye(4)[:2], 0)
    assert test.pvalue == pytest.approx(ref.f_test(np.eye(4)[:2]).pvalue)


def test_nested_disconnected() -> None:
    a = np.repeat(np.arange(6), 8)
    b = a // 3 * 2 + np.arange(len(a)) % 2
    x, y = np.random.default_rng(0).normal(size=(2, len(a)))
    fit = ols(
        y, np.c_[x, x, a], names=["x", "copy", "unit"], absorb=(a, b), cluster=a, vcov="cluster"
    )
    assert fit.names == ("x", "copy", "unit")
    assert fit.retained_names == ("x",) and fit.k == 5
    assert "copy" in fit.checks[0].text("ru")
    assert "unit" in fit.checks[0].text("en")
    ref = WLS(y, np.c_[x, np.eye(6)[a], np.eye(4)[b][:, [1, 3]]]).fit()
    for kind in ["classic", "HC1", "HC3"]:
        fit = ols(y, x, absorb=(a, b), vcov=kind)
        assert fit.k == 9
        expected = ref.cov_params() if kind == "classic" else getattr(ref, "cov_" + kind)
        assert fit.cov[0, 0] == pytest.approx(expected[0, 0])


def test_underidentified() -> None:
    x = np.arange(20.0)
    with pytest.raises(NotIdentified):
        tsls(x, x, np.ones(20), np.ones(20))


def test_restricted_shocks_with_absorption() -> None:
    from prodlift.stats.demean import absorb

    rng = np.random.default_rng(47)
    x, z, y = rng.normal(size=(3, 120))
    g, t = np.arange(120) // 6, np.arange(120) % 6
    w = rng.uniform(0.5, 2, 120)
    fit = ols(y, np.c_[x, z], weights=w, absorb=(g, t), cluster=g, vcov="cluster")
    assert fit.cluster is not None
    beta0 = fit.coef - fit.bread[:, 0] * (fit.coef[0] - 0.5) / fit.bread[0, 0]
    restricted = ols(y - 0.5 * x, z, weights=w, absorb=(g, t))
    np.testing.assert_allclose(beta0, [0.5, restricted.coef[0]])
    shock = restricted.resid * rng.choice([-1, 1], 20)[fit.cluster]
    direct = ols(0.5 * x + beta0[1] * z + shock, np.c_[x, z], weights=w, absorb=(g, t))
    delta = fit.mapping @ shock
    np.testing.assert_allclose(beta0 + delta, direct.coef)
    np.testing.assert_allclose(
        absorb(shock, fit.absorbed, w) - fit.X @ delta, direct.resid, atol=1e-10
    )


def test_weighted_iv_cluster() -> None:
    from linearmodels.iv import IV2SLS

    rng = np.random.default_rng(47)
    x, y, z, u = rng.normal(size=(4, 200))
    w = rng.uniform(0.2, 2, 200)
    g = np.arange(200) // 5
    d = z + u
    ref = IV2SLS(y, x, d, z, weights=w).fit(cov_type="clustered", clusters=g, debiased=True)
    fit = tsls(y, d, x, z, weights=w, vcov="cluster", cluster=g)
    np.testing.assert_allclose(fit.cov, ref.cov, atol=1e-10, rtol=0)


def test_redundant_iv_columns() -> None:
    x, y, z = np.random.default_rng(37).normal(size=(3, 200))
    ref = tsls(y, z + y, x, z)
    fit = tsls(y, z + y, np.c_[x, x], np.c_[z, z])
    assert fit.names == ("x0", "x1", "x2")
    assert fit.retained_names == ("x0", "x2")
    assert "x1" in fit.checks[0].text() and "z1" in fit.checks[0].text()
    np.testing.assert_allclose(fit.cov, ref.cov)


def test_signed_and_unsigned_group_ids() -> None:
    x, y = np.random.default_rng(1).normal(size=(2, 30))
    labels = [-1, 2**63, 2**63 + 1] * 10
    codes = np.arange(30) % 3
    other = np.arange(30) // 3
    fit = ols(y, x, absorb=(labels,))
    ref = WLS(y, np.c_[x, np.eye(3)[codes]]).fit()
    assert fit.k == 4
    np.testing.assert_allclose(fit.coef, ref.params[:1], atol=1e-12, rtol=0)
    for kind, groups, expected in (
        ("cluster", labels, codes),
        ("twoway", (labels, other), (codes, other)),
    ):
        actual = ols(y, x, cluster=groups, vcov=kind)
        baseline = ols(y, x, cluster=expected, vcov=kind)
        np.testing.assert_allclose(actual.cov, baseline.cov, atol=1e-12, rtol=0)


def test_missing_cluster_labels_rejected_before_encoding() -> None:
    from prodlift.core.errors import DataProblem
    from prodlift.stats._linear_cov import clusters

    with pytest.raises(DataProblem):
        clusters(None, "cluster", 3)
    assert clusters(None, "HC1", 3) == ()
