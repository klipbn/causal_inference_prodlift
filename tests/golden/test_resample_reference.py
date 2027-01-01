import itertools

import numpy as np
import pytest

from prodlift.stats.linear import ols
from prodlift.stats.resample import permutation, wild_cluster


def test_six_units():
    def diff(pair):
        return sum(pair) / 2 - (15 - sum(pair)) / 4

    # Only {0,1} and {4,5} attain the extreme absolute difference.
    observed = permutation(diff, itertools.combinations(range(6), 2), diff((0, 1)))
    expected = 2 / 15
    print(observed, expected)
    assert observed == expected


@pytest.mark.parametrize("dist", ["webb", "rademacher"])
def test_direct_refits(dist):
    rng = np.random.default_rng(38)
    g = np.repeat(np.arange(8), 5)
    x = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y = rng.normal(size=40)
    w = rng.uniform(1, 3, 40)
    null = 0.25
    fit = ols(y, x, weights=w, cluster=g, vcov="cluster")
    reduced = ols(y - null * x[:, 1], x[:, [0, 2]], weights=w)
    support = (
        np.array([-1, 1])
        if dist == "rademacher"
        else np.sign([-1] * 3 + [1] * 3) * np.sqrt([1.5, 1, 0.5, 0.5, 1, 1.5])
    )
    ts = []
    for a in np.random.default_rng(0).choice(support, (199, 8)):
        b = ols(y + (a[g] - 1) * reduced.resid, x, weights=w, cluster=g, vcov="cluster")
        ts.append(abs((b.coef[1] - null) / b.se[1]))
    result = wild_cluster(fit, 1, null=null, draws=199, dist=dist, rng=np.random.default_rng(0))
    t = (fit.coef[1] - null) / fit.se[1]
    print(result.statistic, t)
    assert result.statistic == pytest.approx(t)
    assert result.pvalue == np.mean(np.array(ts) >= abs(t) - 1e-12)
