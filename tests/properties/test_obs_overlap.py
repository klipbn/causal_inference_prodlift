import numpy as np
import pandas as pd

from prodlift.core.contracts import CrossSection
from prodlift.obs._overlap import _predictor_auc, diagnose


def test_group_scale_invariance():
    rng = np.random.default_rng(42)
    d = np.arange(200) % 2
    cs = CrossSection(
        pd.DataFrame({"y": d, "d": d, "x": rng.normal(size=len(d))}), "y", "d", ("x",)
    )
    w = rng.exponential(size=len(d))
    a = diagnose(cs, weights=w)
    b = diagnose(cs, weights=w * np.where(d, 1e8, 0.001))
    np.testing.assert_allclose(a.balance.after, b.balance.after)
    np.testing.assert_allclose(a.groups.ess, b.groups.ess)


def test_predictor_matches_pairwise_and_exhaustive_interval_auc() -> None:
    rng = np.random.default_rng(52)
    d = np.repeat([0.0, 1.0], [17, 8])
    for _ in range(40):
        x = rng.integers(0, 6, len(d)).astype(float)
        a, b = x[d == 1], x[d == 0]
        diff = a[:, None] - b
        auc = (diff > 0).mean() + 0.5 * (diff == 0).mean()
        best = max(auc, 1 - auc)
        for lo in np.unique(x):
            for hi in np.unique(x[x >= lo]):
                tpr = ((lo <= a) & (a <= hi)).mean()
                fpr = ((lo <= b) & (b <= hi)).mean()
                best = max(best, (1 + abs(tpr - fpr)) / 2)
        np.testing.assert_allclose(_predictor_auc(x, d), best, atol=1e-15, rtol=0)
        levels, counts = np.unique(x, return_counts=True)
        repeated = levels[counts > 1]
        # Complements cover rules that select the pooled singleton category.
        for mask in range(1 << len(repeated)):
            subset = repeated[(mask >> np.arange(len(repeated))) % 2 == 1]
            gap = np.isin(a, subset).mean() - np.isin(b, subset).mean()
            best = max(best, (1 + abs(gap)) / 2)
        np.testing.assert_allclose(_predictor_auc(x, d, categorical=True), best, atol=1e-15, rtol=0)


def test_local_auc_excludes_entire_tied_level() -> None:
    from prodlift.obs._overlap import _local_auc

    rng = np.random.default_rng(23)
    counts = rng.integers(1, 8, 64)
    level = np.repeat(np.arange(64), counts)
    d = rng.integers(0, 2, len(level))
    scores = []
    for i in level:
        distance = np.abs(level - i)
        scores.append(d[(distance > 0) & (distance <= 4)].mean())
    s = np.array(scores)
    diff = s[d == 1, None] - s[d == 0]
    expected = (diff > 0).mean() + 0.5 * (diff == 0).mean()
    np.testing.assert_allclose(
        _local_auc(counts.cumsum(), d.cumsum()[counts.cumsum() - 1]), expected
    )


def test_balance_preserves_representable_spread_after_large_shift() -> None:
    df = pd.DataFrame(
        {
            "y": np.arange(8),
            "d": np.arange(8) // 4,
            "x": 1e16 + np.array([0, 0, 0, 2, 0, 2, 2, 2]),
            "base": [1, 1, 2, 2, 2, 2, 1, 1],
            "final": [1, 1, 1, 3, 3, 1, 1, 1],
        }
    )
    for rows in (df, df.sample(frac=1, random_state=1)):
        for weight in (None, "base"):
            cs = CrossSection(rows, "y", "d", ("x",), weight=weight)
            adjustment = rows.final if weight is None else rows.final / rows.base
            result = diagnose(cs, weights=adjustment)
            # Sampling weights give means 2/3 and 4/3 above the common origin.
            sd = 1 if weight is None else 4 / np.sqrt(13)
            before = 1 if weight is None else (2 / 3) / sd
            np.testing.assert_allclose(result.balance.loc["x"], [before, 0, sd])
            assert result.status == "pass"
