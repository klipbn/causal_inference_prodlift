from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from prodlift import Aggregates, DataProblem, Mean, Ratio, Trial


def test_trial():
    df = pd.DataFrame({"v": [0, 0, 1], "s": [1, 1, 2], "x": [1, 3, 5], "y": [3, 1, 2]})
    a = Aggregates.from_frame(df, ["v", "s"], ["x", "y"])
    b = Aggregates.from_table(a.table.iloc[::-1], a.group_by, a.columns)

    def trial(data):
        return Trial(data, "v", 0, (Mean("m", "x"), Ratio("r", "y", "x")), strata="s")

    assert trial(a).fingerprint() == trial(b).fingerprint()
    assert trial(a + a).fingerprint() != trial(a).fingerprint()
    assert trial(a).aggregates().stats(0, 1).means.tolist() == [2, 2]
    assert b.stats(0, 1).cov.tolist() == [[1, -1], [-1, 1]]
    assert trial(df).rows().equals(df.astype({"x": float, "y": float}))
    with pytest.raises(DataProblem, match="quantile"):
        trial(a).rows("quantile")
    for kwargs in [{"unit": "id"}, {"strata": None}]:
        with pytest.raises(DataProblem):
            Trial(a, "v", 0, (Mean("m", "x"),), **({"strata": "s"} | kwargs))


@pytest.mark.parametrize(
    "bad",
    [
        {"n": 0},
        {"n": 1.5},
        {"n": True},
        {"n": 1},
        {"mean_x": float("inf")},
        {"cov_x_x": -1},
        {"cov_x_y": 2},
        {"v": None},
    ],
)
def test_invalid(bad):
    row = {"v": 0, "n": 2, "mean_x": 1, "mean_y": 2, "cov_x_x": 1, "cov_x_y": 1, "cov_y_y": 1}
    with pytest.raises(DataProblem):
        Aggregates.from_table(pd.DataFrame([row | bad]), "v", ["x", "y"])


def test_schema():
    a = Aggregates.from_frame(pd.DataFrame({"v": [1], "x": [2]}), "v", "x")
    for df in [pd.concat([a.table] * 2), a.table.drop(columns="mean_x")]:
        with pytest.raises(DataProblem):
            Aggregates.from_table(df, "v", "x")
    with pytest.raises(DataProblem):
        a + Aggregates.from_frame(pd.DataFrame({"v": [1], "y": [2]}), "v", "y")


def test_variant_pooling_and_compensation():
    df = pd.DataFrame({"v": [0, 0, 0, 1], "s": [1, 2, 2, 1], "x": [1e16, 1.0, -1e16, 4.0]})
    t = Trial(df, "v", 0, (Mean("x", "x"),), strata="s")
    a = t.aggregates()
    pooled = a.by_variant(0)
    assert pooled.n == 3
    assert pooled.means[0] == 1 / 3
    assert pooled.cov[0, 0] == pytest.approx(2e32 / 3)
    with pytest.raises(DataProblem):
        a.by_variant(3)


def test_trial_aggregate_requirements():
    a = Aggregates.from_frame(pd.DataFrame({"v": [0, 1], "x": [0, 1]}), "v", "x")
    for metric in [Mean("m", "y"), Mean("m", "x", ("z",)), Ratio("r", "x", "x")]:
        with pytest.raises(DataProblem):
            Trial(a, "v", 0, (metric,))


def test_compensated_table_contract():
    frame = pd.DataFrame({"v": [0, 0, 0, 1], "x": [1e9, 1e9 + 1, 1e9 + 1, 0], "y": 2})
    a = Aggregates.from_frame(frame, "v", ["x", "y"])
    table = a.table

    def restore(df):
        return Aggregates.from_table(df, "v", ["x", "y"])

    def fingerprint(data):
        return Trial(data, "v", 0, (Mean("m", "x"),)).fingerprint()

    assert fingerprint(a) == fingerprint(restore(table.iloc[::-1]))
    assert restore(table.drop(columns=["sum_error_x", "sum_error_y"])).stats(0).n == 3
    for bad in [table.drop(columns="sum_error_y"), table.assign(sum_error_x=1)]:
        with pytest.raises(DataProblem):
            restore(bad)


def test_mixed_variant_fingerprint():
    df = pd.DataFrame({"v": [0, "B", 0, "B"], "x": [1.0, 2.0, 3.0, 4.0]})
    metrics = (Mean("x", "x"),)
    trial = Trial(df, "v", 0, metrics)
    assert trial.fingerprint() == Trial(df.iloc[::-1], "v", 0, metrics).fingerprint()
    agg = trial.aggregates()
    digest = Trial(agg, "v", 0, metrics).fingerprint()
    restored = Aggregates.from_table(agg.table.iloc[::-1], "v", "x")
    pd.testing.assert_frame_equal(agg.table, restored.table)
    assert restored.stats("B").means.tolist() == [3.0]
    assert digest == Trial(restored, "v", 0, metrics).fingerprint()


@pytest.mark.parametrize("summary", [False, True])
def test_typed_fingerprint(summary):
    def digest(x):
        df = pd.DataFrame({"v": [0, "0"], "x": x})
        data = Aggregates.from_frame(df, "v", "x") if summary else df
        return Trial(data, "v", 0, (Mean("x", "x"),)).fingerprint()

    assert digest([1, 2]) != digest([2, 1])


@pytest.mark.parametrize("ids", [[2**53 + 1, float(2**53)], [1, 1.0], [0, False]])
def test_incompatible_keys(ids):
    df = pd.DataFrame({"v": pd.Series(ids, dtype=object), "x": [1, 2]})
    table = df.rename(columns={"x": "mean_x"}).assign(n=1, cov_x_x=0)
    for load, frame in [(Aggregates.from_frame, df), (Aggregates.from_table, table)]:
        with pytest.raises(DataProblem, match="v"):
            load(frame, "v", "x")
        left, right = (load(frame.iloc[[i]], "v", "x") for i in range(2))
        with pytest.raises(DataProblem, match="v"):
            left + right


def test_exact_integer_strata():
    ids = [-1, 2**63 + 1, 2**63 + 2, 2**100, "0", 0]
    df = pd.DataFrame({"v": 0, "s": pd.Series(ids, dtype=object), "x": range(len(ids))})
    a = Aggregates.from_frame(df, ["v", "s"], "x")
    b = Aggregates.from_table(a.table, a.group_by, "x")
    assert set(b.table.s) == set(ids)
    for i, key in enumerate(ids):
        assert (a + b).stats(0, key).means.tolist() == [i]


@pytest.mark.parametrize("summary", [False, True])
def test_fingerprint_tags_every_label(summary):
    def digest(labels, control_mean):
        df = pd.DataFrame({"v": labels, "x": [1, 2]})
        fingerprints = []
        for frame in (df, df.iloc[::-1]):
            agg = Aggregates.from_frame(frame, "v", "x")
            restored = Aggregates.from_table(agg.table, "v", "x")
            trial = Trial(restored if summary else frame, "v", "0", (Mean("x", "x"),))
            stats = trial.aggregates()
            assert stats.stats("0").means[0] == control_mean
            assert sum(stats.stats(k).n * stats.stats(k).means[0] for k in labels) == 3
            fingerprints.append(trial.fingerprint())
        assert fingerprints[0] == fingerprints[1]
        return fingerprints[0]

    assert digest([0, "0"], 2) != digest(["0", "'0'"], 1)
    for value in (-1, 2**100 + 1):
        assert digest([value, "0"], 2) != digest([str(value), "0"], 2)


@pytest.mark.parametrize(
    ("a", "b", "other"),
    [
        (0.0, -0.0, 1.0),
        (np.float32(-0.0), np.float64(0.0), "0"),
        (Decimal("-0.00"), Decimal(0), Decimal(1)),
        (Decimal("1.00"), Decimal("1.0"), Decimal(2)),
        (complex(-0.0, 1), 1j, 2j),
    ],
)
def test_equivalent_keys(a, b, other):
    df = pd.DataFrame({"v": pd.Series([a, b, other], dtype=object), "x": [1, 2, 3]})

    def digest(data):
        return Trial(data, "v", a, (Mean("x", "x"),)).fingerprint()

    def load(frame):
        return Aggregates.from_frame(frame, "v", "x")

    left, right = load(df.iloc[:1]), load(df.iloc[1:])
    variants = [load(df), load(df.iloc[::-1]), left + right, right + left]
    table = left.table
    table.at[0, "v"] = b
    variants.append(Aggregates.from_table(table, "v", "x") + right)
    assert len({digest(data) for data in variants}) == 1
    for data in variants:
        assert data.stats(a).n == 2
        assert data.stats(b).means[0] == 1.5
        assert repr(data.table.v.tolist()) == repr(variants[0].table.v.tolist())
    assert digest(df) == digest(df.assign(v=pd.Series([b, a, other], dtype=object)))


@pytest.mark.parametrize("units", [[1, 1.0, 2], [0, "0", 0]])
def test_incompatible_unit_types(units):
    df = pd.DataFrame({"u": pd.Series(units, dtype=object), "v": 0, "x": [1, 2, 3]})
    with pytest.raises(DataProblem, match="u"):
        Trial(df, "v", 0, (Mean("x", "x"),), unit="u")
