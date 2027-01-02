"""Safety and formatting of public results."""

import json
from dataclasses import replace
from math import inf

import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.checks import Check
from prodlift.core.effect import Claim, Effect, EffectTable, Interval, _rounded, decide_claim


def example(**kwargs: object) -> Effect:
    base = Effect("did.att_gt", "orders", "ATT", Interval(1794.34, 400, 3200), se=671.0)
    return replace(base, **kwargs)


@pytest.mark.parametrize(
    "claim,ru,en",
    [
        (Claim.CAUSAL, "Запуск изменил показатель на", "The launch changed the outcome by"),
        (
            Claim.CAUSAL_IF,
            "При выполнении допущений запуск изменил показатель на",
            "Under the assumptions, the launch changed the outcome by",
        ),
        (
            Claim.ASSOCIATION,
            "Причина не доказана. Разница между группами",
            "Causality is unproven. Group difference",
        ),
        (Claim.FORECAST, "Отклонение от прогноза", "Difference from forecast"),
        (Claim.ACCOUNTING, "Вклад в изменение", "Contribution to the change"),
    ],
)
def test_summary(claim: Claim, ru: str, en: str) -> None:
    effect = example(claim=claim)
    assert effect.summary("ru") == f"orders. {ru} 1 790 ± 670"
    assert effect.summary("en") == f"orders. {en} 1,790 ± 670"
    if claim is Claim.ASSOCIATION:
        for lang in ("en", "ru"):
            message = effect.summary(lang).casefold()
            assert "effect" not in message and "эффект" not in message


def test_json_roundtrip() -> None:
    frame = pd.DataFrame(
        {"year": [2025, 2026], "weight": [np.nan, inf], "desc": ["é", "月"]},
        index=pd.Index(["a", "b"], name="city"),
    )
    effect = example(
        absolute=Interval(0.3141592653589793, -inf, inf),
        relative=None,
        total=Interval(0, -1, 2),
        n={"units": 2},
        claim=Claim.CAUSAL_IF,
        assumptions=("parallel",),
        checks=(Check("test", "warn", statistic=inf, params={"x": None}),),
        tables={"event": frame},
        influence=np.array([[np.nan, inf], [-inf, 1.2]]),
        meta={"params": {"groups": ("A", "B"), "m": None}, "seed": np.int64(1)},
    )
    raw = effect.to_json()
    assert json.loads(raw, parse_constant=pytest.fail) == effect.to_dict()
    other = Effect.from_json(raw)
    assert other.to_json() == raw
    assert other.absolute == effect.absolute and other.checks == effect.checks
    assert other.claim is Claim.CAUSAL_IF and other.relative is None
    assert other.meta == effect.meta
    np.testing.assert_array_equal(other.influence, effect.influence)
    pd.testing.assert_frame_equal(other.tables["event"], frame)


def test_safe_claims() -> None:
    from types import SimpleNamespace

    assert decide_claim(SimpleNamespace(id="did.att_gt"), "staged", ()) == Claim.CAUSAL_IF
    assert decide_claim("experiment.mean", "random", ()) == Claim.CAUSAL
    assert decide_claim("obs.ipw", "self_selected", ()) == Claim.ASSOCIATION
    assert (
        decide_claim("obs.ipw", "self_selected", (Check("sensitivity", "pass"),))
        == Claim.ASSOCIATION
    )
    assert decide_claim("series.its", "single_event", ()) == Claim.FORECAST
    assert (
        decide_claim("series.its", "single_event", (Check("untreated_controls", "pass"),))
        == Claim.CAUSAL_IF
    )
    assert decide_claim("explain.lmdi", "single_event", ()) == Claim.ACCOUNTING
    fail = Check("bad", "fail", critical=True)
    for claim in Claim:
        assert example(claim=claim, checks=(fail,)).claim is Claim.ASSOCIATION
        assert example(claim=claim).with_checks(fail).claim is Claim.ASSOCIATION
    assert decide_claim("experiment.mean", "random", (fail,)) == Claim.ASSOCIATION


def test_table() -> None:
    table = EffectTable([example(p_value=p) for p in (0.04, 0.01, None)])
    assert table[0].p_value == 0.04 and len(table[:2]) == 2
    assert table.summary("ru").count("orders") == 3
    np.testing.assert_allclose(table.adjust("holm").to_frame().p_value, [0.04, 0.02, np.nan])
    assert table[1].p_value == 0.01
    assert table.adjust("bh")[1].p_value == 0.02


def test_missing_plot(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(lift.MissingExtra, match=r"prodlift\[plot\]"):
        example().plot()


def test_nullable_table_roundtrip() -> None:
    frame = pd.DataFrame({"mixed": pd.Series([1, None], dtype=object)})
    result = Effect.from_json(example(tables={"event": frame}).to_json())
    assert result.tables["event"].iloc[1, 0] is None


@pytest.mark.parametrize(
    "method,key", [("obs.ipw", "sensitivity"), ("series.its", "untreated_controls")]
)
def test_claim_tracks_checks(method: str, key: str) -> None:
    effect = example(method=method, claim=Claim.CAUSAL_IF)
    assert effect.claim == decide_claim(method, "single_event", ())
    check = Check(key, "pass")
    if method == "obs.ipw":
        from prodlift.study._observational import _sensitivity

        assert effect.with_checks(check).claim == Claim.ASSOCIATION
        check = _sensitivity(effect)
        assert decide_claim(method, "self_selected", (check,)) == Claim.CAUSAL_IF
    upgraded = effect.with_checks(check)
    assert upgraded.claim == Claim.CAUSAL_IF
    assert upgraded.with_checks(Check("bad", "fail", True)).claim == Claim.ASSOCIATION


def test_public_exports() -> None:
    assert lift.decide_claim is decide_claim
    assert (lift.Effect, lift.EffectTable, lift.Interval, lift.Claim, lift.Check) == (
        Effect,
        EffectTable,
        Interval,
        Claim,
        Check,
    )


@pytest.mark.parametrize("method,reference", [("holm", "holm"), ("bh", "fdr_bh"), ("by", "fdr_by")])
def test_adjust_reference(method: str, reference: str) -> None:
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.023, 0.01, 0.8, 0.01, 0.025])
    table = EffectTable(example(p_value=x) for x in p)
    adjusted = np.array([e.p_value for e in table.adjust(method)])
    np.testing.assert_allclose(adjusted, multipletests(p, method=reference)[1], atol=1e-14, rtol=0)
    assert np.all((p <= adjusted) & (adjusted <= 1))
    assert np.all(np.diff(adjusted[np.argsort(p)]) >= 0)


def test_holm_family_coverage() -> None:
    # Independent continuous nulls give exact coverage (1 - alpha / m) ** m.
    rng = np.random.default_rng(14)
    covered = 0
    for row in rng.uniform(size=(300, 5)):
        table = EffectTable(example(p_value=p) for p in row)
        covered += int(all(e.p_value > 0.05 for e in table.adjust()))
    assert 0.91 <= covered / 300 <= 0.985
    assert (300 - covered) / 300 <= 0.085


@pytest.mark.parametrize("kind", ["column", "axes", "timestamp", "meta"])
def test_json_pandas_types(kind: str) -> None:
    groups = pd.Categorical(["B"], categories=["B", "A"], ordered=True)
    stamp = pd.Timestamp("2026-01-02 12:34:56.123456789", tz="Europe/Berlin")
    axis = pd.CategoricalIndex(groups, name="group")
    frames = {
        "column": pd.DataFrame({"group": groups}),
        "axes": pd.DataFrame([[1]], index=axis, columns=axis),
        "timestamp": pd.DataFrame({"time": [stamp]}, index=pd.date_range(stamp, periods=1)),
    }
    if kind == "meta":
        result = Effect.from_json(example(meta={"groups": groups, "time": stamp}).to_json())
        pd.testing.assert_extension_array_equal(result.meta["groups"], groups)
        assert str(result.meta["time"].tz) == str(stamp.tz)
        assert result.meta["time"].value == stamp.value
    else:
        result = Effect.from_json(example(tables={"data": frames[kind]}).to_json())
        pd.testing.assert_frame_equal(result.tables["data"], frames[kind], check_index_type=True)


@pytest.mark.parametrize("kind", ["cut", "multi", "narrow", "duration", "complex"])
def test_json_table_roundtrip(kind: str) -> None:
    groups = pd.CategoricalIndex(["b", "a"], categories=["b", "a", "unused"], ordered=True)
    narrow = pd.Index([2, 1], dtype="int8")
    multi = pd.MultiIndex.from_arrays([groups, narrow], names=["group", "id"])
    durations = pd.timedelta_range("1ns", periods=2, freq="3ns")
    frames = {
        "cut": pd.DataFrame({"g": pd.cut([1, 2], 2)}),
        "multi": pd.DataFrame(np.eye(2), columns=multi, index=multi),
        "narrow": pd.DataFrame(np.eye(2), columns=narrow),
        "duration": pd.DataFrame({"t": [durations[0], pd.NaT]}, index=durations),
        "complex": pd.DataFrame({"z": np.array([1 + 2j, complex(inf, -3)], dtype="complex64")}),
    }
    expected = frames[kind]
    actual = Effect.from_json(example(tables={"data": expected}).to_json()).tables["data"]
    pd.testing.assert_frame_equal(actual, expected, check_index_type=True, check_column_type=True)


def test_read_original_table_format() -> None:
    payload = example().to_dict()
    payload["tables"] = {
        "data": {
            "$frame": {
                "index": [0],
                "columns": ["x"],
                "data": [[1]],
                "index_names": [None],
                "column_names": [None],
            },
            "types": ["int8"],
        }
    }
    actual = Effect.from_json(json.dumps(payload)).tables["data"]
    pd.testing.assert_frame_equal(actual, pd.DataFrame({"x": [1]}, dtype="int8"))


def test_json_period_and_duration() -> None:
    from datetime import timedelta

    data = pd.DataFrame({"missing": pd.Series([pd.NA, None], dtype=object)})
    data.index = pd.period_range("2024", periods=2, freq="M")
    meta = {"day": timedelta(days=2), "ns": np.timedelta64(3, "ns")}
    effect = example(tables={"path": data}, meta=meta)
    result = Effect.from_json(effect.to_json())
    pd.testing.assert_frame_equal(result.tables["path"], data)
    assert result.tables["path"].iloc[0, 0] is pd.NA
    assert result.tables["path"].iloc[1, 0] is None
    for key, original in meta.items():
        assert type(result.meta[key]) is type(original) and result.meta[key] == original


@pytest.mark.parametrize("unit", ["ns", "us", "D", "3h"])
@pytest.mark.parametrize("value", ["2026-01-01", "NaT"])
def test_datetime64_meta(value: str, unit: str) -> None:
    stamp = np.datetime64(value, unit)
    result = Effect.from_json(example(meta={"stamp": stamp}).to_json())
    restored = result.meta["stamp"]
    assert isinstance(restored, np.datetime64)
    assert restored.dtype == stamp.dtype
    assert restored.view("i8") == stamp.view("i8")


@pytest.mark.filterwarnings("error::FutureWarning")
def test_table_mixed_missing_values() -> None:
    table = EffectTable([example(), example(p_value=0.1, relative=Interval(0.2, 0.1, 0.3))])
    frame = table.to_frame()
    np.testing.assert_allclose(frame.p_value, [np.nan, 0.1])
    np.testing.assert_allclose(frame.relative, [np.nan, 0.2])
    assert frame.total.isna().all()


def test_numbers_print_without_numpy_wrappers() -> None:
    x = np.float64
    e = Effect(
        "did.two_by_two",
        "y",
        "ATT",
        Interval(x(2), x(0.5), x(3.5)),
        relative=Interval(0.1, x(0.0), x(0.2)),
        observed=x(5),
        counterfactual=x(3),
        se=x(0.75),
        p_value=x(0.01),
    )
    assert "np.float64" not in repr(e)
    numbers = [*e.absolute, *e.relative, e.observed, e.counterfactual, e.se, e.p_value]
    assert {type(v) for v in numbers} == {float}
    # Integers keep their short form in summaries.
    assert repr(Effect("obs.ipw", "y", "ATE", Interval(2, 0, 4)).absolute).count(".") == 0


@pytest.mark.parametrize(
    "interval,expected",
    [
        ((0.1, 0.096608, 0.10339), ["0.1000", "0.0966", "0.1034"]),
        ((1794.34, 400, 3200), ["1,800", "400", "3,200"]),
        ((2.5, 2.5, 2.5), ["2.5", "2.5", "2.5"]),
        ((1.23456789, -inf, inf), ["1.23457", "-∞", "∞"]),
    ],
)
def test_interval_digits(interval: tuple[float, float, float], expected: list[str]) -> None:
    assert list(_rounded(Interval(*interval), "en").values()) == expected
