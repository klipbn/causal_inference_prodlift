"""Exercise public defaults, registry and bilingual summaries together."""

import re

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


class Mean:
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.mean = y.mean()

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.mean)


def test_exports() -> None:
    ids = set()
    for family in ("synth", "series"):
        registered = set(lift.methods(family).id)
        assert registered == {f"{family}.{name}" for name in getattr(lift, family).__all__}
        ids.update(registered)
    assert len(ids) == 14


def smallest_p(e: lift.Effect) -> float:
    """Read the floor of a rank test in both languages. A parametric test has none."""
    en = re.search(r"Minimum p-value ([\d.e-]+)", e.summary("en"))
    ru = re.search(r"Минимальное p-значение ([\d.e-]+)", e.summary("ru"))
    assert (en is None) == (ru is None)
    if en is None or ru is None:
        return 0.0
    assert en[1] == ru[1] != "0"
    return pytest.approx(float(en[1]), rel=1e-4)


@pytest.mark.parametrize("name", lift.synth.__all__ + lift.series.__all__)
def test_inference_summary(name: str) -> None:
    rng = np.random.default_rng(481)
    i, t = np.indices((12, 30)).reshape(2, -1)
    df = pd.DataFrame({"i": i, "t": t, "y": rng.normal(size=i.size), "g": np.where(i == 0, 24, 0)})
    panel = lift.Panel(df, "i", "t", "y", cohort="g")
    if name in lift.series.__all__:
        s = lift.Series(pd.DataFrame({"t": range(110), "y": rng.normal(size=110)}), "t", "y", 106)
        results = [
            getattr(lift.series, name)(s, **({"model": Mean()} if name == "counterfactual" else {}))
        ]
    elif name == "multi_outcome":
        results = list(lift.synth.multi_outcome([panel, panel]))
    else:
        results = [getattr(lift.synth, name)(panel)]
    for e in results:
        floor = {"sc": 1 / 12, "sdid": 1 / 12, "forward": 1 / 12, "factor": 0.001}.get(
            name, 0.0 if name in lift.series.__all__ else 1 / 12
        )
        assert e.meta["min_p_value"] == floor
        assert lift.method(e.method).inference == e.inference.partition(":")[0]
        assert e.inference != "none" and floor <= e.p_value <= 1
        assert smallest_p(e) == floor
        if name in REFITS:
            assert e.absolute.low <= e.absolute.value <= e.absolute.high
            assert e.inference == "refit_placebo"
            assert "refit_placebo" in lift.method(e.method).assumptions
            assert "refit" in e.summary("en")
            assert "плацебо" in e.summary("ru")
            assert e.checks[-1].statistic == floor
            assert f"p = {e.p_value:.5g}" in e.summary("en")
            assert "p < 0,05" in e.summary("ru")
            assert e.meta["tier"] == lift.method(e.method).tier


REFITS = (
    "augmented",
    "penalized",
    "multi_outcome",
    "staggered",
    "matrix_completion",
    "trop",
    "robust",
)


@pytest.mark.parametrize("name", REFITS)
def test_refit_api(name: str) -> None:
    from inspect import Parameter, signature

    fn = getattr(lift.synth, name)
    args = list(signature(fn).parameters.values())[1:]
    assert all(x.kind == Parameter.KEYWORD_ONLY for x in args)
    i, t = np.indices((7, 6)).reshape(2, -1)
    df = pd.DataFrame(
        {
            "i": i,
            "t": t,
            "y": np.random.default_rng(17).normal(size=i.size),
            "g": np.where(i == 0, 4, 0),
        }
    )
    panel = lift.Panel(df, "i", "t", "y", cohort="g")
    r = fn([panel, panel] if name == "multi_outcome" else panel, level=0.8, seed=3)
    e = r[0] if name == "multi_outcome" else r
    assert e.level == 0.8 and np.isfinite([e.absolute.low, e.absolute.high]).all()
    assert e.meta["min_p_value"] == 1 / 7
    assert (e.p_value < 0.2) == (not e.absolute.low <= 0 <= e.absolute.high)


def test_summary_states_p_value_without_standard_error() -> None:
    """The smallest reachable p-value alone reads like the result."""
    i, t = np.indices((25, 30)).reshape(2, -1)
    df = pd.DataFrame({"i": i, "t": t, "y": np.random.default_rng(8).normal(size=i.size)})
    p = lift.Panel(df.assign(g=np.where(i == 0, 24, 0)), "i", "t", "y", cohort="g")
    for fn in (lift.synth.sc, lift.synth.forward):
        e = fn(p)
        assert e.se is None and e.p_value > 0.1
        assert f", p = {e.p_value:.2g}" in e.summary("en").split("\n")[0]
        assert f", p = {e.p_value:.2g}".replace("0.", "0,") in e.summary("ru").split("\n")[0]


def test_alternative_inference() -> None:
    i, t = np.indices((12, 30)).reshape(2, -1)
    df = pd.DataFrame({"i": i, "t": t, "y": np.random.default_rng(22).normal(size=i.size)})
    for mode, floor in [
        ("conformal", 1 / 30),
        ("placebo_time", 1 / 19),
        ("time_split", 0.0),
        ("ttest", 0.0),
        ("bootstrap", 0.0),
        ("jackknife", 0.0),
    ]:
        sdid = mode in ("bootstrap", "jackknife")
        df["g"] = np.where(i < (3 if sdid else 1), 24, 0)
        p = lift.Panel(df, "i", "t", "y", cohort="g")
        e = lift.synth.sdid(p, inference=mode) if sdid else lift.synth.sc(p, inference=mode)
        assert e.inference == mode and e.meta["min_p_value"] == floor
        assert smallest_p(e) == floor
    single = lift.Panel(
        df[df.i < 2].assign(g=lambda d: np.where(d.i == 0, 24, 0)), "i", "t", "y", cohort="g"
    )
    assert "Point estimate only" in lift.synth.sc(single).summary("en")


def test_structural_warning() -> None:
    df = pd.DataFrame({"t": range(40), "y": np.random.default_rng(23).normal(size=40)})
    s = lift.Series(df, "t", "y", 30)
    e = lift.series.structural(s, level="trend")
    assert "unverified" in e.summary("en")
    assert "не подтверждено" in e.summary("ru")
    assert "Student" in lift.series.structural(s, level="fixed").summary("en")


def test_placebo_boundary() -> None:
    from prodlift.synth.sdid import _inference

    scores = np.arange(1.0, 40.0)
    interval, _, p, _ = _inference(38.5, scores, "placebo", 0.95)
    assert p == 0.05 and interval.low <= 0
    interval, _, p, _ = _inference(39.5, scores, "placebo", 0.95)
    assert p < 0.05 and interval.low > 0


@pytest.mark.parametrize("family", ["synth", "series"])
def test_signatures(family: str) -> None:
    from inspect import Parameter, signature

    module = getattr(lift, family)
    for name in module.__all__:
        params = signature(getattr(module, name)).parameters
        assert all(p.kind == Parameter.KEYWORD_ONLY for p in list(params.values())[1:]), name
        assert params["seed"].default == 0
        assert params["level"].default == ("local" if name == "structural" else 0.95)


def test_joint_placebo_and_missing() -> None:
    i, t = np.indices((6, 6)).reshape(2, -1)
    rng = np.random.default_rng(43)
    df = pd.DataFrame(
        {
            "i": i,
            "t": t,
            "y": rng.normal(size=i.size),
            "z": rng.normal(size=i.size),
            "g": np.where(i == 0, 4, 0),
        }
    )
    panels = [lift.Panel(df, "i", "t", key, cohort="g") for key in ("y", "z")]
    joint = lift.synth.multi_outcome(panels)
    donor = df[df.i > 0].assign(g=lambda d: np.where(d.i == 1, 4, 0))
    trial = lift.synth.multi_outcome(
        [lift.Panel(donor, "i", "t", key, cohort="g") for key in ("y", "z")]
    )
    for e, r in zip(joint, trial, strict=True):
        assert e.tables["placebos"].att.iloc[0] == pytest.approx(r.absolute.value)
    holes = df[~((i == 2) & (t == 1))]
    r = lift.synth.robust(lift.Panel(holes, "i", "t", "y", cohort="g"))
    assert r.meta["min_p_value"] == 1 / 5
    sparse = df[~((i > 1) & (t == 1))]
    r = lift.synth.robust(lift.Panel(sparse, "i", "t", "y", cohort="g"))
    assert r.claim == "association" and r.p_value is None
    assert r.checks[0].id == "refit.short"


def test_registry_inference() -> None:
    for name in REFITS:
        assert lift.method("synth." + name).inference == "refit_placebo"


def test_series_confidence() -> None:
    df = pd.DataFrame({"t": np.arange(30), "y": np.random.default_rng(17).normal(size=30)})
    s = lift.Series(df, "t", "y", 25)
    for fn, options in [
        (lift.series.its, {}),
        (lift.series.counterfactual, {"model": Mean()}),
        (lift.series.structural, {"level": "fixed"}),
    ]:
        key = "confidence" if fn == lift.series.structural else "level"
        e = fn(s, **options)
        narrow = fn(s, **options, **{key: 0.8})
        assert narrow.level == 0.8 and e.absolute.high > narrow.absolute.high


def test_staged_placebo_uses_launch_mask() -> None:
    i, t = np.indices((8, 10)).reshape(2, -1)
    g = np.where(i == 0, 4, np.where(i == 1, 6, 0))
    y = np.random.default_rng(229).normal(size=i.size)
    frame = pd.DataFrame({"i": i, "t": t, "g": g, "y": y})

    def estimate(y: np.ndarray) -> lift.Effect:
        panel = lift.Panel(
            frame.assign(y=y), "i", "t", "y", cohort="g", cohort_meaning="includes_launch"
        )
        return lift.synth.robust(panel, rank=1, seed=18, level=0.8)

    e = estimate(y)
    shifted = estimate(y + 100 * ((i < 2) & (t == g)) + 3 * ((i < 2) & (t > g)))
    assert shifted.absolute.value == pytest.approx(e.absolute.value + 3)
    assert shifted.absolute.low == pytest.approx(e.absolute.low + 3)
    assert shifted.meta["min_p_value"] == 1 / 7
    pd.testing.assert_frame_equal(e.tables["placebos"], shifted.tables["placebos"])


@pytest.mark.parametrize("scale", [1.0, 1e-12, 1e12])
def test_constant_outcomes_do_not_reject(scale: float) -> None:
    i, t = np.indices((21, 6)).reshape(2, -1)
    y = np.where(t >= 4, 100, np.random.default_rng(189).normal(size=t.size))
    frame = pd.DataFrame({"i": i, "t": t, "y": y * scale, "g": np.where(i == 0, 4, 0)})
    panel = lift.Panel(frame, "i", "t", "y", cohort="g")
    for e in lift.synth.multi_outcome([panel, panel]):
        assert e.p_value == 1
        assert e.absolute.low <= 0 <= e.absolute.high


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("name", ["sc", "robust", "its"])
def test_roundoff_null(name: str, scale: float) -> None:
    if name == "its":
        data = pd.DataFrame({"t": range(80), "y": 100.0 * scale})
        e = lift.series.its(lift.Series(data, "t", "y", 22))
        assert e.tables["coefficients"].coef.iloc[0] == 100.0 * scale
        assert e.observed == e.counterfactual
    else:
        i, t = np.indices((21, 30)).reshape(2, -1)
        y = np.where(t >= 24, 100.0, np.random.default_rng(20).normal(size=i.size))
        if name == "robust":
            y.fill(1.0 if scale == 1e12 else 7.3)
        frame = pd.DataFrame({"i": i, "t": t, "y": y * scale, "g": np.where(i == 0, 24, 0)})
        e = getattr(lift.synth, name)(lift.Panel(frame, "i", "t", "y", cohort="g"))
    assert e.p_value == 1
    assert e.absolute.value == 0
    if name != "sc":
        assert e.absolute.low <= 0 <= e.absolute.high


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_robust_shared_path_ranks(scale: float) -> None:
    i, t = np.indices((21, 30)).reshape(2, -1)
    y = (7.3 + np.sin(t)) * scale
    frame = pd.DataFrame({"i": i, "t": t, "y": y, "g": np.where(i == 0, 24, 0)})
    e = lift.synth.robust(lift.Panel(frame, "i", "t", "y", cohort="g"))
    assert e.p_value == 1
    assert e.absolute.low <= 0 <= e.absolute.high


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("name", ["robust", "sdid", "trop"])
def test_refit_roundoff_boundary(scale: float, name: str) -> None:
    i, t = np.indices((21, 30)).reshape(2, -1)
    frame = pd.DataFrame({"i": i, "t": t, "g": np.where(i == 0, 24, 0)})

    def shifted(delta: float) -> lift.Effect:
        y = scale + delta * ((i == 0) & (t >= 24))
        return getattr(lift.synth, name)(lift.Panel(frame.assign(y=y), "i", "t", "y", cohort="g"))

    tied = shifted(np.spacing(scale))
    assert tied.p_value == 1 and tied.absolute.low <= 0
    signal = shifted(scale / 100)
    assert signal.p_value == 1 / 21 and signal.absolute.low > 0


def test_refit_resolution_excludes_launch() -> None:
    i, t = np.indices((21, 30)).reshape(2, -1)
    y = np.where((i == 0) & (t == 24), 1e20, 1.0 + ((i == 0) & (t > 24)))
    frame = pd.DataFrame({"i": i, "t": t, "y": y, "g": np.where(i == 0, 24, 0)})
    panel = lift.Panel(frame, "i", "t", "y", cohort="g", cohort_meaning="includes_launch")
    e = lift.synth.robust(panel)
    assert e.p_value == 1 / 21 and e.absolute.low > 0


@pytest.mark.parametrize("name", ["factor", "sdid", "matrix_completion"])
@pytest.mark.parametrize("baseline", [7.3e-12, 7.3, 1e12])
def test_constant_panel_and_shift(name: str, baseline: float) -> None:
    i, t = np.indices((21, 30)).reshape(2, -1)
    frame = pd.DataFrame({"i": i, "t": t, "g": np.where(i == 0, 24, 0)})
    for shift in (0.0, baseline / 100):
        frame["y"] = baseline + shift * ((i == 0) & (t >= 24))
        e = getattr(lift.synth, name)(lift.Panel(frame, "i", "t", "y", cohort="g"))
        assert e.absolute.value == (baseline + shift) - baseline
        assert e.p_value == (e.meta["min_p_value"] if shift else 1)
        assert e.absolute.low == e.absolute.high == e.absolute.value
        if name == "factor":
            assert e.meta["factors"] == 0


@pytest.mark.parametrize("mode", ["bootstrap", "jackknife", "placebo"])
def test_sdid_constant_unit_offsets(mode: str) -> None:
    i, t = np.indices((25, 30)).reshape(2, -1)
    y = (i + 1.3) * 1e12
    frame = pd.DataFrame({"i": i, "t": t, "y": y, "g": np.where(i < 5, 24, 0)})
    e = lift.synth.sdid(lift.Panel(frame, "i", "t", "y", cohort="g"), inference=mode)
    assert e.absolute.value == e.se == 0
    assert e.p_value == 1


@pytest.mark.parametrize("name", ["sdid", "trop", "matrix_completion", "factor"])
@pytest.mark.parametrize("scale,offset", [(1.0, 0.0), (-1e-12, 0.0), (1e12, 0.0), (-1.0, 1e8)])
def test_shared_seasonal_path(name: str, scale: float, offset: float) -> None:
    i, t = np.indices((23, 27)).reshape(2, -1)
    frame = pd.DataFrame({"i": i, "t": t, "g": np.where(i == 0, 21, 0)})
    base = offset + scale * (3.17 * (1 + 0.1 * np.sin(t)))
    for delta in (0.0, 0.03 * scale):
        frame["y"] = base + delta * ((i == 0) & (t >= 21))
        e = getattr(lift.synth, name)(lift.Panel(frame, "i", "t", "y", cohort="g"))
        if delta:
            assert e.absolute.value == pytest.approx(delta, abs=np.spacing(abs(base).max()))
            assert e.p_value == e.meta["min_p_value"]
            assert e.absolute.low * e.absolute.high > 0
        else:
            assert e.absolute.value == 0
            assert e.p_value == 1
            assert e.absolute.low <= 0 <= e.absolute.high
