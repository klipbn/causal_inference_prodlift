"""Exercise public defaults, registry and bilingual summaries together."""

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


@pytest.mark.parametrize("name", lift.synth.__all__ + lift.series.__all__)
def test_inference_summary(name: str) -> None:
    rng = np.random.default_rng(481)
    i, t = np.indices((12, 30)).reshape(2, -1)
    df = pd.DataFrame({"i": i, "t": t, "y": rng.normal(size=i.size), "g": np.where(i == 0, 24, 0)})
    panel = lift.Panel(df, "i", "t", "y", cohort="g")
    if name in lift.series.__all__:
        s = lift.Series(pd.DataFrame({"t": range(110), "y": rng.normal(size=110)}), "t", "y", 106)
        results = [getattr(lift.series, name)(s, *([Mean()] if name == "counterfactual" else []))]
    elif name == "multi_outcome":
        results = list(lift.synth.multi_outcome([panel, panel]))
    else:
        results = [getattr(lift.synth, name)(panel)]
    for e in results:
        floor = {"sc": 1 / 12, "sdid": 1 / 12, "forward": 1 / 12, "factor": 0.001}.get(
            name, 0.0 if name in lift.series.__all__ else None
        )
        assert e.meta["min_p_value"] == floor
        if floor is None:
            assert e.inference == "none" and e.p_value is None
            assert "Point estimate only" in e.summary("en")
            assert "Только точечная" in e.summary("ru")
        else:
            assert e.inference != "none" and floor <= e.p_value <= 1
            assert f"Minimum p-value {floor:.5g}" in e.summary("en")
            assert f"Минимальное p-значение {floor:.5g}" in e.summary("ru")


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
        assert f"Minimum p-value {floor:.5g}" in e.summary("en")
        assert f"Минимальное p-значение {floor:.5g}" in e.summary("ru")
    single = lift.Panel(
        df[df.i < 2].assign(g=lambda d: np.where(d.i == 0, 24, 0)), "i", "t", "y", cohort="g"
    )
    assert "Point estimate only" in lift.synth.sc(single).summary("en")


def test_structural_warning() -> None:
    df = pd.DataFrame({"t": range(40), "y": np.random.default_rng(23).normal(size=40)})
    s = lift.Series(df, "t", "y", 30)
    e = lift.series.structural(s, "trend")
    assert "unverified" in e.summary("en")
    assert "не подтверждено" in e.summary("ru")
    assert "Student" in lift.series.structural(s, "fixed").summary("en")


def test_placebo_boundary() -> None:
    from prodlift.synth.sdid import _inference

    scores = np.arange(1.0, 40.0)
    interval, _, p, _ = _inference(38.5, scores, "placebo", 0.95)
    assert p == 0.05 and interval.low <= 0
    interval, _, p, _ = _inference(39.5, scores, "placebo", 0.95)
    assert p < 0.05 and interval.low > 0
