"""Isolated performance checks. Run sequentially with pytest -qs -m slow."""

import json
import subprocess
import sys
import warnings
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

import prodlift as lift

CASES = ("200000", "2000000", "20000000", "sc", "backtest")


@pytest.mark.parametrize(("lang", "word"), [("en", "aggregate"), ("ru", "агрегир")])
def test_early_advice(monkeypatch: pytest.MonkeyPatch, lang: str, word: str) -> None:
    from prodlift.core import _panel

    panel = _panel_input(200)
    monkeypatch.setattr(lift.options, "lang", lang)
    monkeypatch.setattr(_panel, "LARGE_ROWS", 200)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match=word):
            _panel_input(200)
        with pytest.raises(UserWarning, match=word):
            lift.did.att_gt(panel)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_budget(case: str) -> None:
    raw = subprocess.check_output([sys.executable, "-I", __file__, case], text=True)
    print(case, raw)
    result = json.loads(raw)
    if case.isdigit():
        assert result["att"] == pytest.approx(1, abs=0.02)
        assert result["bytes"] == int(case) * 32
        if case == "2000000":
            assert result["seconds"] <= 5
        if case == "20000000":
            assert result["rss"] < 5 * result["bytes"] or result["advice"]
    elif case == "sc":
        assert result["units"] == 39
        assert result["p"] == 3 / 39
        assert result["seconds"] <= 1
    else:
        assert result["assignments"] == 200
        assert result["seconds"] <= 15


@pytest.mark.slow
def test_import_budget() -> None:
    times = _imports()
    assert times["prodlift"] <= 1.3 * times["pandas"]


def _imports() -> dict[str, float]:
    times = {name: [] for name in ("pandas", "prodlift")}
    for _ in range(5):
        for name, samples in times.items():
            code = f"""
import sys, time
start = time.perf_counter()
import {name}
print(time.perf_counter() - start)
assert not {{"scipy.stats", "matplotlib", "sklearn"}}.intersection(sys.modules)
"""
            samples.append(float(subprocess.check_output([sys.executable, "-I", "-c", code])))
    print(times)
    return {name: median(samples) for name, samples in times.items()}


def _panel_input(rows: int) -> lift.Panel:
    i, t = np.repeat(np.arange(rows // 10), 10), np.tile(np.arange(10), rows // 10)
    g = np.choose(i % 4, [0, 3, 5, 7])
    y = np.random.default_rng(0).normal(size=i.size) + ((g > 0) & (t >= g))
    frame = pd.DataFrame({"i": i, "t": t, "g": g, "y": y}, copy=False)
    return lift.Panel(frame, "i", "t", "y", cohort="g")


def _measure(case: str, profile: bool) -> dict[str, float]:
    import cProfile
    import pstats

    if case.isdigit():
        panel = _panel_input(int(case))
        att_gt = lift.did.att_gt
    elif case == "sc":
        df = lift.data.load("prop99")
        df["g"] = np.where(df.State == "California", 1989, 0)
        panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
        assert panel.arrays().Y.shape == (39, 31)
        sc = lift.synth.sc
    else:
        panel = lift.sim.panel(n=40, periods=60, treated=1, staggered=False, effect=0).data
        df = panel.data.assign(g=0)
        panel = lift.Panel(df, "unit", "t", "y", cohort="g")
        assert panel.arrays().Y.shape == (40, 60)
        backtest = lift.design.backtest

    size = int(panel.data.memory_usage(index=False, deep=True).sum())
    profiler = cProfile.Profile()
    if profile:
        profiler.enable()
    start = perf_counter()
    if case.isdigit():
        effect = att_gt(panel)
    elif case == "sc":
        effect = sc(panel, inference="placebo")
    else:
        replay = backtest(panel, "synth.sdid", 6, effects=(0,), max_runs=200, min_pre=30)
    seconds = perf_counter() - start
    if profile:
        profiler.disable()
        pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(15)
    result = {"seconds": seconds, "bytes": size}
    if case.isdigit():
        result["att"] = float(effect.absolute.value)
    elif case == "sc":
        result.update(units=int(effect.tables["placebo"].unit.nunique()), p=float(effect.p_value))
    else:
        assert np.isfinite(replay.runs[["estimate", "p_value"]]).all().all()
        result["assignments"] = len(replay.runs.drop_duplicates(["start", "treated"]))
    return result


def _peak_bytes() -> int:
    if sys.platform == "win32":
        import ctypes as ct

        class Counters(ct.Structure):
            _fields_ = [
                ("size", ct.c_ulong),
                ("faults", ct.c_ulong),
                ("peak_working_set", ct.c_size_t),
                ("remaining", ct.c_size_t * 7),
            ]

        counters = Counters()
        process = ct.windll.kernel32.GetCurrentProcess
        process.restype = ct.c_void_p
        if not ct.windll.psapi.GetProcessMemoryInfo(
            ct.c_void_p(process()), ct.byref(counters), ct.sizeof(counters)
        ):
            raise ct.WinError()
        return int(counters.peak_working_set)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


if __name__ == "__main__":
    if sys.argv[1] == "imports":
        print(_imports())
        sys.exit(0)

    assert sys.argv[1] in CASES
    from prodlift.core.i18n import tr

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        metrics = _measure(sys.argv[1], "--profile" in sys.argv)
    messages = {str(w.message) for w in caught}
    metrics["advice"] = all(
        tr("data.large_panel", rows=20_000_000, operation=op) in messages
        for op in ("Panel", "did.att_gt")
    )
    metrics["rss"] = _peak_bytes()
    print(json.dumps(metrics))
