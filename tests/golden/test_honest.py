from collections.abc import Callable
from typing import Any

import numpy as np

import prodlift as lift


def _panel() -> lift.Panel:
    d = lift.data.load("ehec").astype({"year": int})
    d = d[(d.year < 2016) & (d.yexp2 != 2015)].astype({"year": int, "stfips": str, "dins": float})
    d["g"] = np.where(d.yexp2 == 2014, 2014, 0)
    return lift.Panel(d, "stfips", "year", "dins", cohort="g")


def test_att_gt_universal() -> None:
    e = lift.did.att_gt(_panel(), aggregate="event", base="universal")
    result = lift.did.honest(e)
    bounds = result.table.loc[result.table.m == 2, ["low", "high"]]
    expected = [[-1.7e-05, 0.087467]]
    print(bounds, expected)
    np.testing.assert_allclose(bounds, expected, atol=1e-6, rtol=0)


def test_honest(golden: Callable[[str], Any]) -> None:
    e = lift.did.twfe(_panel(), event=True)
    path = e.tables["event"]
    ref = golden("honest")
    for key, col in [("betahat", "att"), ("se", "se")]:
        np.testing.assert_allclose(path[col], ref[key], atol=1e-6, rtol=0)
    for key, values in ref["published_R_HonestDiD_2014"].items():
        result = lift.did.honest(e, kind=key.split("_")[0], m=tuple(map(float, values)))
        bounds = result.table[["low", "high"]].to_numpy()
        gap = np.max(abs(bounds - np.array(list(values.values()))))
        print(key, gap)
        assert gap <= 0.001
        assert result.breakdown == min(result.table.loc[result.table.low <= 0, "m"])
        if key.startswith("smooth"):
            row = path[path.event == 0].iloc[0]
            assert bounds[0, 1] - bounds[0, 0] <= row.high - row.low


def test_honest_benchmark(capsys) -> None:
    import runpy
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "tools" / "bench_honest.py"
    runpy.run_path(str(script), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    for line in lines:
        kind, _, breakdown = line.split()
        print(kind, breakdown)
    assert [line.split()[0] for line in lines] == [
        "relative",
        "smoothness",
    ]
