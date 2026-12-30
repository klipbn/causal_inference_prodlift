import runpy
from pathlib import Path


def test_nsw_report(golden):
    demo = runpy.run_path(str(Path(__file__).parents[2] / "examples/nsw.py"))
    naive, balanced, trial, report = demo["compare"]()
    ref = golden("observational.nsw")
    print(naive, balanced, trial)
    assert round(naive) == round(ref["cps_naive"])
    assert round(balanced) == round(ref["entropy_balancing_att"])
    assert round(trial) == round(ref["experiment"][0])
    assert "baseline earnings" in report and "hidden" in report and "CPS" in report
