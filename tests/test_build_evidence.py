"""Exercise the evidence pipeline with real simulation and reference checks."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_scenario_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "new" / "coverage.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tools.collect_evidence",
            "tests/coverage/test_sim.py::test_gaussian_series",
        ],
        env=dict(os.environ, PRODLIFT_RUNS="300", PRODLIFT_EVIDENCE=str(path)),
        check=True,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["runs"] == 300 and not data["full"]
    (row,) = data["tests"]
    assert row["status"] == "passed"
    assert 0.91 <= row["metrics"][0]["coverage"] <= 0.985


def test_rebuild(tmp_path: Path) -> None:
    for _ in range(2):
        subprocess.run(
            [sys.executable, "tools/build_evidence.py", "--out", str(tmp_path)], check=True
        )
        for name in ("coverage", "golden", "crosscheck"):
            file = f"{name}.md"
            assert (tmp_path / file).read_bytes() == (Path("docs/evidence") / file).read_bytes()
    assert "T8.3" in (tmp_path / "golden.md").read_text(encoding="utf-8")
    assert "T7.3" in (tmp_path / "coverage.md").read_text(encoding="utf-8")
    assert "1.041e-06" in (tmp_path / "crosscheck.md").read_text(encoding="utf-8")


def test_known_failures_keep_measurements() -> None:
    evidence = Path("tools/evidence")
    for name, scenario, count in (
        ("coverage", "test_single_market_power", 2),
        ("golden", "test_entropy_nsw_golden_att", 1),
    ):
        snapshot = json.loads((evidence / f"{name}.json").read_text(encoding="utf-8"))
        failures = [row for row in snapshot["tests"] if scenario in row["scenario"]]
        assert len(failures) == count
        for row in failures:
            assert row["status"] == "xfail"
            metric = row["metrics"][0]
            if name == "coverage":
                assert 0 <= metric["power"] <= 0.5
            else:
                assert abs(metric["effect.absolute.value"] - metric["target"]) > 1e-4
        for row in snapshot["tests"]:
            if row["status"] == "skipped":
                assert row["reason"]


def test_filtered_collection_is_partial(tmp_path: Path) -> None:
    path = tmp_path / "new" / "coverage.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tools.collect_evidence",
            "tests/sim/test_coverage.py",
            "tests/coverage",
            "-o",
            "python_files=test_contract_ratio.py",
        ],
        env=dict(os.environ, PRODLIFT_RUNS="2000", PRODLIFT_EVIDENCE=str(path)),
        check=True,
    )
    assert not json.loads(path.read_text(encoding="utf-8"))["full"]


def test_golden_measurements() -> None:
    rows = json.loads(Path("tools/evidence/golden.json").read_text(encoding="utf-8"))["tests"]
    budget = next(row for row in rows if row["scenario"].endswith("::test_period_and_total"))
    metric = budget["metrics"][0]
    assert metric["[e.absolute.value for e in table]"] == metric["expected"] == [5, -4, 1]
    for row in rows:
        if row["status"] == "passed":
            assert row["metrics"], row["scenario"]
