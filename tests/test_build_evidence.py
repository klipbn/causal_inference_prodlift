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


def test_parallel_run_keeps_the_evidence(tmp_path: Path) -> None:
    scenarios = [
        "tests/coverage/test_sim.py::test_gaussian_series",
        "tests/coverage/test_experiment.py::test_unit_inference",
        "tests/coverage/test_factorial.py::test_randomized[cace]",
    ]
    rows = {}
    for jobs in ("0", "2"):
        path = tmp_path / jobs / "coverage.json"
        command = [sys.executable, "-m", "pytest", "-q", "-p", "tools.collect_evidence"]
        subprocess.run(
            [*command, "-n", jobs, *scenarios],
            env=dict(os.environ, PRODLIFT_RUNS="20", PRODLIFT_EVIDENCE=str(path)),
            check=False,
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["runs"] == 20 and not data["full"]
        # Duration is the only field that depends on the load.
        assert all(row.pop("seconds") > 0 for row in data["tests"])
        rows[jobs] = data["tests"], data["gaps"]
    assert len(rows["0"][0]) == 5 and rows["0"] == rows["2"]


def test_golden_measurements() -> None:
    rows = json.loads(Path("tools/evidence/golden.json").read_text(encoding="utf-8"))["tests"]
    budget = next(row for row in rows if row["scenario"].endswith("::test_period_and_total"))
    metric = budget["metrics"][0]
    assert metric["[e.absolute.value for e in table]"] == metric["expected"] == [5, -4, 1]
    for row in rows:
        if row["status"] == "passed":
            assert row["metrics"], row["scenario"]


def test_method_witness(tmp_path: Path) -> None:
    path = tmp_path / "coverage.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tools.collect_evidence",
            "tests/coverage/test_experiment.py::test_unit_inference[mean]",
        ],
        env=dict(os.environ, PRODLIFT_RUNS="300", PRODLIFT_EVIDENCE=str(path)),
        check=True,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    (row,) = data["tests"]
    assert row["methods"] == {"experiment.mean": 300}
    assert row["replications"] == 300
    assert row["seconds"] > 0
    assert data["audit"]["experiment.mean"]["kind"] == "95% CI"
    assert "experiment.ratio" not in row["methods"]
    from tools.coverage_audit import gaps

    link = "experiment.mean / test_experiment.py::test_unit_inference[mean]"
    assert link not in data["gaps"]
    assert "experiment.ratio / test_experiment.py::test_unit_inference[ratio]" in data["gaps"]
    for mutation in (
        {"methods": {"experiment.mean": 299}},
        {"methods": {"experiment.ratio": 300}},
        {"replications": 100},
        {"status": "skipped"},
        {"metrics": []},
        {"scenario": row["scenario"].replace("[mean]", "[ratio]")},
    ):
        assert link in gaps(data["audit"], [row | mutation], 300)

    report = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import json,sys; from build_evidence import render; print(render('coverage',json.load(sys.stdin)))",
        ],
        input=json.dumps(data),
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        cwd="tools",
        encoding="utf-8",
    )
    assert "experiment.mean=300" in report and "| 300 |" in report
    assert (
        "| `experiment.mean` | certified | 95% CI | `test_experiment.py::test_unit_inference[mean]` | observed |"
        in report
    )
    assert "**GAP**" in report


def test_audit_targets_collect() -> None:
    from tools.coverage_audit import matrix

    output = subprocess.check_output(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--color=no", "tests/coverage"],
        encoding="utf-8",
    )
    targets = {
        f"tests/coverage/{target}" for spec in matrix().values() for target in spec["required"]
    }
    assert not targets.difference(output.splitlines())
