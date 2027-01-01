"""Opt-in pytest plugin for golden and coverage runs, serial or with pytest-xdist."""

import ast
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Any

import pytest

_rows: dict[str, dict[str, Any]] = {}
_order: list[str] = []


def clean(value: Any) -> Any:
    """Keep numbers at native precision, including arrays and grouped summaries."""
    if is_dataclass(value) and not isinstance(value, type):
        return clean(asdict(value))
    if hasattr(value, "to_dict"):
        return clean(value.to_dict())
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (float, int, str, type(None))):
        return value
    return getattr(value, "__name__", type(value).__name__)


def labels(path: Path) -> dict[int, list[str]]:
    """Name existing diagnostics by their expressions without parsing rounded stdout."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        call.lineno: [ast.unparse(arg) for arg in call.args]
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "print"
    }


@cache
def audit_matrix() -> dict[str, Any]:
    from tools.coverage_audit import matrix

    return matrix()


@cache
def monitored() -> dict[Any, str]:
    from tools.coverage_audit import implementations

    return implementations(audit_matrix())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Any:
    row: dict[str, Any] = {"scenario": item.nodeid, "metrics": [], "status": "not run"}
    _rows[item.nodeid] = row
    names = labels(item.path)

    def record(*args: Any, **kwargs: Any) -> None:
        print(*args, **kwargs)
        keys = names.get(sys._getframe(1).f_lineno, [])
        if len(keys) != len(args) or len(set(keys)) != len(keys):
            keys = [f"value{i}" for i in range(len(args))]
        row["metrics"].append(clean(dict(zip(keys, args, strict=True))))

    # Scope interception to the test module. Library output is never evidence.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(item.module, "print", record, raising=False)
        if Path(os.environ["PRODLIFT_EVIDENCE"]).stem != "coverage":
            yield
            return
        from tools.coverage_audit import replications, trace_calls

        runs = int(os.getenv("PRODLIFT_RUNS", "300"))
        start = perf_counter()
        with trace_calls(monitored()) as calls:
            yield
        row.update(
            seconds=round(perf_counter() - start, 4),
            methods=dict(sorted(calls.items())),
            replications=replications(item.nodeid, runs)
            if row["status"] in ("passed", "xfail")
            else None,
        )


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: object | None) -> None:
    """Gather a parallel worker's rows. A crashed worker leaves the run incomplete."""
    if payload := getattr(node, "workeroutput", {}).get("evidence"):
        data = json.loads(payload)
        _rows.update(data["rows"])
        _order[:] = data["order"]


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    # Only the process that ran the test holds its measurements.
    if (row := _rows.get(report.nodeid)) is None:
        return
    if report.when == "call" or not report.passed:
        row["status"] = report.outcome
    if hasattr(report, "wasxfail"):
        row.update(status="xfail" if report.skipped else "xpass", reason=report.wasxfail)
    elif report.skipped and isinstance(report.longrepr, tuple):
        row["reason"] = report.longrepr[2].splitlines()[0]
    elif report.failed:
        # Do not publish exception messages containing local paths or network details.
        row["reason"] = f"{report.when} failed"
    for key, value in report.user_properties:
        if key == "reference":
            row.setdefault("references", {})[value[0]] = value[1]


def complete_collection(targets: list[str]) -> bool:
    """Compare executed IDs with a fresh collection free of command-line filters."""
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PRODLIFT_EVIDENCE", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--color=no", *targets],
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    ids = [
        line for line in result.stdout.splitlines() if line.startswith("tests/") and "::" in line
    ]
    return result.returncode == 0 and bool(ids) and sorted(ids) == sorted(_rows)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    worker = getattr(session.config, "workeroutput", None)
    if worker is not None:
        order = [item.nodeid for item in session.items]
        worker["evidence"] = json.dumps({"rows": _rows, "order": order})
        return
    if exitstatus not in (0, 1) or session.testscollected != len(_rows):
        return
    rows = [_rows[key] for key in _order or _rows]
    path = Path(os.environ["PRODLIFT_EVIDENCE"])
    versions = {"Python": platform.python_version()}
    for package in (
        "prodlift",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "econml",
        "causalml",
        "stochtree",
        "causalpy",
        "pyfixest",
        "causal-learn",
        "linearmodels",
        "statsmodels",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "absent"
    runs = int(os.getenv("PRODLIFT_RUNS", "0")) if path.stem == "coverage" else None
    expected = ["tests/sim/test_coverage.py", "tests/coverage"] if runs else ["tests/golden"]
    full = (
        session.config.args == expected
        and not session.config.option.deselect
        and not session.config.option.keyword
        and not session.config.option.markexpr
        and runs in (None, 2000)
        and complete_collection(expected)
    )
    data = {
        "date": datetime.now(UTC).date().isoformat(),
        "versions": versions,
        "runs": runs,
        "full": full,
        "tests": rows,
    }
    if runs:
        from tools.coverage_audit import gaps

        data["audit"] = audit_matrix()
        missing = gaps(audit_matrix(), rows, runs)
        data["gaps"] = missing
        if full and missing:
            reporter = session.config.pluginmanager.get_plugin("terminalreporter")
            if reporter:
                reporter.write_sep("=", "Missing method evidence")
                for gap in missing:
                    reporter.write_line(gap)
            skipped = {
                r["scenario"].removeprefix("tests/coverage/")
                for r in rows
                if r["status"] == "skipped"
            }
            if any(gap.split(" / ", 1)[1] not in skipped for gap in missing):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)
