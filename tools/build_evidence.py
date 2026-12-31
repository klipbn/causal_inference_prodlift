"""Rebuild evidence offline from versioned results, without rerunning estimators."""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from crosscheck_report import report

SOURCE = Path(__file__).with_name("evidence")
DESTINATION = SOURCE.parents[1] / "docs/evidence"


def display(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.9g}"
    if isinstance(value, list):
        return "[" + ", ".join(display(v) for v in value) + "]"
    if isinstance(value, dict):
        return ", ".join(str(v) if k == repr(v) else f"{k}={display(v)}" for k, v in value.items())
    return str(value)


def cell(text: str) -> str:
    return "`" + " ".join(text.split()).replace("|", r"\|").replace("`", "'") + "`"


def result(row: dict[str, Any]) -> str:
    status = row["status"]
    label = {
        "xfail": "**FAIL (expected)**",
        "failed": "**FAIL**",
        "xpass": "**unexpected pass**",
        "skipped": "**SKIP**",
    }.get(status, status)
    reason = row.get("reason", "")
    if "test_entropy_nsw_golden_att" in row["scenario"] and status == "xfail":
        reason = "T8.3 · " + reason
    return label + (" " + cell(reason) if reason else "")


def measurements(row: dict[str, Any]) -> list[str]:
    """Keep each method in a grouped simulation on its own line."""
    lines = []
    for metric in row["metrics"]:
        stats = metric.get("stats")
        if isinstance(stats, dict) and stats and all(isinstance(x, dict) for x in stats.values()):
            for name, values in pd.DataFrame(stats).iterrows():
                lines.append(cell(f"{name} · {display(values.to_dict())}"))
        else:
            lines.append(cell(display(metric)))
    return lines or ["—"]


def coverage_index(data: dict[str, Any]) -> list[str]:
    """Render the recorded contract offline, even when dependencies are absent."""
    gaps = set(data["gaps"])
    total = sum(r["seconds"] for r in data["tests"])
    lines = [
        "## Method audit",
        "",
        f"{len(data['audit'])} registered methods · {len(gaps)} missing or failed links · {total:.1f} s summed test time.",
        "",
        (
            "A link requires a passing case, a measurement and calls to the named implementation. "
            "The table below reports repetitions per condition and actual calls separately. "
            "Plans, vectorized transports, simulator runs and conditional predictions can reuse one fit. "
            "The experimental forest accuracy check uses 100 training sets. Selection uses 100 heterogeneous sets and the run setting for the null."
        ),
        "",
        (
            "At 2,000 repetitions the 95% coverage range is 0.935–0.965, size ≤ 0.065 and absolute bias ≤ 0.1 SE. "
            "Conservative procedures have no upper coverage limit. "
            "A passing test can demonstrate a limitation. See the counterexamples below."
        ),
        "",
        "| Method | Tier | Check | Required scenario | Evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, item in data["audit"].items():
        for path, kind in item["required"].items():
            status = "**GAP**" if f"{name} / {path}" in gaps else "observed"
            lines.append(f"| {cell(name)} | {item['tier']} | {kind} | {cell(path)} | {status} |")
    return [
        *lines,
        "",
        "## Scenarios",
        "",
        (
            "Calls include controls and nested estimators. Only the links above count toward the method audit. "
            "A dash in repetitions denotes an identity or an incomplete check. "
            "The single-market size and power tests share draws."
        ),
        "",
    ]


def limitation(name: str) -> str:
    for key, note in {
        "test_wild_unequal": "Eight unequal clusters, fixed assignment. **FAIL calibration** for Webb alone. Webb + exact uses conservative bounds.",
        "test_stress[four_clusters]": "No resolution at 5%, unbounded exact intervals",
        "test_robustness[True-True": "Both nuisance models wrong, undercoverage expected",
        "test_iv[True-": "Weak instrument, Wald undercoverage expected, use AR",
        "test_hidden": "Hidden confounding, ordinary interval misses",
        "test_predictive": "Conditional on one fitted history",
        "test_monitoring": "Public first look on every path, subsequent looks use the interval kernel",
        "test_seasonal_placebo": "Pooled factorial grid, eight cells cycled in order",
        "test_refits": "Pooled AR(0) and AR(0.7), alternating draws",
        "test_sim_panel": "One panel, scheduled placebo windows per effect",
        "test_split_ar": "Conservative time split, inspect interval width",
        "test_small_groups": "Segment family errors and shrinkage only, no posterior CI claim",
        "test_control_selection": "Naive selection inflates false positives",
        "test_unit_inference[ratio]": "Naive row analysis ignores repeated units",
        "test_forward_null": "Naive time test ignores donor selection",
    }.items():
        if key in name:
            return note
    return ""


def render(kind: str, data: dict[str, Any]) -> str:
    if kind == "crosscheck":
        return report(pd.DataFrame(data["rows"]), data["date"], data["environment"])
    coverage = kind == "coverage"
    title = "Simulation results" if coverage else "Reference checks"
    scope = "Full suite" if data["full"] else "**Partial run**"
    if coverage:
        scope += f" · PRODLIFT_RUNS={data['runs']}"
    versions = ", ".join(f"{k} {v}" for k, v in data["versions"].items())
    lines = [
        f"# {title}",
        "",
        f"{data['date']} UTC · {scope} · {versions}.",
        "",
        f"Refresh with `make {kind} EVIDENCE_DIR=tools/evidence`, then run `make evidence` to render the saved results.",
        f"See `tools/evidence/{kind}.json` for the recorded values and full test IDs.",
        "Each status applies to the entire test. A dash means no numeric diagnostic was recorded.",
        "Skipped checks provide no evidence.",
        "",
    ]
    if coverage:
        lines += [
            "The run setting is a default. Some checks use fixed sample counts or test identities.",
            "For switchback randomization, rates give effect, carryover and anticipation null",
            "rejections followed by carryover power. Single-market rates give size and power.",
            "",
        ]
    else:
        lines += [
            "The first row per scenario lists inputs from `research/golden/golden.json`.",
            "Tests may compare selected elements. Inline targets appear alongside measurements.",
            "",
        ]
    audited = coverage and "audit" in data
    if audited:
        lines += coverage_index(data)
    header = "| Scenario | Outcome | Measurements |"
    lines += [
        header if coverage else header + " Reference |",
        "| --- | --- | --- |" + ("" if coverage else " --- |"),
    ]
    if audited:
        lines[-2] += " Repetitions | Calls | Seconds | Scope and limitations |"
        lines[-1] += " --- | --- | --- | --- |"
    for row in data["tests"]:
        name = row["scenario"].removeprefix(f"tests/{kind}/")
        for index, measurement in enumerate(measurements(row)):
            line = f"| {cell(name)} | {result(row)} | {measurement} |"
            if audited:
                calls = cell(display(row["methods"])) if row["methods"] else "—"
                line += f" {row['replications'] or '—'} | {calls} | {row['seconds']} | {limitation(name)} |"
            if not coverage:
                refs = row.get("references", {}) if index == 0 else {}
                line += " " + (cell(display(refs)) if refs else "—") + " |"
            lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("coverage", "golden", "crosscheck"):
        data = json.loads((SOURCE / f"{kind}.json").read_text(encoding="utf-8"))
        (out / f"{kind}.md").write_text(render(kind, data), encoding="utf-8")


if __name__ == "__main__":
    main()
