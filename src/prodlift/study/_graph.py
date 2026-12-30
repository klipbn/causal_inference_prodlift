"""Graph-based eligibility for total effects in cross-sectional studies."""

from dataclasses import replace
from typing import Any

import pandas as pd

from ..core import registry
from ..core._tables import Table
from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.errors import DataProblem
from ..core.i18n import tr

Sets = tuple[frozenset[str], ...]


def _advice(g: Any, a: str, b: str, sets: Sets, columns: set[str]) -> Check:
    if sets:
        nodes = ", ".join(sorted(sets[0]))
        return Check(
            "study.graph_use" if nodes else "study.graph_empty", "warn", params={"nodes": nodes}
        )
    # Remove the observability constraint only to suggest future measurements.
    full = registry.lookup("dag.test").needs(g.edges, nodes=g.nodes)
    candidates = full.adjustment_sets(a, b)
    if not candidates:
        return Check("study.graph_none", "warn")
    missing = min((s - (columns - g.latent) for s in candidates), key=len)
    return Check("study.graph_measure", "warn", params={"nodes": ", ".join(sorted(missing))})


def screen_graph(
    data: Table, graph: Any, table: pd.DataFrame, checks: list[Check], lang: str
) -> tuple[Sets, str | None]:
    if graph is None:
        return (), None
    cls = registry.lookup("dag.test").needs
    candidate = cls(graph) if isinstance(graph, str) else graph
    if not isinstance(candidate, cls) or not isinstance(data, CrossSection) or not data.treatment:
        raise DataProblem(tr("study.graph_input", lang))
    g: Any = candidate
    a, b = data.treatment, data.outcome
    columns = set(data.data.columns)
    absent = g.observed - columns
    observed = cls(g.edges, nodes=g.nodes, latent=g.latent | absent) if absent else g
    sets = observed.adjustment_sets(a, b)
    controls = set(data.covariates)
    unknown = controls - observed.observed
    if unknown:
        checks.append(
            Check("study.graph_unknown", "warn", params={"nodes": ", ".join(sorted(unknown))})
        )
    issues = observed.check_adjustment(a, b, controls - unknown)
    checks.extend(replace(c, status="warn") for c in issues)
    try:
        checks.extend(registry._functions["dag.test"](observed, data.data))
    except DataProblem:
        checks.append(
            Check("dag.data", "warn", params={"cols": ", ".join(sorted(observed.observed))})
        )
    if sets and not issues and not unknown:
        return sets, None
    advice = _advice(g, a, b, sets, columns)
    checks.append(advice)
    reason = advice.text(lang)
    table.loc[table.method.str.startswith("obs."), ["status", "reason_key", "reason"]] = [
        "excluded",
        "graph",
        reason,
    ]
    return sets, reason
