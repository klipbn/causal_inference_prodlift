"""Eligibility of independent-arm estimators before observing trial outcomes."""

from ..core._split import cluster_issue
from ..core.aggregates import Aggregates
from ..core.checks import Check
from ..core.contracts import Mean, Quantile, Ratio, Trial

_BASIC = {
    "experiment.cace": Mean,
    "experiment.cluster": Mean,
    "experiment.cluster_ratio": Ratio,
    "experiment.interaction": Mean,
    "experiment.mean": Mean,
    "experiment.ratio": Ratio,
    "experiment.quantile": Quantile,
}


def trial_checks(trial: Trial, reasons: set[str]) -> list[Check]:
    """Keep a missing variant or metric choice distinct from unsupported inference."""
    if trial.cluster and len(trial.metrics) == 1 and "params" not in reasons:
        for reason in ("cluster_replication", "cluster_ratio", "cluster_assignment"):
            if reason in reasons:
                return [Check("study." + reason, "fail", critical=True)]
    return []


def trial_exclusion(trial: Trial, method: str) -> str | None:
    cluster_methods = {"experiment.cluster", "experiment.cluster_ratio"}
    if trial.cluster and method not in cluster_methods:
        return "cluster_assignment"
    if method in cluster_methods and trial.cluster is None:
        return "input"
    if method == "experiment.cace":
        if trial.exposed is None:
            return "input"
        # Switching from ITT to a complier estimand requires an explicit choice.
        if any(isinstance(m, Mean) for m in trial.metrics):
            return "params"
    if method == "experiment.sequential":
        if trial.cluster or not any(isinstance(m, (Mean, Ratio)) for m in trial.metrics):
            return "input"
        # Monitoring requires a prespecified stopping rule, never an automatic fallback.
        return "params"
    if method == "experiment.cuped":
        if not any(isinstance(m, (Mean, Ratio)) and m.covariates for m in trial.metrics):
            return "input"
    elif method == "experiment.stratified":
        if trial.strata is None or not any(isinstance(m, (Mean, Ratio)) for m in trial.metrics):
            return "input"
    elif method == "experiment.cupac":
        if isinstance(trial.data, Aggregates) or not any(
            isinstance(m, Mean) for m in trial.metrics
        ):
            return "input"
    elif method not in _BASIC:
        return None
    elif not any(isinstance(m, _BASIC[method]) for m in trial.metrics):
        return "input"
    if isinstance(trial.data, Aggregates) and method in {
        "experiment.quantile",
        "experiment.interaction",
    }:
        return "input"
    frame = trial.data.table if isinstance(trial.data, Aggregates) else trial.data
    labels = set(frame[trial.variant])
    if trial.control not in labels or len(labels) < 2:
        return "input"
    if trial.cluster and len(labels) == 2:
        return cluster_issue(trial, frame, ratio=method == "experiment.cluster_ratio")
    return "params" if len(labels) > 2 else None
