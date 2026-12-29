"""Eligibility of independent-arm estimators before observing trial outcomes."""

from ..core.aggregates import Aggregates
from ..core.contracts import Mean, Quantile, Ratio, Trial

_BASIC = {"experiment.mean": Mean, "experiment.ratio": Ratio, "experiment.quantile": Quantile}


def trial_exclusion(trial: Trial, method: str) -> str | None:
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
    if isinstance(trial.data, Aggregates) and method == "experiment.quantile":
        return "input"
    frame = trial.data.table if isinstance(trial.data, Aggregates) else trial.data
    labels = set(frame[trial.variant])
    if trial.control not in labels or len(labels) < 2:
        return "input"
    return "params" if len(labels) > 2 else None
