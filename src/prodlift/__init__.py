"""Causal analysis for product and advertising decisions."""

from importlib import import_module
from typing import Any

__version__ = "0.10.0.dev0"

_EXPORTS: dict[str, str] = {
    "Contributions": "explain",
    "Curve": "uplift",
    "Maturity": "longterm",
    "UpliftModel": "uplift",
    "Policy": "uplift",
    "SwitchbackDesign": "switchback",
    "guide": "agent",
    "Study": "study",
    "StudyResult": "study",
    "Protocol": "study",
    "PlanReport": "study",
    "Decision": "decide",
    "Money": "decide",
    "Normal": "decide",
    "Triangular": "decide",
    "Uniform": "decide",
    "Verdict": "decide",
    "MethodSpec": "core.registry",
    "methods": "core.registry",
    "method": "core.registry",
    "rerun": "core.registry",
    "Panel": "core.contracts",
    "PanelArrays": "core.contracts",
    "Series": "core.contracts",
    "CrossSection": "core.contracts",
    "Aggregates": "core.aggregates",
    "Trial": "core.contracts",
    "Mean": "core.contracts",
    "Ratio": "core.contracts",
    "Quantile": "core.contracts",
    "options": "core.i18n",
    "decide_claim": "core.effect",
    "power_check": "core.checks",
    "Check": "core.checks",
    "Claim": "core.effect",
    "Effect": "core.effect",
    "Interval": "core.effect",
    "EffectTable": "core.effect",
    "DataProblem": "core.errors",
    "NotIdentified": "core.errors",
    "MissingExtra": "core.errors",
    "ProdliftError": "core.errors",
}


_MODULES = [
    "agent",
    "bridge",
    "dag",
    "data",
    "decide",
    "design",
    "did",
    "experiment",
    "explain",
    "geo",
    "interference",
    "iv",
    "longterm",
    "mediation",
    "meta",
    "obs",
    "qte",
    "rdd",
    "refute",
    "report",
    "sens",
    "series",
    "sim",
    "sql",
    "study",
    "switchback",
    "synth",
    "uplift",
]
__all__ = ["__version__"]
__all__.extend(_EXPORTS)
__all__.extend(_MODULES)


def __getattr__(name: str) -> Any:
    """Resolve public classes and submodules only on first use."""
    if name in _EXPORTS:
        value = getattr(
            import_module(f".{_EXPORTS[name]}", __name__), "lookup" if name == "method" else name
        )
    elif name in _MODULES or name in {"core", "stats"}:
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
