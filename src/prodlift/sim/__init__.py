"""Synthetic causal designs and repeated-sampling diagnostics."""

from .coverage import CoverageReport, coverage
from .generators import Simulated, cross_section, market, panel, series, threshold, trial

__all__ = [
    "CoverageReport",
    "Simulated",
    "coverage",
    "cross_section",
    "market",
    "panel",
    "series",
    "threshold",
    "trial",
]
