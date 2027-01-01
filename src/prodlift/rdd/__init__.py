"""Regression discontinuity designs."""

from .checks import density, placebo_cutoffs
from .fuzzy import fuzzy
from .kink import kink
from .local_randomization import local_randomization
from .sharp import sharp

__all__ = ["density", "fuzzy", "kink", "local_randomization", "placebo_cutoffs", "sharp"]
