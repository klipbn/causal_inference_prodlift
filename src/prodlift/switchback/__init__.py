"""Plan randomized switches across markets."""

from .design import SwitchbackDesign, design
from .effect import effect
from .randomization import randomization_test

__all__ = ["SwitchbackDesign", "design", "effect", "randomization_test"]
