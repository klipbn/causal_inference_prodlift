"""Plan randomized switches across markets."""

from .design import SwitchbackDesign, design
from .effect import effect

__all__ = ["SwitchbackDesign", "design", "effect"]
