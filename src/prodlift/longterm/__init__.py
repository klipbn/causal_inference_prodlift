"""Delayed outcomes."""

from ..core._delay import Maturity
from .maturity import maturity, maturity_from_table

__all__ = ["Maturity", "maturity", "maturity_from_table"]
