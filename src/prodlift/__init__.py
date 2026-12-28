"""Causal analysis for product and advertising decisions."""

from importlib import import_module
from importlib.util import find_spec
from typing import Any

__version__ = "0.1.0.dev0"

_EXPORTS: dict[str, str] = {}


def __getattr__(name: str) -> Any:
    """Resolve public classes and submodules only on first use."""
    if name in _EXPORTS:
        value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    elif name.isidentifier() and not name.startswith("_") and find_spec(f"{__name__}.{name}"):
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
