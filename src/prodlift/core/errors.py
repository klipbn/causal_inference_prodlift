"""Common exceptions raised by the public API."""


class ProdliftError(Exception):
    """Base exception for failures that users can act on."""


class DataProblem(ProdliftError, ValueError):
    """Input data violate the contract."""


class NotIdentified(ProdliftError, ValueError):
    """Available variation cannot identify the requested quantity."""


class MissingExtra(ProdliftError, ImportError):
    """An optional dependency is required for this operation."""
