"""Common exceptions raised by the public API."""


class ProdliftError(Exception):
    """Base exception for failures that users can act on."""


class DataProblem(ProdliftError, ValueError):
    """Input data violate the contract."""


class NotIdentified(ProdliftError, ValueError):
    """Available variation cannot identify the requested quantity."""


class MissingExtra(ProdliftError, ImportError):
    """An optional dependency is required for this operation."""


def _data_problem(key: str, **params: str) -> DataProblem:
    """Build a localized argument error for numerical routines."""
    from .i18n import tr

    return DataProblem(tr(key, **params))


def diagnostic(key: str, **params: str) -> str:
    """Localize diagnostics for numerical routines."""
    from .i18n import tr

    return tr(key, **params)


def invalid_field(field: str) -> DataProblem:
    """Build a localized input error for numerical routines."""
    from .i18n import tr

    return DataProblem(tr("data.invalid", field=field))
