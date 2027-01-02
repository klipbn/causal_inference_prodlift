"""Common exceptions raised by the public API."""

from .checks import Check

__all__ = [
    "Check",
    "DataProblem",
    "MissingExtra",
    "NotIdentified",
    "ProdliftError",
    "diagnostic",
    "invalid_data",
    "invalid_field",
    "stats_message",
]


class ProdliftError(Exception):
    """Base exception for failures that users can act on."""


class DataProblem(ProdliftError, ValueError):
    """Input data violate the contract."""


class NotIdentified(ProdliftError, ValueError):
    """Available variation cannot identify the requested quantity."""


class _ZeroFirstStage(NotIdentified):
    """Valid reduced-form inference without a point estimate."""

    def __init__(self, check: Check) -> None:
        self.check = check
        super().__init__(check.text())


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


def stats_message(key: str) -> str:
    """Resolve engine diagnostics without importing higher layers in stats."""
    return _stats_message(key)


def _stats_message(key: str, lang: str | None = None) -> str:
    from .i18n import tr

    return tr("stats." + key, lang)


def _set_message(parts: tuple[tuple[float, float], ...], lang: str | None) -> str:
    from .effect import _format_ar

    return _stats_message("set", lang) + " " + _format_ar(parts, lang)


def invalid_data(field: str) -> DataProblem:
    """Build a localized input error for numerical routines."""
    from .i18n import tr

    return DataProblem(tr("data.invalid", field=field))
