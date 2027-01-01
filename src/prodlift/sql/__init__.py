"""Generate SQL without connecting to a database.

ClickHouse and DuckDB run in integration tests. PostgreSQL and YQL have
snapshot tests only. Supply trusted SQL only in the raw where argument.
"""

from .moments import moments
from .panel import panel

__all__ = ["moments", "panel"]
