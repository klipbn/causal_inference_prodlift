"""Single-writer study journal (design §10).

The head commits to the count and SHA-256 of the final UTF-8 line, including
its LF. Preserve the .head file alongside the JSONL file. The chain detects
inconsistency, including interrupted writes. It cannot authenticate an author
or detect replacement of both files with a consistent pair.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from .. import __version__
from ._tables import Table
from .checks import Check
from .errors import DataProblem
from .i18n import tr

Event = Literal["create", "declare", "run", "explore", "refute"]
_EVENTS = ("create", "declare", "run", "explore", "refute")
_EMPTY = {"count": 0, "last": "0" * 64}
_INVALID = (ValueError, TypeError, KeyError, OSError, RecursionError)


def _encode(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _possible_rows(value: object, columns: frozenset[str]) -> Iterator[tuple[Any, ...]]:
    """Reject named records and yield positional candidates at any JSON depth."""
    if isinstance(value, dict):
        if columns and columns.issubset(value):
            raise ValueError
        for item in value.values():
            yield from _possible_rows(item, columns)
    elif isinstance(value, list):
        if len(value) == len(columns) and all(not isinstance(x, (dict, list)) for x in value):
            yield tuple(value)
            return
        for item in value:
            yield from _possible_rows(item, columns)


def _reject_records(params: object, data: Table) -> None:
    columns = frozenset(map(str, data.data.columns))
    candidates = set(_possible_rows(params, columns))
    if candidates and any(
        row in candidates for row in data.data.itertuples(index=False, name=None)
    ):
        raise ValueError


def _validate(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    payload = snapshot["jsonl"]
    if not isinstance(payload, str):
        raise TypeError
    head = dict(_EMPTY)
    events = []
    for number, line in enumerate(payload.encode().splitlines(keepends=True), 1):
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or row["number"] != number
            or row["previous"] != head["last"]
            or row["event"] not in _EVENTS
            or not isinstance(row["params"], dict)
            or not isinstance(row["fingerprint"], str)
            or _encode(row) != line
        ):
            raise ValueError
        events.append(row)
        head = {"count": number, "last": sha256(line).hexdigest()}
    if _encode(snapshot["head"]) != _encode(head):
        raise ValueError
    return events


class Journal:
    """Record protocol events in memory or at a JSONL path.

    Pass only method configuration in params. Never pass observations.
    Objects containing all input column names are rejected. Renamed fields,
    partial rows and values embedded in strings cannot reliably be identified.
    Use snapshot() to include a detached copy in a report.

    Examples
    --------
    >>> Journal().specifications
    0
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._payload = b""
        self._head = dict(_EMPTY)
        self._stored = False

    def snapshot(self) -> dict[str, Any]:
        """Return the exact lines and independent checkpoint for verification."""
        try:
            if self.path is not None:
                checkpoint = Path(str(self.path) + ".head")
                if self._stored or self.path.exists() or checkpoint.exists():
                    payload = self.path.read_bytes()
                    head = json.loads(checkpoint.read_bytes())
                    self._stored = True
                    return {"jsonl": payload.decode(), "head": head}
            return {"jsonl": self._payload.decode(), "head": self._head.copy()}
        except _INVALID as exc:
            raise DataProblem(tr("journal.invalid")) from exc

    @property
    def events(self) -> list[dict[str, Any]]:
        """Read a verified copy in execution order."""
        try:
            return _validate(self.snapshot())
        except _INVALID as exc:
            raise DataProblem(tr("journal.invalid")) from exc

    @property
    def specifications(self) -> int:
        """Count unique method, configuration and data combinations across executions."""
        return len(
            {
                _encode([e["method"], e["params"], e["fingerprint"]])
                for e in self.events
                if e["event"] in ("run", "explore")
            }
        )

    def append(
        self,
        event: Event,
        data: Table,
        method: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        """Append one event using only the contract fingerprint for input data."""
        snapshot = self.snapshot()
        try:
            _validate(snapshot)
        except _INVALID as exc:
            raise DataProblem(tr("journal.invalid")) from exc
        head = snapshot["head"]
        number = head["count"] + 1
        try:
            if event not in _EVENTS or (method is not None and not isinstance(method, str)):
                raise ValueError
            line = _encode(
                {
                    "number": number,
                    "time": datetime.now(UTC).isoformat(),
                    "event": event,
                    "method": method,
                    "params": dict(params or {}),
                    "fingerprint": data.fingerprint(),
                    "version": __version__,
                    "previous": head["last"],
                }
            )
            # Inspect the exact serialization, including tuples and coerced JSON keys.
            _reject_records(json.loads(line)["params"], data)
        except (TypeError, ValueError, RecursionError) as exc:
            raise DataProblem(tr("journal.config")) from exc
        updated = {"count": number, "last": sha256(line).hexdigest()}
        if self.path is None:
            self._payload += line
            self._head = updated
            return
        try:
            with self.path.open("ab") as stream:
                stream.write(line)
            Path(str(self.path) + ".head").write_bytes(_encode(updated))
            self._stored = True
        except OSError as exc:
            raise DataProblem(tr("journal.write")) from exc


def verify(journal: Journal | str | Path | Mapping[str, Any], data: Table) -> Check:
    """Check the chain and compare the latest input fingerprint with current data.

    Examples
    --------
    >>> from prodlift import Panel
    >>> import pandas as pd
    >>> data = Panel(pd.DataFrame(dict(i=[1,1], t=[1,2], y=[2,3], g=[2,2])),
    ...              "i", "t", "y", cohort="g")
    >>> log = Journal()
    >>> log.append("create", data)
    >>> verify(log, data).status
    'pass'
    """
    try:
        if isinstance(journal, (str, Path)):
            journal = Journal(journal)
        rows = journal.events if isinstance(journal, Journal) else _validate(journal)
        if not rows:
            raise ValueError
    except _INVALID:
        return Check("journal.invalid", "fail", critical=True)
    recorded = rows[-1]["fingerprint"]
    current = data.fingerprint()
    if recorded != current:
        return Check("journal.changed", "warn", params={"recorded": recorded, "current": current})
    return Check("journal.valid", "pass")
