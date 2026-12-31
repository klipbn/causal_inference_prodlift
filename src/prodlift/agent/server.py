"""One local Study per stdio client. Only the operator supplies directory roots."""

import json
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from functools import wraps
from importlib import import_module
from io import StringIO
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from prodlift.core.checks import Check
from prodlift.core.contracts import CrossSection, Mean, Panel, Series, Trial
from prodlift.core.errors import DataProblem, MissingExtra, ProdliftError
from prodlift.core.i18n import tr
from prodlift.core.journal import Journal
from prodlift.core.registry import methods
from prodlift.study import Study

from .guide import guide


@contextmanager
def _directory(root: Path | int, parts: tuple[str, ...]) -> Iterator[int]:
    if os.name == "nt":
        from ._windows import directory

        with directory(root, parts) as handle:
            yield handle
        return
    if os.open not in os.supports_dir_fd or not all(
        hasattr(os, key) for key in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")
    ):
        raise DataProblem(tr("agent.platform"))
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.dup(root) if isinstance(root, int) else os.open(root.anchor or ".", flags)
    try:
        for part in parts:
            if part == "..":
                raise DataProblem(tr("agent.path"))
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _open(root: int, name: str, *, write: bool = False) -> int:
    path = Path(name)
    allowed = (".md", ".html") if write else (".csv", ".parquet")
    if path.anchor or ":" in name or "\\" in name or path.suffix.lower() not in allowed:
        raise DataProblem(tr("agent.path"))
    try:
        with _directory(root, path.parts[:-1]) as parent:
            if os.name == "nt":
                from ._windows import file_fd

                fd = file_fd(parent, path.name, write=write)
            else:
                flags = (
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL if write else os.O_RDONLY | os.O_NONBLOCK
                )
                fd = os.open(path.name, flags | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise DataProblem(tr("agent.path"))
        return fd
    except (OSError, ValueError) as error:
        raise DataProblem(tr("agent.path")) from error


def _read(root: int, path: str) -> pd.DataFrame:
    with os.fdopen(_open(root, path), "rb") as stream:
        if path.lower().endswith(".csv"):
            return pd.read_csv(stream, encoding="utf-8", compression=None)
        try:
            parquet = import_module("pyarrow.parquet")
        except ImportError as error:
            raise MissingExtra(tr("agent.extra")) from error
        # A single stream avoids filesystem discovery. Ignore pandas metadata
        # (including extension dtypes) when reconstructing plain columns.
        source = parquet.ParquetFile(stream, arrow_extensions_enabled=False)
        for i in range(source.num_row_groups):
            group = source.metadata.row_group(i)
            if any(group.column(j).file_path for j in range(group.num_columns)):
                raise DataProblem(tr("agent.path"))
        table = source.read()
        if len(set(table.column_names)) != table.num_columns:
            raise DataProblem(tr("agent.path"))
        return pd.DataFrame(table.to_pydict())


def _checks(items: tuple[Check, ...]) -> list[dict[str, Any]]:
    return [
        {"id": c.id, "status": c.status, "critical": c.critical, "text": c.text()} for c in items
    ]


class _Session:
    def __init__(self, data: int, reports: int) -> None:
        self.data = data
        self.reports = reports
        self.journals: dict[str, Journal] = {}
        self.current: Study | None = None

    @property
    def study(self) -> Study:
        if self.current is None:
            raise DataProblem(tr("agent.load"))
        return self.current

    def load_table(
        self,
        path: str,
        question: str,
        assignment: str,
        kind: Literal["trial", "panel", "series", "cross_section"],
        outcome: str,
        unit: str | None = None,
        time: str | None = None,
        cohort: str | None = None,
        treated: str | None = None,
        variant: str | None = None,
        control: str | int = 0,
        start: str | int | None = None,
        treatment: str | None = None,
        covariates: list[str] | None = None,
        shared_budget: bool | None = None,
        cluster: str | None = None,
    ) -> dict[str, Any]:
        """Start a new study from a relative CSV or Parquet path."""
        frame = _read(self.data, path)
        table: Trial | Panel | Series | CrossSection
        if kind == "trial" and variant:
            table = Trial(
                frame, variant, control, (Mean(outcome, outcome),), unit=unit, cluster=cluster
            )
        elif kind == "panel" and unit and time:
            table = Panel(
                frame,
                unit,
                time,
                outcome,
                cohort=cohort,
                treated=treated,
                cluster=cluster,
                covariates=tuple(covariates or ()),
            )
        elif kind == "series" and time and start is not None:
            table = Series(frame, time, outcome, start, controls=tuple(covariates or ()))
        elif kind == "cross_section":
            table = CrossSection(
                frame, outcome, treatment=treatment, covariates=tuple(covariates or ())
            )
        else:
            raise DataProblem(tr("agent.columns"))
        fingerprint = table.fingerprint()
        journal = self.journals.setdefault(fingerprint, Journal())
        self.current = Study(
            table,
            question=question,
            assignment=assignment,
            shared_budget=shared_budget,
            journal=journal,
        )
        return {"rows": len(frame), "fingerprint": fingerprint}

    def plan(self) -> dict[str, Any]:
        """Screen available methods and explain exclusions."""
        p = self.study.plan()
        return {
            "recommended": p.recommended,
            "missing": p.missing,
            "checks": _checks(p.checks),
            "methods": json.loads(p.table.to_json(orient="records")),
        }

    def declare(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Declare an eligible method with optional integer seed."""
        opts = params or {}
        eligible = self.study.plan().table
        if (
            method not in set(eligible.loc[eligible.status == "eligible", "method"])
            or opts.keys() - {"seed"}
            or ("seed" in opts and (type(opts["seed"]) is not int or opts["seed"] < 0))
        ):
            raise DataProblem(tr("agent.declare"))
        protocol = self.study.declare(method, **opts)
        return {
            "method": protocol.method,
            "before_run": protocol.before_run,
            "fingerprint": protocol.fingerprint,
        }

    def run(self) -> dict[str, Any]:
        """Run the study and preserve its exploratory flag."""
        result = self.study.run()
        return {
            "exploratory": result.exploratory,
            "effect": result.effect.to_dict() if result.effect else None,
            "verdict": result.verdict.code if result.verdict else None,
            "missing": result.plan.missing,
        }

    def refute(self, tests: list[str] | None = None) -> dict[str, Any]:
        """Check the last estimate against alternative explanations."""
        return {"checks": _checks(self.study.refute(tests).checks)}

    def report(self, path: str | None = None) -> dict[str, Any]:
        """Return Markdown or save a new relative .md or .html file."""
        text = self.study.report(format="html" if path and path.lower().endswith(".html") else "md")
        if path is not None:
            with os.fdopen(_open(self.reports, path, write=True), "w", encoding="utf-8") as stream:
                stream.write(text)
        return {"text": text}

    def methods(self, family: str | None = None) -> dict[str, Any]:
        """List registered methods with evidence tiers."""
        return {"methods": methods(family).to_dict(orient="records")}

    def guide(
        self, topic: str | None = None, lang: Literal["en", "ru"] | None = None
    ) -> dict[str, Any]:
        """Read the local analysis guide."""
        with redirect_stdout(StringIO()) as output:
            guide(topic, lang=lang)
        return {"text": output.getvalue()}


def _checked(tool: Callable[..., Any]) -> Callable[..., Any]:
    tool_error = import_module("mcp.server.mcpserver.exceptions").ToolError

    @wraps(tool)
    def invoke(*args: Any, **kwargs: Any) -> Any:
        try:
            return tool(*args, **kwargs)
        except ProdliftError as error:
            raise tool_error(str(error)) from error

    return invoke


def serve(data_dir: Path, report_dir: Path) -> None:
    """Serve one local client over standard input and output."""
    try:
        server = import_module("mcp.server").MCPServer("prodlift")
    except (ImportError, AttributeError) as error:
        raise MissingExtra(tr("agent.extra")) from error
    with (
        _directory(data_dir, data_dir.parts[int(data_dir.is_absolute()) :]) as data,
        _directory(report_dir, report_dir.parts[int(report_dir.is_absolute()) :]) as reports,
    ):
        session = _Session(data, reports)
        for tool in (
            session.load_table,
            session.plan,
            session.declare,
            session.run,
            session.refute,
            session.report,
            session.methods,
            session.guide,
        ):
            server.add_tool(_checked(tool))
        server.run(transport="stdio")
