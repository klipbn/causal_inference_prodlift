"""One local Study per stdio client. Only the operator supplies directory roots."""

import json
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from functools import wraps
from importlib import import_module
from io import StringIO
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

import pandas as pd

from prodlift.core.checks import Check
from prodlift.core.contracts import CrossSection, Mean, Panel, Series, Trial
from prodlift.core.errors import DataProblem, MissingExtra
from prodlift.core.i18n import tr
from prodlift.core.journal import Journal
from prodlift.core.registry import methods
from prodlift.decide import Decision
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


def _root(path: Path, handle: int) -> int:
    """Reject moved roots while retaining the original directory capability."""
    if os.name != "nt":
        # Windows holds each root without FILE_SHARE_DELETE for the session.
        try:
            with _directory(path, path.parts[int(path.is_absolute()) :]) as current:
                if not os.path.sameopenfile(handle, current):
                    raise DataProblem(tr("agent.path"))
        except OSError as error:
            raise DataProblem(tr("agent.path")) from error
    return handle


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
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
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


class _Inputs(Protocol):
    def model_dump(self) -> dict[str, Any]: ...


def _decision_type() -> Any:
    """Build the MCP schema only when the optional SDK is available."""
    model = import_module("pydantic")
    return model.create_model(
        "DecisionInputs",
        __config__=model.ConfigDict(strict=True, extra="forbid", allow_inf_nan=False),
        unit_value=(float, ...),
        scale=(float, ...),
        cost=(float, 0.0),
        horizon=(int, model.Field(default=1, ge=1)),
        half_life=(float | None, None),
        min_effect=(float, 0.0),
        max_loss=(float | None, None),
        currency=(str, "RUB"),
    )


def _checks(items: tuple[Check, ...], lang: str | None) -> list[dict[str, Any]]:
    return [
        {"id": c.id, "status": c.status, "critical": c.critical, "text": c.text(lang)}
        for c in items
    ]


class _Session:
    def __init__(self, data: tuple[Path, int], reports: tuple[Path, int]) -> None:
        self.data = data
        self.reports = reports
        self.journals: dict[str, Journal] = {}
        self.current: Study | None = None

    @property
    def study(self) -> Study:
        if self.current is None:
            raise DataProblem(tr("agent.load"))
        return self.current

    def loader(self) -> Callable[..., Any]:
        if TYPE_CHECKING:
            Inputs: TypeAlias = _Inputs
        else:
            Inputs = _decision_type()

        def load_table(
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
            decision: Inputs | None = None,
            lang: Literal["en", "ru"] | None = None,
        ) -> dict[str, Any]:
            """Start a study from a relative CSV or Parquet path and optional economics."""
            economics = Decision(**decision.model_dump()) if decision else None
            frame = _read(_root(*self.data), path)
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
            fingerprint = self._start(table, question, assignment, shared_budget, economics, lang)
            return {"rows": len(frame), "fingerprint": fingerprint}

        return load_table

    def _start(
        self,
        table: Trial | Panel | Series | CrossSection,
        question: str,
        assignment: str,
        shared_budget: bool | None,
        economics: Decision | None,
        lang: str | None,
    ) -> str:
        fingerprint = table.fingerprint()
        journal = self.journals.setdefault(fingerprint, Journal())
        self.current = Study(
            table,
            question=question,
            assignment=assignment,
            shared_budget=shared_budget,
            journal=journal,
            decision=economics,
            lang=lang,
        )
        return fingerprint

    def plan(self) -> dict[str, Any]:
        """Screen available methods and explain exclusions."""
        p = self.study.plan()
        return {
            "recommended": p.recommended,
            "missing": p.missing,
            "checks": _checks(p.checks, self.study.lang),
            "methods": json.loads(p.table.to_json(orient="records")),
        }

    def declare(
        self, method: str, params: dict[str, Any] | None = None, robustness: list[str] | None = None
    ) -> dict[str, Any]:
        """Declare an eligible method and eligible alternatives with optional seed and confidence level."""
        opts = params or {}
        level = opts.get("level", 0.95)
        if type(level) not in (int, float) or not 0 < level < 1:
            raise DataProblem(tr("stats.level"))
        plan = self.study.plan().table
        eligible = set(plan.loc[plan.status == "eligible", "method"])
        alternatives = robustness or []
        if (
            not {method, *alternatives} <= eligible
            or len(set(alternatives)) != len(alternatives)
            or method in alternatives
            or opts.keys() - {"seed", "level"}
            or ("seed" in opts and (type(opts["seed"]) is not int or opts["seed"] < 0))
        ):
            raise DataProblem(tr("registry.replay", self.study.lang, id=method))
        protocol = self.study.declare(method, robustness=alternatives, **opts)
        return {
            "method": protocol.method,
            "robustness": list(protocol.robustness),
            "before_run": protocol.before_run,
            "fingerprint": protocol.fingerprint,
        }

    def run(self) -> dict[str, Any]:
        """Run the study and preserve its exploratory flag."""
        result = self.study.run()
        money = None
        if result.money is not None:
            money = {key: value for key, value in vars(result.money).items() if key != "draws"}
            money = {k: v if isfinite(v) else None for k, v in money.items()}
        return {
            "money": money,
            "robustness": [e.to_dict() for e in result.robustness],
            "exploratory": result.exploratory,
            "effect": result.effect.to_dict() if result.effect else None,
            "verdict": result.verdict.code if result.verdict else None,
            "missing": result.plan.missing,
        }

    def refute(self, tests: list[str] | None = None) -> dict[str, Any]:
        """Check the last estimate against alternative explanations."""
        return {"checks": _checks(self.study.refute(tests).checks, self.study.lang)}

    def report(self, path: str | None = None) -> dict[str, Any]:
        """Return Markdown or save a new relative .md or .html file."""
        text = self.study.report(format="html" if path and path.lower().endswith(".html") else "md")
        if path is not None:
            with os.fdopen(
                _open(_root(*self.reports), path, write=True), "w", encoding="utf-8"
            ) as stream:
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
        except MissingExtra as error:
            raise tool_error(str(error)) from None
        except Exception:  # noqa: BLE001 - keep all tool failures inside the stdio boundary
            # Parser and contract diagnostics can include raw cells or paths.
            raise tool_error(tr("agent.failure")) from None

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
        session = _Session((data_dir, data), (report_dir, reports))
        for tool in (
            session.loader(),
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
