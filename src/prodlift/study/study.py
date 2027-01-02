"""Study orchestration and protocol audit trail."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from numpy.linalg import LinAlgError

from ..core import registry
from ..core._split import InsufficientClusters
from ..core._tables import Table
from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect, EffectTable
from ..core.errors import DataProblem, NotIdentified, ProdliftError, _ZeroFirstStage
from ..core.i18n import language, tr
from ..core.journal import Journal, verify
from ..decide import Decision, Money, Verdict
from ..refute import RefutationReport
from ._observational import diagnostics
from ._planning import PlanReport, _Context
from ._result import Protocol, StudyResult
from .neighbours import _neighbours
from .plan import (
    _alternative,
    _estimation_input,
    _history,
    _input,
    _options,
    _recommend,
    _unidentified,
    build,
)


class Study:
    """Screen, declare and audit a study under the stated assignment mechanism.

    Examples
    --------
    >>> from prodlift import sim
    >>> s = Study(sim.panel(12, 5, start=3).data, question="Change?", assignment="staged")
    >>> s.run().exploratory
    True
    """

    verify = staticmethod(verify)

    @property
    def graph(self) -> Any:
        """Return the reviewed graph, if supplied."""
        return self._graph

    @graph.setter
    def graph(self, value: Any) -> None:
        if getattr(value, "hypothesis", False):
            raise DataProblem(tr("other.review", getattr(self, "lang", None)))
        self._graph = value

    def __init__(
        self,
        data: Table,
        *,
        question: str,
        assignment: str,
        primary: str | None = None,
        decision: Decision | None = None,
        shared_budget: bool | None = None,
        graph: Any = None,
        journal: Journal | str | Path | None = None,
        lang: str | None = None,
    ) -> None:
        self.data = data
        self.question = question
        self.assignment = assignment
        self.primary = primary
        self.decision = decision
        self.shared_budget = shared_budget
        self.lang = language(lang)
        self.graph = graph
        self.journal = journal if isinstance(journal, Journal) else Journal(journal)
        self.journal.append(
            "create", data, params={"assignment": assignment, "shared_budget": shared_budget}
        )
        self._models: dict[str, Any] = {}
        self._result_models: dict[str, Any] = {}
        self._protocol: Protocol | None = None
        self._result: StudyResult | None = None
        self.refutations: RefutationReport | None = None
        self._result_key: tuple[Any, ...] | None = None
        self._key: tuple[Any, ...] | None = None
        self._declared_history: dict[str, Any] | None = None
        self._plan: PlanReport
        self._context: _Context

    @property
    def protocol(self) -> Protocol | None:
        """Return a snapshot of the declaration used for historical screening."""
        return deepcopy(self._protocol)

    @property
    def result(self) -> StudyResult | None:
        """Return an independent snapshot of the last run."""
        return deepcopy(self._result)

    def plan(self) -> PlanReport:
        """Screen estimators, reusing history only for identical inputs."""
        key = (
            self.data.fingerprint(),
            id(self.data),
            self.assignment,
            self.shared_budget,
            self.lang,
            self.graph,
        )
        if key != self._key:
            self._plan, self._context = build(
                self.data,
                self.assignment,
                bool(self.shared_budget and self.assignment == "random"),
                self.lang,
                self.graph,
            )
            self._declared_history = None
            self._key = key
        return deepcopy(self._plan)

    def declare(self, method: str, *, robustness: Iterable[str] = (), **params: Any) -> Protocol:
        """Record the primary specification before estimation.

        For observational estimators, pass negative_control="column" to
        repeat the fit on an outcome that treatment cannot affect. Client
        models stay in memory and the protocol records their class names.
        """
        plan = self.plan()
        alternatives = tuple(robustness)
        for name in (method, *alternatives):
            if registry.lookup(name).kind != "estimator":
                raise DataProblem(tr("registry.replay", self.lang, id=name))
        options = {**_options(method, self._context), **params}
        control = {"negative_control"} if method.startswith("obs.") else set()
        registry._check_arguments(method, {k: v for k, v in options.items() if k not in control})
        for name in alternatives:
            registry._check_arguments(name, _alternative(name, self._context, options))
        models = {}
        if method == "iv.shift_share":
            models = deepcopy({k: v for k, v in options.items() if k in {"shares", "shocks"}})
            options = registry._audit_settings(method, options)
        if method.startswith(("obs.", "iv.dml_")):
            models = {k: v for k, v in options.items() if k.endswith("_model") and v is not None}
            options = registry._obs_settings(options)
        protocol = Protocol(
            method,
            deepcopy(options),
            alternatives,
            self.data.fingerprint(),
            plan.start,
            plan.source,
            self.journal.specifications == 0,
        )
        self.journal.append(
            "declare",
            self.data,
            method,
            {
                "params": options,
                "robustness": alternatives,
                "start": None if plan.start is None else str(plan.start),
                "source": plan.source,
            },
        )
        self._declared_history = None
        self._models = models
        self._protocol = protocol
        return deepcopy(protocol)

    def _procedure_plan(
        self, plan: PlanReport, name: str, params: Mapping[str, Any], *, declared: bool
    ) -> PlanReport:
        table = plan.table
        index = table.index[table.method == name][0]
        if table.at[index, "status"] == "excluded" and not (
            name.startswith(("experiment.", "rdd.")) and table.at[index, "reason_key"] == "params"
        ):
            return plan
        if params == _options(name, self._context) and name != "experiment.holdout":
            return plan
        history = self._declared_history if declared else None
        if history is None:
            history = _history(name, self._context, params, self.lang)
            if declared:
                self._declared_history = history
        for column, value in history.items():
            table.at[index, column] = value
        recommended = _recommend(table)
        missing = () if recommended else tuple(dict.fromkeys(table.reason))
        return replace(plan, recommended=recommended, missing=missing)

    def _estimate(
        self,
        name: str,
        params: Mapping[str, Any],
        exploring: bool,
        plan: PlanReport,
        components: list[Effect] | None = None,
    ) -> Effect:
        data, row = _estimation_input(name, self._context, self.data, plan, self.lang)
        options = dict(params)
        obs = name.startswith("obs.")
        control = options.pop("negative_control", None) if obs else None
        registry._check_arguments(name, options)
        effect = registry._functions[name](data, **options)
        if name == "experiment.cannibalization" and isinstance(effect, EffectTable):
            if components is not None:
                components.extend(effect)
            effect = effect[-1]
        if not isinstance(effect, Effect):
            raise DataProblem(tr("study.several", self.lang))
        checks = [c for c in plan.checks if c.id != "delay.count" or c not in effect.checks]
        if obs and isinstance(data, CrossSection) and self.assignment == "self_selected":
            checks.extend(diagnostics(data, effect, control, options))
        if row.status == "excluded" and not any(
            c.critical and c.status == "fail" and c.id == "study." + row.reason_key
            for c in effect.checks
        ):
            checks.append(Check("study." + row.reason_key, "fail", critical=True))
        if row.reason_key == "unavailable" and row.runs:
            checks.append(Check("study.unavailable", "warn"))
        if row.reason_key == "size":
            checks.append(Check("study.size", "warn", statistic=row["size"], threshold=0.10))
        if exploring:
            checks.append(Check("study.exploratory", "warn"))
        current = self.data.fingerprint()
        if self._protocol and self._protocol.fingerprint != current:
            checks.append(
                Check(
                    "journal.changed",
                    "warn",
                    params={"recorded": self._protocol.fingerprint, "current": current},
                )
            )
        # Registry metadata normalizes explicit and implicit defaults alike.
        effective = registry._audit_settings(name, dict(effect.meta.get("params", params)))
        if "seed" in effect.meta:
            effective["seed"] = effect.meta["seed"]
        if obs and control is not None:
            effective["negative_control"] = control
        self.journal.append("explore" if exploring else "run", self.data, name, effective)
        return effect.with_checks(*checks)

    def _decision(self, effect: Effect) -> tuple[Money | None, Verdict | None]:
        if not self.decision:
            return None, None
        money = registry._functions["decide.money"](effect, self.decision)
        return money, registry._functions["decide.verdict"](effect, money, self.decision)

    def run(self) -> StudyResult:
        """Execute the declaration or record an exploratory specification."""
        plan = self.plan()
        d = self.protocol
        name = d.method if d else self.primary or plan.recommended
        self.refutations = None
        if not name or (not d and not self.primary and not plan.executable):
            self._result = StudyResult(
                None, EffectTable([]), None, Verdict("no_claim"), None, True, plan
            )
            self.journal.append("run", self.data)
            return deepcopy(self._result)
        options = {**d.params, **self._models} if d else _options(name, self._context)
        if d:
            plan = self._procedure_plan(plan, name, options, declared=True)
        try:
            components: list[Effect] = []
            effect = self._estimate(name, options, False, plan, components)
        except NotIdentified as exc:
            if isinstance(exc, (InsufficientClusters, _ZeroFirstStage)):
                if exc.check not in plan.checks:
                    plan = replace(plan, checks=(*plan.checks, exc.check))
            elif d or self.primary:
                raise
            plan = _unidentified(plan, name, exc, self.lang)
            self._plan = deepcopy(plan)
            self.journal.append(
                "run",
                self.data,
                name,
                {**options, "status": "no_claim", "reason": "study.unidentified"},
            )
            self._result = StudyResult(
                None, EffectTable([]), None, Verdict("no_claim"), None, True, plan
            )
            return deepcopy(self._result)
        exploratory = not d or not d.before_run
        if exploratory:
            effect = effect.with_checks(Check("study.exploratory", "warn"))
        neighbours = _neighbours(self.data, effect, options)
        if components:
            neighbours = EffectTable(replace(part, checks=effect.checks) for part in components)
        alternatives, checks = self._alternatives(d)
        effect = effect.with_checks(*checks)
        money, verdict = self._decision(effect)
        self._result_key = self._key
        self._result_models = self._models if d else {}
        self._result = StudyResult(
            effect, alternatives, money, verdict, self._protocol, exploratory, plan, neighbours
        )
        return deepcopy(self._result)

    def _alternatives(self, d: Protocol | None) -> tuple[EffectTable, list[Check]]:
        """Report alternatives that fail without losing the declared result."""
        effects, checks = [], []
        for name in d.robustness if d else ():
            options = _alternative(name, self._context, d.params if d else {})
            try:
                effects.append(self._estimate(name, options, False, self._plan))
            except (ProdliftError, LinAlgError) as exc:
                details = {"method": name, "detail": str(exc)}
                checks.append(Check("study.robustness", "warn", params=details))
                self.journal.append("run", self.data, name, {**options, "status": "failed"})
        return EffectTable(effects), checks

    def explore(self, method: str, **params: Any) -> Effect:
        """Record another specification without replacing the primary result."""
        plan = self.plan()
        registry.lookup(method)
        options = {**_options(method, self._context), **params}
        if registry.lookup(method).kind == "estimator":
            plan = self._procedure_plan(plan, method, options, declared=False)
        return self._estimate(method, options, True, plan)

    def refute(
        self, tests: Iterable[str] | None = None, *, placebo_outcome: str | None = None
    ) -> RefutationReport:
        """Replay diagnostics on the last primary result.

        Name an outcome that the change cannot affect in placebo_outcome.
        """
        if (
            not self._result
            or self._result.effect is None
            or self._key is None
            or self._key != self._result_key
            or self._key[1] != id(self.data)
            or self._key[0] != self.data.fingerprint()
        ):
            raise DataProblem(tr("study.run", self.lang))
        effect = self._result.effect
        names = None if tests is None else tuple(tests)
        report: RefutationReport = registry._functions["refute.run"](
            effect,
            _input(effect.method, self._context, self.data),
            names,
            placebo_outcome=placebo_outcome,
            models=self._result_models,
        )
        settings: dict[str, Any] = {"tests": names}
        if placebo_outcome:
            settings["placebo_outcome"] = placebo_outcome
        self.journal.append("refute", self.data, effect.method, settings)
        checked = effect.with_checks(*report.checks)
        verdict = self._result.verdict
        if self.decision and self._result.money:
            verdict = registry._functions["decide.verdict"](
                checked, self._result.money, self.decision
            )
        self._result = replace(self._result, effect=checked, verdict=verdict)
        self.refutations = report
        return report

    def report(
        self, path: str | Path | None = None, *, format: str | None = None, lang: str | None = None
    ) -> str:
        """Render the last run as md, html or json, optionally saving UTF-8 text.

        By default the file suffix selects the format, otherwise Markdown.

        Examples
        --------
        >>> from prodlift import sim
        >>> s = Study(sim.panel(12, 5, start=3).data, question="Change?", assignment="staged")
        >>> result = s.run()
        >>> s.report(format="html").startswith("<!doctype html>")
        True
        """
        from ..report import render

        if self._result is None:
            raise DataProblem(tr("study.run", lang or self.lang))
        if format is None:
            suffix = Path(path or "").suffix.lower()
            format = {".html": "html", ".htm": "html", ".json": "json"}.get(suffix, "md")
        text = render(self, self._result, format, language(lang or self.lang))
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text
