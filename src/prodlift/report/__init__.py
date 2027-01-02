"""Localized reports of completed studies."""

import json
import math
import re
from dataclasses import replace
from typing import Any

from .. import __version__
from ..core.effect import Effect, Interval, _number
from ..core.errors import DataProblem
from ..core.i18n import messages, tr
from ..core.registry import _audit_settings
from ..study import Study, StudyResult


def _interval(x: Interval | None, lang: str, se: float | None = None) -> str:
    if x is None:
        return "—"
    if not (math.isfinite(x.low) and math.isfinite(x.high)):
        value, lo, hi = (_number(v, None, lang) for v in x)
        if math.isnan(x.low) or math.isnan(x.high):
            return value + " · —"
        return (
            value
            + " "
            + ("(" if math.isinf(x.low) else "[")
            + lo
            + " – "
            + hi
            + (")" if math.isinf(x.high) else "]")
        )
    width = se or (x.high - x.low) / 2
    digits = 1 - math.floor(math.log10(width)) if width > 0 and math.isfinite(width) else None
    value, lo, hi = (_number(v, digits, lang) for v in x)
    return f"{value} [{lo} – {hi}]"


def _absolute(e: Effect, lang: str) -> str:
    if "ar" in e.meta:
        return _number(e.absolute.value, None, lang) + " · " + e._ar_set(lang)
    return _interval(e.absolute, lang, e.se)


def _evidence(r: StudyResult, lang: str, original: str) -> list[str]:
    e = r.effect
    if not e:
        keys = {v: k for k, v in messages(original).items() if k.startswith("study.")}
        reasons = [tr(keys.get(reason, reason), lang) for reason in r.plan.missing]
        reasons.extend(check.text(lang) for check in r.plan.checks)
        return list(dict.fromkeys(reasons))
    label = "unproven" if e.claim == "association" else e.claim
    lines = [
        tr("report." + label, lang),
        *[tr(a, lang) for a in e.assumptions if a != "iv.exclusion"],
    ]
    for check in e.checks:
        if check.id == "iv.exclusion":
            lines.append(check.text(lang))
            continue
        if e.claim == "association" and "report." + check.id in messages(lang):
            check = replace(check, id="report." + check.id)
        lines.append(f"{tr('report.' + check.status, lang)} · {check.text(lang)}")
    for row in r.plan.table.itertuples():
        if row.method == e.method:
            size = (
                _number(row.size, None, lang)
                if row.size is not None and math.isfinite(row.size)
                else "—"
            )
            lines.append(f"{tr('report.history', lang, n=row.runs)} · {size}")
            if not any(c.id == "study." + row.reason_key for c in e.checks):
                lines.append(tr("study." + row.reason_key, lang))
    for alt in r.robustness:
        lines.append(f"{alt.method} · {alt.claim.value} · {_absolute(alt, lang)}")
        # An alternative interval can be too narrow while the main one is not.
        lines.extend(
            f"{alt.method} · {tr('report.' + c.status, lang)} · {c.text(lang)}"
            for c in alt.checks
            if c.status in ("warn", "fail") and c.params.get("summary")
        )
    return list(dict.fromkeys(lines))


def _population(e: Effect, lang: str) -> list[str]:
    lines = []
    if e.method.startswith("rdd."):
        lines.append(tr("report.cutoff_population", lang))
    if e.method.startswith("iv."):
        share = e.meta.get("complier_share")
        if share is not None and 0 < share <= 1 and not any(c.id == "iv.weak" for c in e.checks):
            key = (
                "report.adjusted_compliers"
                if "iv.additive_stage" in e.assumptions
                else "report.compliers"
            )
            lines.append(tr(key, lang, share=share))
        else:
            lines.append(tr("report.no_share", lang))
        if "effective_shocks" in e.meta:
            lines.append(tr("report.shocks", lang, count=e.meta["effective_shocks"]))
    return lines


def _scale(e: Effect, lang: str) -> list[str]:
    def number(v: float | None) -> str:
        return "—" if v is None else _number(v, None, lang)

    return [
        f"{e.outcome} · {e.estimand}",
        *[
            f"{tr('report.' + key, lang)} · {value}"
            for key, value in (
                ("observed", number(e.observed)),
                ("counter", number(e.counterfactual)),
                ("absolute", _absolute(e, lang)),
                ("relative", _interval(e.relative, lang)),
                ("total", _interval(e.total, lang)),
            )
        ],
    ]


def _safe_config(value: Any, association: bool) -> Any:
    """Keep JSON configuration while withholding paths and causal wording."""
    if isinstance(value, dict):
        return {
            _safe_config(k, association): _safe_config(v, association) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_safe_config(item, association) for item in value]
    if isinstance(value, str):
        # Slashes in ratios and standalone public links are useful in reports.
        probe = re.sub(r"</[\w-]+>", "", value)
        public = re.fullmatch(r"\w+/\w+|https?://[\w.-]+(?:/[\w.~%-]*)*", probe, re.IGNORECASE)
        if not public and ("/" in probe or "\\" in probe):
            return "…"
        if association:
            return re.sub("эффект|effect", "…", value, flags=re.IGNORECASE)
    return value


def _method(s: Study, r: StudyResult, lang: str, events: list[dict[str, Any]]) -> list[str]:
    def t(k: str) -> str:
        return tr("report." + k, lang)

    e = r.effect
    meta = e.meta if e else {}
    params = _audit_settings(e.method if e else "", dict(meta.get("params", {})))
    if "seed" in meta:
        params["seed"] = meta["seed"]
    association = e is not None and e.claim == "association"
    fingerprint = next(x["fingerprint"] for x in reversed(events) if x["event"] == "run")
    return [
        e.method if e else "—",
        t("params")
        + " · "
        + json.dumps(_safe_config(params, association), ensure_ascii=False, default=str),
        f"{t('spec')} · {s.journal.specifications}",
        t("declared") + " · " + t("no" if r.exploratory else "yes"),
        t("version") + " · " + meta.get("version", __version__),
        t("hash") + " · " + fingerprint,
    ]


def _document(s: Study, r: StudyResult, lang: str) -> dict[str, Any]:
    def t(k: str) -> str:
        return tr("report." + k, lang)

    e, v, m = r.effect, r.verdict, r.money
    code = v.code if v else None
    title = t(code) if code else ""
    if not e:
        for check in r.plan.checks:
            if check.id == "iv.zero_stage":
                title = f"{title} · {check.text(lang)}"
    sections: dict[str, list[str]] = {}
    if e:
        if "ar" in e.meta:
            title = " · ".join(filter(None, [e._ar_summary(lang), title]))
        else:
            claim = t("association") if e.claim == "association" else tr("claim." + e.claim, lang)
            title = " · ".join(
                filter(
                    None,
                    [
                        title,
                        claim + " " + _absolute(e, lang),
                        f"{e.level:.1%}".replace(".0%", "%"),
                    ],
                )
            )
        sections[t("scale")] = [s.question, *_population(e, lang), *_scale(e, lang)]
    if m and s.decision:
        spread = (m.p90 - m.p10) / 2
        places = (
            1 - math.floor(math.log10(spread)) if spread > 0 and math.isfinite(spread) else None
        )
        sections[t("money")] = [
            f"P{q} · {_number(getattr(m, 'p' + q), places, lang)} {s.decision.currency}"
            for q in ("10", "50", "90")
        ]
        if code == "no_claim":
            sections[t("money")].insert(0, t("scenario"))
        sections[t("money")].append(t("break") + " · " + _number(m.breakeven_effect, None, lang))
    sections[t("trust")] = _evidence(r, lang, s.lang)
    sections[t("near")] = [
        (t("net") if i == len(r.neighbours) - 1 else row.outcome) + " · " + _absolute(row, lang)
        for i, row in enumerate(r.neighbours)
    ] or [t("unchecked")]
    step = v.summary(lang) if v else t("review")
    sections[t("next")] = [t("repair") if code == "no_claim" else step]
    events = s.journal.events
    sections[t("method")] = _method(s, r, lang, events)
    association = e is not None and e.claim == "association"
    return {
        "summary": title + ".",
        "verdict": code,
        "lang": lang,
        "sections": sections,
        "journal": _safe_config(events, association),
    }


def render(s: Study, r: StudyResult, format: str, lang: str) -> str:
    """Format the last run without performing another fit."""
    doc = _document(s, r, lang)
    if format == "json":
        return json.dumps(doc, ensure_ascii=False, indent=2)
    if format == "html":
        from .html import page

        return page(doc, r)
    if format == "md":
        from .markdown import markdown

        return markdown(doc, r)
    raise DataProblem(tr("report.format", lang))


__all__ = ["render"]
