"""Optional in-memory plots. Only draw bands supplied by the estimator."""

from base64 import b64encode
from collections.abc import Callable
from importlib import import_module
from io import BytesIO
from typing import Any

import numpy as np

from ..core.i18n import tr
from ..study import StudyResult


def _axes(figure: Any, t: Callable[[str], str]) -> Any:
    fig = figure(figsize=(6, 3), layout="constrained")
    ax = fig.subplots()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_xlabel(t("time"))
    return ax


def charts(r: StudyResult, lang: str) -> dict[str, list[tuple[str, str]]]:
    """Return labelled PNGs grouped by section."""
    if not r.effect:
        return {}
    try:
        Figure = import_module("matplotlib.figure").Figure
    except ImportError:
        return {}

    def t(key: str) -> str:
        return tr("report." + key, lang)

    result: dict[str, list[tuple[str, str]]] = {}

    def axes() -> Any:
        return _axes(Figure, t)

    def save(ax: Any, key: str) -> None:
        buf = BytesIO()
        ax.figure.savefig(buf, format="png", dpi=144)
        result.setdefault(t("money" if key == "distribution" else "scale"), []).append(
            (t(key), b64encode(buf.getvalue()).decode())
        )

    tables = r.effect.tables
    path = tables.get("path", tables.get("forecast"))
    if path is not None and "observed" in path:
        other = "counterfactual" if "counterfactual" in path else "forecast"
        if other in path:
            ax = axes()
            data = path.groupby("time")[["observed", other]].mean() if "time" in path else path
            ax.plot(data.index, data.observed, color="#006859", label=t("observed"))
            ax.plot(data.index, data[other], "--", color="#a54a18", label=t("counter"))
            ax.legend(frameon=False)
            save(ax, "path")
    widths = tables.get("bandwidth")
    if r.effect.method == "rdd.sharp" and widths is not None:
        ax = axes()
        ax.axhline(0, color="#344556", ls="--")
        ax.plot(widths.h, widths.coef, "o-", color="#006859")
        ax.set(xlabel=t("bandwidth"), ylabel=t("absolute"))
        save(ax, "rd_plot")
    event = tables.get("event")
    if event is not None and {"event", "att", "low", "high"} <= set(event):
        ax = axes()
        ax.axhline(0, color="#344556", ls="--")
        ax.fill_between(event.event, event.low, event.high, color="#b2e2da")
        ax.plot(event.event, event.att, "o-", color="#006859")
        save(ax, "event")
    if r.money and np.isfinite(r.money.draws).any():
        ax = axes()
        ax.hist(r.money.draws[np.isfinite(r.money.draws)], bins=32, color="#006859")
        ax.axvline(0, color="#a54a18", ls="--")
        ax.set(xlabel=t("money"), ylabel=t("count"))
        save(ax, "distribution")
    return result
