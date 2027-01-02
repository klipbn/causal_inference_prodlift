"""Draw the README pictures with uv run --locked python tools/draw_readme.py.

The cover shows the delivery study from the quick start. The small pictures are
schematic. Their colors are readable on light and dark backgrounds.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, sin
from pathlib import Path
from random import Random

import numpy as np

import prodlift as lift

OUT = Path(__file__).resolve().parents[1] / "docs/_static/readme"
TEAL, ORANGE, GRAY = "#008ba3", "#d9642b", "#7d8590"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
# Primary text, secondary text, hairlines and page background of each GitHub theme.
THEMES = {
    "light": ("#1f2328", "#59636e", "#d1d9e0", "#ffffff"),
    "dark": ("#f0f6fc", "#9198a1", "#3d444d", "#0d1117"),
}
WORDS = {
    "en": {
        "title": "Delivery in 20 cities: orders rose, but too little to pay off",
        "axis": "Orders per city per week, by week since launch",
        "launch": "launch",
        "with": "with delivery",
        "without": "without it (estimate)",
        "effect": "Effect of delivery",
        "unit": "orders per city per week",
        "even": "break-even {}",
        "interval": "95% interval {} to {}",
        "stop": "Verdict: stop",
    },
    "ru": {
        "title": "Доставка в 20 городах: заказов больше, но запуск не окупится",
        "axis": "Заказов на город в неделю, по неделям от запуска",
        "launch": "запуск",
        "with": "с доставкой",
        "without": "без неё (оценка)",
        "effect": "Эффект доставки",
        "unit": "заказа на город в неделю",
        "even": "окупаемость {}",
        "interval": "95%-й интервал от {} до {}",
        "stop": "Вердикт: остановить",
    },
}
Point = tuple[float, float]
# Week since launch, observed orders, estimated orders without the launch.
Weeks = list[tuple[int, float, float]]


def line(points: Iterable[Point], color: str, width: float = 2.5, dash: str = "") -> str:
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}"'
        f' stroke-linecap="round" stroke-linejoin="round"{extra}/>'
    )


def dot(x: float, y: float, color: str, r: float = 3.5, opacity: float = 1) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" opacity="{opacity}"/>'


def box(x: float, y: float, w: float, h: float, color: str, r: float = 4, o: float = 1) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}"'
        f' fill="{color}" opacity="{o}"/>'
    )


def gap(x: float, top: float, bottom: float) -> str:
    """Mark an effect as the distance between two levels."""
    ends = [line([(x - 5, y), (x + 5, y)], ORANGE) for y in (top, bottom)]
    return line([(x, top), (x, bottom)], ORANGE) + "".join(ends)


def split_users() -> str:
    def bell(center: float, color: str) -> str:
        curve = [(x, 104 - 76 * exp(-(((x - center) / 34) ** 2) / 2)) for x in range(14, 251, 4)]
        area = " ".join(f"{x:.1f},{y:.1f}" for x, y in [(14, 104), *curve, (250, 104)])
        return f'<polygon points="{area}" fill="{color}" opacity="0.14"/>' + line(curve, color)

    effect = [line([(112, 16), (150, 16)], ORANGE)]
    effect += [line([(x, 11), (x, 21)], ORANGE) for x in (112, 150)]
    return bell(112, GRAY) + bell(150, TEAL) + "".join(effect)


def staged_rollout() -> str:
    rows = []
    for k, start in enumerate((84, 118, 118, 152, 186, 250, 250)):
        y = 9 + 15.5 * k
        rows.append(box(14, y, start - 14, 9, GRAY, o=0.55))
        if start < 250:
            rows.append(box(start + 2, y, 248 - start, 9, TEAL))
    return "".join(rows)


def one_region() -> str:
    rng, parts = Random(7), []
    for level in (40, 52, 66, 80, 94):
        walk = [(x, level + 5 * sin(x / 21) + rng.uniform(-4, 4)) for x in range(14, 251, 14)]
        parts.append(line(walk, GRAY, 1.3))
    path = [(x, 72 + 5 * sin(x / 21) - (38 if x > 160 else 0)) for x in range(14, 251, 7)]
    parts.append(line([(x, 72 + 5 * sin(x / 21)) for x in range(154, 251, 7)], GRAY, 2.5, "5 5"))
    return "".join(parts) + line(path, TEAL, 3) + gap(246, 30, 64)


def campaign_regions() -> str:
    rng, parts = Random(3), []
    chosen = {(0, 3), (1, 1), (1, 6), (2, 4), (3, 2), (3, 7)}
    for r, (first, last) in enumerate(((1, 7), (0, 8), (0, 8), (1, 7))):
        for c in range(first, last + 1):
            x, y = 16 + 26 * c - (13 if r % 2 else 0), 8 + 27 * r
            shade = 0.3 + 0.25 * rng.random()
            test = (r, c) in chosen
            parts.append(box(x + 6, y, 23, 23, TEAL if test else GRAY, 6, 1 if test else shade))
    return "".join(parts)


def on_and_off() -> str:
    rng, parts, path = Random(5), [], []
    for k, on in enumerate((0, 1, 0, 0, 1, 1, 0, 1)):
        x = 14 + 29.5 * k
        if on:
            parts.append(box(x, 8, 29.5, 104, TEAL, 0, 0.16))
        level = 36 if on else 82
        path += [(x + d, level + rng.uniform(-5, 5)) for d in (4, 11, 18, 25)]
    return "".join(parts) + line(path, TEAL)


def one_series() -> str:
    rng = Random(11)
    trend = [(x, 98 - 0.13 * x) for x in range(14, 251, 8)]
    path = [(x, y + rng.uniform(-5, 5) - (34 if x > 158 else 0)) for x, y in trend]
    rest = [(x, y) for x, y in trend if x > 150]
    return line(rest, GRAY, 2.5, "5 5") + line(path, TEAL) + gap(246, 33, 66)


def score_cutoff() -> str:
    rng, parts = Random(2), []
    for _ in range(46):
        x = rng.uniform(16, 248)
        y = 96 - 0.13 * x - (34 if x >= 132 else 0) + rng.uniform(-11, 11)
        parts.append(dot(x, y, TEAL if x >= 132 else GRAY, 3, 0.6))
    parts.append(line([(132, 10), (132, 112)], GRAY, 1.5, "6 4"))
    parts.append(line([(16, 93.9), (132, 78.8)], GRAY))
    parts.append(line([(132, 44.8), (248, 29.8)], TEAL))
    return "".join(parts) + gap(132, 44.8, 78.8)


def invitation() -> str:
    envelope = (
        f'<rect x="16" y="20" width="34" height="24" rx="4" fill="none" stroke="{GRAY}"'
        f' stroke-width="2.5"/>{line([(18, 24), (33, 35), (48, 24)], GRAY)}'
    )
    rows = []
    for y, joined in ((32, 7), (86, 3)):
        for k in range(9):
            color, opacity = (TEAL, 1) if k < joined else (GRAY, 0.5)
            rows.append(dot(78 + 20 * k, y, color, 7, opacity))
    return envelope + "".join(rows)


def own_choice() -> str:
    rng, parts = Random(9), []
    for color, x, y in ((GRAY, 92, 72), (TEAL, 172, 44)):
        for _ in range(26):
            parts.append(dot(x + rng.gauss(0, 29), y + rng.gauss(0, 14), color, 4, 0.75))
    return "".join(parts)


DESIGNS = {
    "ab": split_users,
    "staged": staged_rollout,
    "region": one_region,
    "geo": campaign_regions,
    "switchback": on_and_off,
    "series": one_series,
    "cutoff": score_cutoff,
    "invitation": invitation,
    "choice": own_choice,
}


def study() -> tuple[Weeks, lift.Interval, float]:
    """Return the observed and estimated paths, the effect and the break-even."""
    panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
    event = lift.did.att_gt(panel, aggregate="event", base="universal").tables["event"]
    att = event.set_index("event").att
    a = panel.arrays()
    assert a.cohort is not None
    launched = np.flatnonzero(np.isfinite(a.cohort))
    path = []
    # All 20 launched cities are observed in this window.
    for k in range(-12, 5):
        seen = float(np.mean([a.Y[i, int(a.cohort[i]) + k] for i in launched]))
        path.append((k, seen, seen - float(att[k])))
    effect = lift.did.att_gt(panel)
    decision = lift.Decision(unit_value=120, scale=300, horizon=26, cost=9_000_000)
    return path, effect.absolute, lift.decide.money(effect, decision).breakeven_effect


@dataclass(frozen=True)
class Style:
    """Words, number format and text colors of one cover."""

    words: dict[str, str]
    comma: bool
    ink: str
    soft: str
    hair: str
    page: str

    def num(self, value: float) -> str:
        text = f"{value:.2f}"
        return text.replace(".", ",") if self.comma else text

    def text(self, x: float, y: float, s: str, size: float = 13, **more: str) -> str:
        color = more.pop("fill", self.soft)
        rest = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in more.items())
        return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"{rest}>{s}</text>'


def paths(style: Style, path: Weeks) -> str:
    """Show the observed cities beside the estimate without the launch."""

    def at(k: float, y: float) -> Point:
        return 30 + 25 * (k + 12), 282 - 12 * (y - 5)

    parts = []
    for y in (5, 10, 15, 20):
        parts.append(line([at(-12, y), at(4, y)], style.hair, 1))
        parts.append(style.text(18, at(0, y)[1] + 4, str(y), 12, text_anchor="end"))
    for k in (-12, -8, -4, 4):
        label = f"{k:+d}".replace("-", "−")
        parts.append(style.text(at(k, 5)[0], 302, label, 12, text_anchor="middle"))
    x = at(-0.5, 5)[0]
    parts.append(line([(x, 84), (x, 282)], style.soft, 1.5, "6 4"))
    launch = style.words["launch"]
    parts.append(style.text(x, 302, launch, 12, fill=style.ink, text_anchor="middle"))
    seen = [at(k, y) for k, y, _ in path]
    other = [at(k, y) for k, _, y in path]
    area = " ".join(f"{x:.1f},{y:.1f}" for x, y in [*seen[12:], *other[:11:-1]])
    parts.append(f'<polygon points="{area}" fill="{TEAL}" opacity="0.12"/>')
    for points, color, label in ((other, GRAY, "without"), (seen, TEAL, "with")):
        end = points[-1]
        parts += [line(points, color), dot(*end, style.page, 7), dot(*end, color, 5)]
        parts.append(style.text(end[0] + 12, end[1] + 4, style.words[label], fill=style.ink))
    return "".join(parts)


def decision(style: Style, effect: lift.Interval, even: float) -> str:
    """Compare the interval with the break-even on one axis."""

    def at(value: float) -> float:
        return round(640 + 56 * (value - 6.5), 1)

    words, strong = style.words, {"fill": style.ink, "font_weight": "600"}
    middle = {"text_anchor": "middle"}
    limits = words["interval"].format(style.num(effect.low), style.num(effect.high))
    threshold = words["even"].format(style.num(even))
    parts = [
        style.text(640, 76, words["effect"]),
        style.text(636, 124, "+" + style.num(effect.value), 48, **strong),
        style.text(640, 148, words["unit"]),
        line([(640, 222), (878, 222)], style.hair, 1),
        line([(at(even), 184), (at(even), 232)], style.soft, 1.5, "6 4"),
        style.text(at(even), 176, threshold, 12.5, fill=style.ink, **middle),
        line([(at(effect.low), 208), (at(effect.high), 208)], TEAL, 5),
        dot(at(effect.value), 208, TEAL, 7),
        style.text(640, 264, limits),
        style.text(640, 292, words["stop"], 16, **strong),
    ]
    return "".join(parts + [style.text(at(k), 240, str(k), 12, **middle) for k in (7, 8, 9, 10)])


def svg(width: int, height: int, body: str, title: str = "") -> str:
    name = f"<title>{title}</title>" if title else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"'
        f' font-family="{FONT}">{name}{body}</svg>\n'
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in DESIGNS.items():
        (OUT / f"{name}.svg").write_text(svg(264, 120, draw()), encoding="utf-8")
    path, effect, even = study()
    for lang, words in WORDS.items():
        for theme, colors in THEMES.items():
            style = Style(words, lang == "ru", *colors)
            head = style.text(0, 20, words["title"], 17, fill=style.ink, font_weight="600")
            head += style.text(0, 46, words["axis"])
            body = head + paths(style, path) + decision(style, effect, even)
            picture = svg(880, 314, body, words["title"])
            (OUT / f"cover-{lang}-{theme}.svg").write_text(picture, encoding="utf-8")


if __name__ == "__main__":
    main()
