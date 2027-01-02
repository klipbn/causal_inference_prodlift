"""Group the registry by the question each method answers, in both languages."""

import json
from inspect import signature
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from typing import NamedTuple

import prodlift as lift

GROUPS = json.loads(
    (Path(__file__).resolve().parents[1] / "methods/catalog.json").read_text(encoding="utf-8")
)
HEADER = {
    "en": "| Method | What it is for | Arguments | Tier |",
    "ru": "| Метод | Для чего | Аргументы | Уровень |",
}


class Group(NamedTuple):
    """One question with its methods, rendered for a Markdown page."""

    title: str
    names: str
    table: str


def purpose(key: str, lang: str) -> str:
    """Say when a method is useful."""
    return next(g["methods"][key][lang] for g in GROUPS if key in g["methods"])


def arguments(key: str) -> str:
    """List what a call cannot do without."""
    parameters = signature(attrgetter(key)(lift)).parameters.values()
    names = [p.name for p in parameters if p.default is p.empty and p.kind is not p.VAR_KEYWORD]
    return f"`{', '.join(names)}`" if names else ""


def groups(lang: str, link: str) -> list[Group]:
    """Render every group. The link template receives a method identifier."""
    tiers = lift.methods().set_index("id").tier
    result = []
    for group in GROUPS:
        rows = [HEADER[lang], "| --- | --- | --- | --- |"]
        for key, text in group["methods"].items():
            name = f"[`{key}`]({link.format(key)})"
            rows.append(f"| {name} | {text[lang]} | {arguments(key)} | {tiers[key]} |")
        families = groupby(group["methods"], lambda key: key.rpartition(".")[0])
        names = " · ".join(
            f"{family}: " + ", ".join(key.rpartition(".")[2] for key in keys)
            for family, keys in families
        )
        result.append(Group(group[lang], names, "\n".join(rows)))
    return result
