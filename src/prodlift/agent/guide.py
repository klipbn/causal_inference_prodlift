"""Print local workflow instructions."""

from prodlift.core.i18n import tr

_TOPICS = ("question", "data", "plan", "declare", "run", "refute", "report")


def guide(topic: str | None = None, *, lang: str | None = None) -> None:
    """Print the workflow or one step in English or Russian.

    Examples
    --------
    >>> guide("plan", lang="en")
    plan — Inspect study.plan() for eligible methods and unmet assumptions.
    """
    if topic is not None and topic not in _TOPICS:
        raise ValueError(tr("guide.unknown", lang, topics=", ".join(_TOPICS)))
    for step in _TOPICS if topic is None else (topic,):
        print(f"{step} — " + tr(f"guide.{step}", lang))
