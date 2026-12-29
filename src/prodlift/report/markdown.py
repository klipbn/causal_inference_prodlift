"""Portable Markdown with literal user fields."""

import re
from html import escape
from typing import Any

from ..study import StudyResult
from .charts import charts


def markdown(doc: dict[str, Any], r: StudyResult) -> str:
    """Render the same section sequence as the printable page."""
    plots = charts(r, doc["lang"])
    blocks = ["# " + doc["summary"]]
    for heading, lines in doc["sections"].items():
        blocks.append("## " + heading)
        for line in lines:
            safe = escape(" ".join(line.splitlines()), quote=False)
            blocks.append("- " + re.sub(r"([\\`*\[\]])", r"\\\1", safe))
        for caption, image in plots.get(heading, []):
            blocks.append(f"![{caption}](data:image/png;base64,{image})")
    return "\n\n".join(blocks) + "\n"
