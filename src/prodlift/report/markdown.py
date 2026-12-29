"""Portable Markdown with literal user fields."""

import json
import re
from html import escape
from typing import Any

from ..core.i18n import tr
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
    blocks.append("## " + tr("report.journal", doc["lang"]))
    for event in doc["journal"]:
        blocks.append("    " + json.dumps(event, ensure_ascii=False))
    return "\n\n".join(blocks) + "\n"
