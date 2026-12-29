"""Standalone printable report."""

import json
from html import escape
from typing import Any

from ..core.i18n import tr
from ..study import StudyResult
from .charts import charts

_STYLE = """
*{box-sizing:border-box}
body{margin:auto;max-width:48rem;padding:clamp(1rem,4vw,3rem);font:17px/1.5 system-ui;
color:#193349;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
h1{font:600 clamp(1.55rem,4vw,2.2rem)/1.24 Georgia,serif;color:#005e53;margin:0 0 1em}
section{border-top:1px solid #b6cac9;padding:.9rem 0 1.3rem}
h2{font-size:1.12rem;color:#005e53;margin:0 0 .5rem;break-after:avoid}
p{margin:.32rem 0}figure{margin:1rem 0 0;break-inside:avoid}
img{width:100%;height:auto;display:block}figcaption{font-weight:600}
section:last-of-type,details{font-size:.86em;color:#42596b}
summary{cursor:pointer;font-weight:600}
@media print{details::details-content{content-visibility:visible}body{padding:0;font-size:11pt}h1{font-size:18pt}img{max-width:15cm}}
"""


def page(doc: dict[str, Any], r: StudyResult) -> str:
    """Escape all content at the HTML boundary."""
    lang = escape(doc["lang"])
    title = escape(doc["summary"])
    plots = charts(r, lang)
    parts = [
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title><style>{_STYLE}</style></head><body><main><h1>{title}</h1>",
    ]
    for heading, lines in doc["sections"].items():
        parts.append(f"<section><h2>{escape(heading)}</h2>")
        parts.extend(f"<p>{escape(line)}</p>" for line in lines)
        for caption, image in plots.get(heading, []):
            parts.append(
                f'<figure><figcaption>{escape(caption)}</figcaption><img alt="{escape(caption)}" src="data:image/png;base64,{image}"></figure>'
            )
        parts.append("</section>")
    parts.append(f"<details><summary>{escape(tr('report.journal', lang))}</summary>")
    for event in doc["journal"]:
        parts.append(f"<p>{escape(json.dumps(event, ensure_ascii=False))}</p>")
    parts.append("</details>")
    return "\n".join([*parts, "</main></body></html>"])
