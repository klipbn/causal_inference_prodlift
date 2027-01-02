"""Refresh method tables and example outputs with uv run --locked python tools/update_readme.py."""

import re
import sys
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docs._ext.catalog import groups

PAGES = {"README.md": "en", "README.ru.md": "ru"}
SITE = "https://klipbn.github.io/causal_inference_prodlift/methods/{}.html"
# A Python block followed by the text it prints.
EXAMPLE = re.compile(
    r"(?<=^```python\n)((?:(?!```).)*)(```\n\n```text\n)(.*?)(?=^```$)", re.MULTILINE | re.DOTALL
)


def catalogue(lang: str) -> str:
    """Show every method name and keep the explanations one click away."""
    return "\n\n".join(
        f"<details>\n<summary><b>{g.title}</b><br>{g.names}</summary>\n\n{g.table}\n\n</details>"
        for g in groups(lang, SITE)
    )


def output(code: str) -> str:
    """Run one example in an empty folder."""
    with TemporaryDirectory() as folder, chdir(folder), redirect_stdout(StringIO()) as printed:
        Path("example.py").write_text(code, encoding="utf-8")
        run_path("example.py")
    return printed.getvalue()


def render(page: str, lang: str) -> str:
    """Return the page with current tables and outputs."""
    page = EXAMPLE.sub(lambda m: m[1] + m[2] + output(m[1]), page)
    before, rest = page.split("<!-- methods -->\n")
    _, after = rest.split("<!-- /methods -->")
    return f"{before}<!-- methods -->\n\n{catalogue(lang)}\n\n<!-- /methods -->{after}"


def main() -> None:
    for name, lang in PAGES.items():
        path = ROOT / name
        path.write_text(render(path.read_text(encoding="utf-8"), lang), encoding="utf-8")


if __name__ == "__main__":
    main()
