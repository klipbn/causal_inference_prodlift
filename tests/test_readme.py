"""Keep both translations aligned with the installed package."""

import re
from pathlib import Path

import pytest

import prodlift as lift


@pytest.mark.parametrize("name", ["README.md", "README.ru.md"])
def test_readme(name: str) -> None:
    doc = Path(name).read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([\w.]+)` \| (\w+) \| (\w+) \|$", doc, re.MULTILINE)
    assert rows == list(lift.methods()[["id", "needs", "tier"]].itertuples(index=False, name=None))
    example = Path("examples/quickstart.py").read_text(encoding="utf-8")
    assert f"```python\n{example}```" in doc


@pytest.mark.parametrize("name", ["README.md", "README.ru.md", "agent-plan/README.md"])
def test_links(name: str) -> None:
    page = Path(name)
    for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
        assert (page.parent / link.split("#")[0]).exists()
