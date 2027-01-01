"""Keep both translations aligned with the installed package."""

import re
from pathlib import Path

import pytest

import prodlift as lift

DOCS = "https://klipbn.github.io/causal_inference_prodlift/"
PYPI = "https://pypi.org/project/prodlift/"


@pytest.mark.parametrize("name", ["README.md", "README.ru.md"])
def test_readme(name: str) -> None:
    doc = Path(name).read_text(encoding="utf-8")
    assert "```sh\npython -m pip install prodlift\n```" in doc
    catalog = re.search(
        r"<details>.*<!-- methods -->(.*?)<!-- /methods -->.*</details>", doc, re.DOTALL
    )
    assert catalog is not None
    row = r"^\| `([\w.]+)` \| (\w+) \| (\w+) \|$"
    rows = re.findall(row, catalog[1], re.MULTILINE)
    assert rows == re.findall(row, doc, re.MULTILINE)
    assert rows == list(lift.methods()[["id", "needs", "tier"]].itertuples(index=False, name=None))
    example = Path("examples/quickstart.py").read_text(encoding="utf-8")
    assert f"```python\n{example}```" in doc


@pytest.mark.parametrize("name", ["README.md", "README.ru.md", "agent-plan/README.md"])
def test_links(name: str) -> None:
    page = Path(name)
    links = re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8"))
    if page.parent == Path("."):
        docs = DOCS + "ru/index.html" if name == "README.ru.md" else DOCS
        install = DOCS + ("ru/" if name == "README.ru.md" else "") + "install.html"
        external = {docs, install, PYPI}
        assert {link for link in links if "://" in link} == external
        links = [link for link in links if link not in external]
    for link in links:
        assert (page.parent / link.split("#")[0]).exists()
