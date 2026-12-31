"""Build a single searchable site in both languages.

Integration after merging, without edits to conf.py or index.md:
- T13.2: docs/_ext/registry.py registers setup(app). Generate methods/index.md
  and its child toctree by builder-inited, before Sphinx discovers documents.
- T13.3: number docs/tutorials/*.ipynb in reading order. Use the python3 kernel.
- T13.4: generate docs/evidence/{golden,coverage,crosscheck}.md before make docs.
  The glob in docs/evidence/index.md includes every sibling automatically.
"""

import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sphinx.application import Sphinx

ROOT = Path(__file__).resolve().parent
project = "prodlift"
extensions = ["myst_nb", "sphinx.ext.autodoc", "numpydoc"]
if (ROOT / "_ext/registry.py").is_file():
    sys.path.insert(0, str(ROOT / "_ext"))
    extensions.append("registry")

nb_execution_mode = "force"
nb_execution_timeout = 60
nb_execution_raise_on_error = True
html_theme = "pydata_sphinx_theme"
html_title = project
html_context = {"default_mode": "auto"}
html_favicon = "_static/mark.svg"
html_static_path = ["_static"]
html_extra_path = ["llms.txt", "../src/prodlift/agent/SKILL.md"]
html_css_files = ["guide.css"]
html_theme_options = {"navigation_with_keys": False, "show_nav_level": 1}
html_search_language = "en"


def add_sections(app: "Sphinx", docname: str, source: list[str]) -> None:
    """Include generated sections after extensions have written their sources."""
    if docname != "index":
        return
    for title, pattern in (("Tutorials", "tutorials/*.ipynb"), ("Methods", "methods/index.md")):
        pages = sorted(ROOT.glob(pattern))
        if pages:
            entries = "\n".join(p.relative_to(ROOT).with_suffix("").as_posix() for p in pages)
            source[0] += f"\n```{{toctree}}\n:hidden:\n:caption: {title}\n\n{entries}\n```\n"


def check_tutorials(app: "Sphinx", env: object) -> None:
    """MyST's timeout applies per cell. Check total kernel time as well."""
    from myst_nb.sphinx_ import NbMetadataCollector
    from sphinx.errors import ExtensionError

    if app.builder.name != "html":
        return
    for path in ROOT.glob("tutorials/*.ipynb"):
        name = path.relative_to(ROOT).with_suffix("").as_posix()
        execution = NbMetadataCollector.get_exec_data(env, name)
        if not execution or not execution["succeeded"] or execution["runtime"] > 60:
            raise ExtensionError(f"{name} must run successfully within 60 seconds")


def setup(app: "Sphinx") -> None:
    app.connect("source-read", add_sections)
    app.connect("env-updated", check_tutorials)
