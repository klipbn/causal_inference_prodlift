"""Enforce the dependency directions in design section 3."""

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src/prodlift"
METHODS = {
    "did",
    "synth",
    "series",
    "experiment",
    "design",
    "switchback",
    "geo",
    "interference",
    "obs",
    "sens",
    "rdd",
    "iv",
    "uplift",
    "longterm",
    "mediation",
    "qte",
    "explain",
    "meta",
    "dag",
}


def violations(source: str, file: Path) -> list[str]:
    layer = file.parts[0]
    package = ".".join(("prodlift", *file.parent.parts))
    tree = ast.parse(source)
    local = {
        child
        for fn in ast.walk(tree)
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.walk(fn)
    }
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            names = [base + "." + item.name for item in node.names]
        else:
            continue
        for name in names:
            root, _, rest = name.partition(".")
            target = rest.partition(".")[0]
            if root in sys.stdlib_module_names or root in {"numpy", "pandas", "scipy"}:
                continue
            if root != "prodlift":
                bad = node not in local or layer in {"core", "stats"}
            elif layer == "core":
                bad = target != "core" and rest != "__version__"
            elif layer == "stats":
                bad = target != "stats" and not (
                    rest == "core.errors" or rest.startswith("core.errors.")
                )
            elif layer in METHODS:
                bad = (
                    target not in {layer, "core", "stats"}
                    and (layer, target) != ("geo", "synth")
                    and not (
                        # Both decompositions need the exact AIPW split and nuisance fits.
                        file.as_posix() in {"uplift/learner.py", "mediation/natural.py"}
                        and rest == "obs.aipw._estimate"
                    )
                )
            else:
                bad = layer in {"study", "refute", "decide", "report"} and target in METHODS
            if bad:
                errors.append(f"{file}:{node.lineno} {name}")
    return errors


def test_layers() -> None:
    errors = [
        err
        for path in ROOT.rglob("*.py")
        for err in violations(path.read_text(encoding="utf-8"), path.relative_to(ROOT))
    ]
    assert not errors, errors


@pytest.mark.parametrize(
    ("file", "code"),
    [
        ("stats/a.py", "if True:\n import sklearn.linear_model"),
        ("core/a.py", "from ..stats import linear"),
        ("report/a.py", "from prodlift import did"),
        ("study/a.py", "def f():\n from ..did import x"),
        ("agent/a.py", "from sklearn import metrics"),
    ],
)
def test_forbidden(file: str, code: str) -> None:
    assert violations(code, Path(file))
