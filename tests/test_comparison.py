"""Keep the dated package comparison reachable and traceable."""

from datetime import date
from pathlib import Path


def test_comparison_sources() -> None:
    docs = Path("docs")
    index = (docs / "index.md").read_text(encoding="utf-8")
    assert "\ncomparison\n" in index.split("```{toctree}")[1].split("```")[0]
    page = (docs / "comparison.md").read_text(encoding="utf-8")
    for package, repository in {
        "StatsPAI": "brycewang-stanford/StatsPAI",
        "diff-diff": "igerber/diff-diff",
        "CausalPy": "pymc-labs/CausalPy",
        "DoWhy": "py-why/dowhy",
        "GeoLift": "facebookincubator/GeoLift",
    }.items():
        (row,) = (line for line in page.splitlines() if line.startswith(f"| [{package} "))
        version = row.split("]")[0].split()[-1]
        assert f"https://pypi.org/project/{package}/{version}/)" in row
        assert f"https://github.com/{repository}/" in row
        assert version in row.split("|")[3]
        date.fromisoformat(row.split("|")[2].strip())


def test_causalpy_recommendations() -> None:
    """Keep both recommendations tied to the experiment named in the release."""
    lines = Path("docs/comparison.md").read_text(encoding="utf-8").splitlines()
    for prefix in ("| [CausalPy ", "- **CausalPy**"):
        (entry,) = (line for line in lines if line.startswith(prefix))
        assert "PanelRegression" in entry
        assert "pipeline" not in entry.lower()
