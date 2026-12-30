"""Exercise the Sphinx source generator without requiring the docs extras."""

import re
import runpy
from pathlib import Path

import prodlift as lift
from docs._ext.registry import generate


def test_method_pages(tmp_path: Path) -> None:
    generate(tmp_path)
    folder = tmp_path / "methods"
    index = (folder / "index.md").read_text(encoding="utf-8")
    methods = lift.methods()
    assert len(methods) >= 100
    assert {p.stem for p in folder.glob("*.md")} == {"index", *methods.id}
    for row in methods.itertuples():
        spec = lift.method(row.id)
        page = (folder / f"{row.id}.md").read_text(encoding="utf-8")
        assert row.id in index.splitlines()
        intro = page.split("## When")[0]
        assert f"**{row.tier}**" in intro
        if row.tier == "experimental":
            assert "```{warning}" in intro and len(intro.split("experimental**")[1]) > 50
        for title in (
            "When to use",
            "Assumptions",
            "Formula",
            "Example",
            "Evidence",
            "When to avoid",
            "Sources",
        ):
            assert f"## {title}" in page
        for token in (*spec.references, *spec.golden, *spec.coverage):
            assert token in page
        example = re.findall(r"^```python\n(.*?)^```", page, re.MULTILINE | re.DOTALL)[0]
        assert "{reason}" not in page
        script = tmp_path / f"{row.id}.py"
        script.write_text(example, encoding="utf-8")
        try:
            runpy.run_path(str(script))
        except lift.MissingExtra as exc:
            assert row.id in {
                "bridge.causal_learn.pc",
                "bridge.causalml.tree",
                "bridge.causalpy.synthetic_control",
                "bridge.dowhy.attribute",
                "bridge.dowhy.refute",
                "bridge.pyfixest.feols",
                "bridge.stochtree.bcf",
            } and str(exc)


def test_evidence_refresh(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    generate(tmp_path)
    page = tmp_path / "methods/did.att_gt.md"
    assert "did_mpdta.r_did_attgt" in page.read_text(encoding="utf-8")
    (evidence / "coverage.md").write_text(
        "| Method | Coverage |\n|---|---|\n| `did.att_gt` | 94.1% |\n| did.twfe | 88% |\n",
        encoding="utf-8",
    )
    generate(tmp_path)
    updated = page.read_text(encoding="utf-8")
    assert "../evidence/coverage.md" in updated
    assert "94.1%" in updated and "88%" not in updated
