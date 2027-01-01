"""Check the release gate locally without invoking a publisher."""

from pathlib import Path

import pytest

import prodlift
from tools import check_release


@pytest.mark.parametrize(
    ("tag", "heading"),
    [
        ("v0.9.1", "0.9.0 (2026-12-29)"),
        ("v0.9.0", "0.9.0 (Unreleased)"),
        ("v0.9.0", "0.8.0 (2026-12-29)"),
    ],
)
def test_release_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tag: str, heading: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prodlift, "__version__", "0.9.0")
    monkeypatch.setenv("GITHUB_REF", f"refs/tags/{tag}")
    log = Path("CHANGELOG.md")
    log.write_text(f"## {heading}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        check_release.main()
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v0.9.0")
    log.write_text("## 0.9.0 (2026-12-29)\n", encoding="utf-8")
    check_release.main()
