"""Run both first studies without a documentation toolchain."""

import re
import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize("prefix", ["", "ru/"])
def test_first_report(prefix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = Path(f"docs/{prefix}install.md").read_text(encoding="utf-8")
    example = re.findall(r"^```python\n(.*?)^```", page, re.MULTILINE | re.DOTALL)[0]
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "study.py"
    script.write_text(example, encoding="utf-8")
    runpy.run_path(str(script))
    assert "did.att_gt" in Path("report.html").read_text(encoding="utf-8")
