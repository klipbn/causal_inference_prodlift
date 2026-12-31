"""Check the agent workflow against the installed API."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import prodlift as lift

SKILL = Path(lift.__file__).parent / "agent" / "SKILL.md"


def test_workflow(capsys: pytest.CaptureFixture[str]) -> None:
    skill = SKILL.read_text(encoding="utf-8")
    assert len(skill.splitlines()) <= 150
    assert skill.startswith("---\nname: prodlift\ndescription: ")
    for lang in ("en", "ru"):
        lift.guide(lang=lang)
        guide = capsys.readouterr().out
        for document in (guide, skill):
            for claim in lift.Claim:
                assert f"`{claim.value}`" in document
            calls = re.findall(r"([\w.]+)\(", document)
            steps = ["study." + step for step in ["plan", "declare", "run", "refute", "report"]]
            assert [call for call in calls if call in steps] == steps
            for call in calls:
                owner, name = call.split(".")
                assert callable(getattr({"lift": lift, "study": lift.Study}[owner], name))
        lift.guide("data", lang=lang)
        data = capsys.readouterr().out.strip()
        assert data and data in guide and "study.run" not in data
    with pytest.raises(ValueError):
        lift.guide("missing")


def install(target: Path) -> int:
    result = subprocess.run(
        [sys.executable, "-m", "prodlift.agent", "install", "--target", str(target)],
        check=False,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PRODLIFT_LANG": "en"},
    )
    if result.returncode:
        assert "Cannot install SKILL.md" in result.stderr
    return result.returncode


def test_install(tmp_path: Path) -> None:
    assert install(tmp_path) == 0
    dest = tmp_path / "SKILL.md"
    assert dest.read_bytes() == SKILL.read_bytes()
    dest.write_text("mine", encoding="utf-8")
    assert install(tmp_path) != 0
    assert dest.read_bytes() == b"mine"


def test_links(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)
    assert install(link / "nested") != 0
    (tmp_path / "SKILL.md").symlink_to(outside / "new")
    assert install(tmp_path) != 0
    assert not list(outside.iterdir())


def test_nested_install_and_traversal(tmp_path: Path) -> None:
    assert install(tmp_path / "sub" / ".." / "escape") != 0
    assert not (tmp_path / "escape").exists()
    target = tmp_path / "nested" / "навык"
    assert install(target) == 0
    assert (target / "SKILL.md").read_bytes() == SKILL.read_bytes()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction")
def test_junction(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "junction"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True)
    assert install(link / "nested") != 0
    assert not list(outside.iterdir())
