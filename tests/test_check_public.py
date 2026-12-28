"""Exercise the publication gate in a disposable repository."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_public.py"
EMAIL = "contributor" + "@" + "users.noreply.github.com"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    git(root, "init", "-q")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Contributor")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", EMAIL)
    words = tmp_path / "private"
    words.write_text("project-" + "orchid\n", encoding="utf-8")
    monkeypatch.setenv("PRODLIFT_FORBIDDEN_FILE", str(words))
    (root / "draft").write_text("Public content\n", encoding="utf-8")
    git(root, "add", "draft")
    git(root, "commit", "-qm", "initial")
    return root


def check(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=repo, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "secret",
    [
        "/" + "home/" + "reader/work",
        "/" + "Users/" + "reader/work",
        "C:" + "\\Users\\" + "reader\\work",
        "editor" + "@" + "example.org",
        "ghp_" + "A" * 34,
        "pypi-" + "A" * 34,
        "sk-" + "A" * 34,
        "Project-" + "ORCHID",
        "https://service." + "internal/example",
    ],
)
def test_private_text(repo: Path, secret: str) -> None:
    (repo / "draft").write_text(secret, encoding="utf-8")
    result = check(repo)
    assert result.returncode == 1
    assert "draft" in result.stderr and secret not in result.stderr


def test_clean_and_missing_words(repo: Path) -> None:
    assert check(repo).returncode == 0
    Path(os.environ["PRODLIFT_FORBIDDEN_FILE"]).unlink()
    assert check(repo).returncode == 2


def test_previous_revision(repo: Path) -> None:
    file = repo / "draft"
    file.write_text("project-" + "orchid", encoding="utf-8")
    git(repo, "commit", "-qam", "mistake")
    file.write_text("clean", encoding="utf-8")
    git(repo, "commit", "-qam", "remove")
    assert check(repo).returncode == 1


def test_non_anonymous_author(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "writer" + "@" + "example.org")
    git(repo, "commit", "--allow-empty", "-qm", "change")
    assert check(repo).returncode == 1
