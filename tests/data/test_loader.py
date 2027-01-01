import hashlib
from pathlib import Path

import pytest

import prodlift as lift

CSV = b"x;y\n1;2\n"


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PRODLIFT_CACHE", str(tmp_path))
    monkeypatch.setitem(lift.data._SOURCES["prop99"], "sha256", hashlib.sha256(CSV).hexdigest())
    monkeypatch.setattr(lift.data, "_download", lambda *_: CSV)
    return tmp_path / "prop99.csv"


def test_tamper(cache: Path) -> None:
    assert lift.data.load("prop99").values.tolist() == [[1, 2]]
    cache.write_bytes(b"invalid")
    with pytest.raises(lift.DataProblem, match="SHA-256"):
        lift.data.load("prop99")
    assert not cache.exists()


def test_bad_download(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lift.data, "_download", lambda *_: b"bad")
    with pytest.raises(lift.DataProblem, match="SHA-256"):
        lift.data.load("prop99")
    assert not cache.exists()


def test_race(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def competing(url: str) -> bytes:
        cache.write_bytes(CSV)
        cache.chmod(0o400)
        return CSV

    monkeypatch.setattr(lift.data, "_download", competing)
    assert lift.data.load("prop99").shape == (1, 2)
    assert not cache.stat().st_mode & 0o200
    assert list(cache.parent.iterdir()) == [cache]


@pytest.mark.parametrize("name", ["../prop99", "mpdta_r_attgt", "mpdta_r_aggte"])
def test_private(name: str) -> None:
    with pytest.raises(lift.DataProblem, match="available"):
        lift.data.load(name)


@pytest.mark.parametrize("publish_again", [False, True])
def test_republication_during_cleanup(
    cache: Path, monkeypatch: pytest.MonkeyPatch, publish_again: bool
) -> None:
    cache.write_bytes(b"invalid")
    replacement = cache.with_suffix(".new")
    replacement.write_bytes(CSV)
    original = replacement.stat()
    unlink = Path.unlink
    rename = Path.rename

    def interleave(path: Path) -> None:
        if path == cache and replacement.exists():
            replacement.replace(cache)

    def competing_unlink(path: Path, missing_ok: bool = False) -> None:
        interleave(path)
        unlink(path, missing_ok=missing_ok)

    def competing_rename(path: Path, target: Path) -> Path:
        interleave(path)
        nonlocal original
        moved = rename(path, target)
        if publish_again and path == cache:
            cache.write_bytes(CSV)
            original = cache.stat()
        return moved

    monkeypatch.setattr(Path, "unlink", competing_unlink)
    monkeypatch.setattr(Path, "rename", competing_rename)
    with pytest.raises(lift.DataProblem, match="SHA-256"):
        lift.data.load("prop99")
    assert cache.exists() and cache.stat().st_ino == original.st_ino
    assert cache.read_bytes() == CSV
