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
