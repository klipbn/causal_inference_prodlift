"""Pinned public datasets. Only load() may access the network."""

import hashlib
import json
import os
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, build_opener

import pandas as pd

from ..core.errors import DataProblem
from ..core.i18n import tr

__all__ = ["available", "load"]
_SOURCES: dict[str, dict[str, Any]] = json.loads(
    Path(__file__).with_name("sources.json").read_text(encoding="utf-8")
)


def available() -> pd.DataFrame:
    """List dataset dimensions, provenance and source licenses offline.

    Examples
    --------
    >>> "prop99" in available()["name"].values
    True
    """
    return pd.DataFrame([dict(name=name, **item) for name, item in _SOURCES.items()])


def _cache() -> Path:
    if root := os.getenv("PRODLIFT_CACHE"):
        return Path(root).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "prodlift"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        # Pinned URLs must never redirect to a different resource or protocol.
        return None


def _download(url: str) -> bytes:
    with build_opener(_NoRedirect()).open(url, timeout=30) as response:
        payload: bytes = response.read()
        return payload


def _verify(name: str, payload: bytes) -> None:
    if hashlib.sha256(payload).hexdigest() != _SOURCES[name]["sha256"]:
        raise DataProblem(tr("data.digest", name=name))


def _discard_invalid(name: str, path: Path) -> None:
    # Another loader may have published valid bytes since the failed read.
    # Only delete a private entry, never unlink the shared path after a stat.
    with TemporaryDirectory(dir=path.parent) as directory:
        moved = Path(directory) / path.name
        try:
            path.rename(moved)
        except FileNotFoundError:
            return
        try:
            _verify(name, moved.read_bytes())
        except DataProblem:
            return
        try:
            os.link(moved, path)
        except FileExistsError:
            # A newer publication wins, just as in _fetch.
            pass


def _cached(name: str, path: Path) -> bytes:
    payload = path.read_bytes()
    try:
        _verify(name, payload)
    except DataProblem:
        _discard_invalid(name, path)
        raise
    return payload


def _fetch(name: str, url: str, path: Path) -> bytes:
    try:
        payload = _download(url)
    except HTTPError:
        raise
    except (URLError, TimeoutError, ConnectionError) as exc:
        raise ConnectionError(tr("data.network", name=name)) from exc
    _verify(name, payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        temp.write_bytes(payload)
        try:
            # Link publishes complete bytes exclusively, even across processes.
            os.link(temp, path)
        except FileExistsError:
            return _cached(name, path)
    return payload


def load(name: str) -> pd.DataFrame:
    """Read a dataset after verifying its SHA-256, including on cache hits.

    Set PRODLIFT_CACHE to override the system cache directory.
    Stata categories retain their value labels.

    Examples
    --------
    >>> load("prop99").shape
    (1209, 4)
    """
    if name not in _SOURCES:
        raise DataProblem(tr("data.unknown_dataset", name=name))
    url: str = _SOURCES[name]["url"]
    if not url.startswith("https://"):
        raise DataProblem(tr("data.https", name=name))
    suffix = Path(url).suffix
    path = _cache() / (name + suffix)
    try:
        payload = _cached(name, path)
    except FileNotFoundError:
        payload = _fetch(name, url, path)
    buffer = BytesIO(payload)
    if suffix == ".dta":
        return pd.read_stata(buffer)
    return pd.read_csv(buffer, sep=";" if name == "prop99" else ",")
