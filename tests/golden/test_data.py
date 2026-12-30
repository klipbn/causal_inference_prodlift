from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import prodlift as lift


def test_catalog(golden: Callable[[str], Any]) -> None:
    catalog = lift.data.available().set_index("name")
    print(len(catalog))
    assert catalog.index.is_unique
    assert set(catalog.index) == set(golden("datasets"))
    for name, ref in golden("datasets").items():
        assert catalog.loc[name, "rows"] == ref["rows"]
        assert catalog.loc[name, "columns"] == ref["columns"]
    assert catalog["url"].str.startswith("https://").all()
    assert catalog["license"].str.len().min() > 0


@pytest.mark.parametrize(
    "name",
    [
        "mpdta",
        "prop99",
        "basque",
        "senate",
        "ehec",
        "castle",
        "close_college",
        "nsw_mixtape",
        "cps_mixtape",
        "nhefs_complete",
        "sipp1991",
        "darfur",
    ],
)
def test_shape(
    name: str,
    golden: Callable[[str], Any],
    dataset: Callable[[str], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = golden("datasets." + name)
    frame = dataset(name)
    print(frame.shape)
    assert frame.shape == (ref["rows"], ref["columns"])
    monkeypatch.setattr(lift.data, "_download", lambda *_: pytest.fail("network"))
    pd.testing.assert_frame_equal(frame, lift.data.load(name))


def test_hint(golden: Callable[[str], Any]) -> None:
    with pytest.raises(KeyError, match="sdid"):
        golden("synth.sdi.att")
    att = golden("synth.sdid.att")
    print(att)
    assert att < 0


def test_network_policy(
    dataset: Callable[[str], pd.DataFrame], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def offline(url: str) -> bytes:
        raise TimeoutError

    monkeypatch.setenv("PRODLIFT_CACHE", str(tmp_path))
    monkeypatch.setattr(lift.data, "_download", offline)
    monkeypatch.setenv("PRODLIFT_REQUIRE_DATA", "1")
    with pytest.raises(ConnectionError) as required:
        dataset("prop99")
    monkeypatch.delenv("PRODLIFT_REQUIRE_DATA")
    with pytest.raises(pytest.skip.Exception) as optional:
        dataset("prop99")
    monkeypatch.setattr(lift.data, "_download", lambda *_: b"invalid")
    with pytest.raises(lift.DataProblem, match="SHA-256") as corrupt:
        dataset("prop99")
    print(required.type.__name__, optional.type.__name__, corrupt.type.__name__)
