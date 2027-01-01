import json
from hashlib import sha256

import pandas as pd
import pytest

import prodlift as lift
from prodlift.core.journal import Journal, verify


def panel(value=2):
    df = pd.DataFrame({"i": ["private-row"] * 2, "t": [1, 2], "y": [1, value], "g": [2, 2]})
    return lift.Panel(df, "i", "t", "y", cohort="g")


@pytest.fixture(params=["memory", "disk"])
def log(request, tmp_path):
    path = tmp_path / "events.jsonl" if request.param == "disk" else None
    j = Journal(path)
    data = panel()
    j.append("create", data)
    for event in ("declare", "run", "run", "explore", "refute"):
        j.append(event, data, "synth.sc", {"x": 1, "z": [2, 3]})
    return j


def test_protocol(log):
    assert log.specifications == 1
    log.append("explore", panel(), "synth.sc", {"z": (2, 3), "x": 1})
    assert log.specifications == 1
    log.append("run", panel(), "synth.sc", {"x": 2, "z": [2, 3]})
    assert log.specifications == 2
    snapshot = json.loads(json.dumps(log.snapshot()))
    assert "private-row" not in json.dumps(snapshot)
    assert verify(snapshot, panel()).status == "pass"
    assert verify(log, panel()).status == "pass"
    changed = verify(log, panel(3))
    assert changed.status == "warn"
    for lang in ("ru", "en"):
        assert all(p.fingerprint() in changed.text(lang) for p in (panel(), panel(3)))
    if log.path:
        assert Journal(log.path).specifications == 2
        assert verify(log.path, panel()).status == "pass"
    lines = snapshot["jsonl"].encode().splitlines(keepends=True)
    for i, line in enumerate(lines, 1):
        event = json.loads(line)
        assert event["number"] == i and event["time"] and event["version"] == lift.__version__
        if i > 1:
            assert event["previous"] == sha256(lines[i - 2]).hexdigest()
    assert snapshot["head"] == {"count": 8, "last": sha256(lines[-1]).hexdigest()}


@pytest.mark.parametrize("change", ["edit", "delete", "swap", "whitespace"])
@pytest.mark.parametrize("index", range(6))
def test_corruption(log, change, index):
    lines = log.snapshot()["jsonl"].splitlines(keepends=True)
    if change == "delete":
        del lines[index]
    elif change == "swap":
        lines[index], lines[index - 1] = lines[index - 1], lines[index]
    elif change == "edit":
        lines[index] = lines[index].replace(panel().fingerprint(), "0" * 64)
    else:
        lines[index] = " " + lines[index]
    payload = "".join(lines).encode()
    if log.path:
        log.path.write_bytes(payload)
    else:
        log._payload = payload
    result = verify(log.path or log, panel())
    assert result.status == "fail" and result.critical
    assert result.text("ru") != result.text("en")
    with pytest.raises(lift.DataProblem):
        log.append("run", panel(), "synth.sc")


def test_missing_head(tmp_path):
    path = tmp_path / "study"
    assert verify(path, panel()).status == "fail"
    Journal(path).append("create", panel())
    (tmp_path / "study.head").unlink()
    assert verify(path, panel()).status == "fail"


def test_no_rows(log):
    with pytest.raises(lift.DataProblem):
        log.append("run", panel(), "synth.sc", {"rows": panel().data})
    assert verify(log, panel()).status == "pass"


@pytest.mark.parametrize(
    "settings",
    [
        lambda df: {"rows": df.to_dict("records")},
        lambda df: {"options": {"sample": (df.to_dict("records")[0],)}},
        lambda df: df.to_dict("records")[0],
        lambda df: {"sample": df.to_dict("list")},
        lambda df: {"sample": df.to_numpy().tolist()},
        lambda df: {"sample": df.to_dict("split")},
    ],
)
def test_reject_serialized_observations_before_write(log, settings):
    data = panel()
    before = log.snapshot()
    with pytest.raises(lift.DataProblem):
        log.append("run", data, "synth.sc", settings(data.data))
    assert log.snapshot() == before
    assert verify(log, data).status == "pass"
