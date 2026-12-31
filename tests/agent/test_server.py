import asyncio
import json
import sys

import pandas as pd
import pytest

import prodlift as lift


def test_missing_extra(monkeypatch, tmp_path):
    from prodlift.agent.server import serve
    from prodlift.core.errors import MissingExtra

    monkeypatch.setitem(sys.modules, "mcp.server", None)
    with pytest.raises(MissingExtra, match=r"prodlift\[mcp\]"):
        serve(tmp_path, tmp_path)


def test_stdio(tmp_path):
    mcp = pytest.importorskip("mcp")
    data, reports = tmp_path / "data", tmp_path / "reports"
    for root in (data, reports):
        root.mkdir()
        (root / "sub").mkdir()
        (root / "sub/link").symlink_to(tmp_path)
    frame = pd.DataFrame({"v": [0, 1] * 30, "y": list(range(60))})
    frame.to_csv(data / "sub/input.csv", index=False, encoding="utf-8")
    frame.to_csv(tmp_path / "outside.csv", index=False, encoding="utf-8")
    (data / "link.csv").symlink_to(tmp_path / "outside.csv")
    (reports / "link.md").symlink_to(tmp_path / "outside.md")
    (data / "bad.pkl").write_bytes(b"cos\nsystem\n.")
    args = {
        "kind": "trial",
        "variant": "v",
        "outcome": "y",
        "control": 0,
        "question": "Lift?",
        "assignment": "random",
        "shared_budget": False,
    }
    direct = lift.Study(
        lift.Trial(frame, "v", 0, (lift.Mean("y", "y"),)),
        question="Lift?",
        assignment="random",
        shared_budget=False,
    )
    server = mcp.StdioServerParameters(
        command=sys.executable,
        args=[
            "-I",
            "-m",
            "prodlift.agent",
            "serve",
            "--data-dir",
            str(data),
            "--report-dir",
            str(reports),
        ],
    )

    async def scenario():
        async with mcp.Client(server) as client:
            await _workflow(client, tmp_path, args, direct, reports, frame, data)

    asyncio.run(scenario())


async def _parquet(client, call, frame, data, args, name):
    import pyarrow.parquet as pq

    frame.to_parquet(data / "input.parquet", index=False, engine="pyarrow")
    metadata = pq.read_metadata(data / "input.parquet")
    metadata.set_file_path("https://invalid.invalid/input.parquet")
    metadata.write_metadata_file(data / "external.parquet")
    assert (await client.call_tool("load_table", dict(args, path="external.parquet"))).is_error
    await call("load_table", path="input.parquet", **args)
    assert not (await call("declare", method=name))["before_run"]
    assert (await call("run"))["exploratory"]
    frame.assign(y=frame.y + 1).to_parquet(data / "new.parquet", index=False, engine="pyarrow")
    await call("load_table", path="new.parquet", **args)
    assert (await call("declare", method=name))["before_run"]
    assert not (await call("run"))["exploratory"]


async def _workflow(client, tmp_path, args, direct, reports, frame, data):
    async def call(name, **kwargs):
        reply = await client.call_tool(name, kwargs)
        assert not reply.is_error, reply.content
        return reply.structured_content

    assert {t.name for t in (await client.list_tools()).tools} == {
        "load_table",
        "plan",
        "declare",
        "run",
        "refute",
        "report",
        "methods",
        "guide",
    }
    assert "plan" in (await call("guide", topic="plan"))["text"]
    assert any(
        x["id"] == "experiment.mean"
        for x in (await call("methods", family="experiment"))["methods"]
    )
    for path in (
        "../outside.csv",
        str(tmp_path / "outside.csv"),
        "link.csv",
        "sub/link/outside.csv",
        "bad.pkl",
        "https://invalid.invalid/x.csv",
        "s3://invalid/x.parquet",
        "file:///x.csv",
    ):
        assert (await client.call_tool("load_table", dict(args, path=path))).is_error
    await call("load_table", path="sub/input.csv", **args)
    name = direct.plan().recommended
    assert (await call("plan"))["recommended"] == name
    assert (
        await client.call_tool(
            "declare", {"method": name, "params": {"formula": "__import__('os')"}}
        )
    ).is_error
    for declared in (False, True):
        if declared:
            assert (await call("declare", method=name))["before_run"] == direct.declare(
                name
            ).before_run
        actual = await call("run")
        expected = direct.run()
        assert actual["exploratory"] == expected.exploratory
        assert actual["effect"] == json.loads(expected.effect.to_json())
    assert len((await call("refute"))["checks"]) == len(direct.refute().checks) > 0
    for path in (
        "../outside.md",
        str(tmp_path / "outside.md"),
        "link.md",
        "sub/link/outside.md",
        "out.py",
    ):
        assert (await client.call_tool("report", {"path": path})).is_error
    assert not (tmp_path / "outside.md").exists()
    result = await call("report", path="sub/result.md")
    assert (reports / "sub/result.md").read_text(encoding="utf-8") == result["text"]
    assert (await client.call_tool("report", {"path": "sub/result.md"})).is_error
    assert "Lift?" in result["text"]
    await _parquet(client, call, frame, data, args, name)


def test_without_posix_flags(tmp_path):
    import subprocess

    script = """
import os, sys
from pathlib import Path
from prodlift.core.errors import MissingExtra, DataProblem
for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"):
    if hasattr(os, flag):
        delattr(os, flag)
from prodlift.agent.server import serve
root = Path(sys.argv[1]) / "missing"
sys.modules["mcp.server"] = None
try:
    serve(root, root)
except MissingExtra:
    pass
else:
    raise AssertionError
del sys.modules["mcp.server"]
from importlib.util import find_spec
if os.name != "nt" and find_spec("mcp"):
    try:
        serve(root, root)
    except DataProblem as exc:
        assert "dir_fd" in str(exc)
    else:
        raise AssertionError
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path)], check=True)
