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


def _server(mcp, data, reports):
    return mcp.StdioServerParameters(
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

    async def scenario():
        async with mcp.Client(_server(mcp, data, reports)) as client:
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


def _caller(client):
    async def call(name, **kwargs):
        reply = await client.call_tool(name, kwargs)
        assert not reply.is_error, reply.content
        return reply.structured_content

    return call


async def _workflow(client, tmp_path, args, direct, reports, frame, data):
    call = _caller(client)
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


@pytest.mark.parametrize("adjusted", [True, False], ids=["notebook", "unadjusted"])
def test_tutorial(tmp_path, adjusted):
    mcp = pytest.importorskip("mcp")
    data, reports = tmp_path / "data", tmp_path / "reports"
    data.mkdir()
    reports.mkdir()
    panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
    if not adjusted:
        panel = lift.Panel(panel.data, "unit", "t", "y", cohort="g")

    async def scenario():
        async with mcp.Client(_server(mcp, data, reports)) as client:
            await _tutorial(client, _caller(client), data, panel)

    asyncio.run(scenario())


async def _tutorial(client, call, data, panel):
    panel.data.to_parquet(data / "panel.parquet", index=False)
    decision = {"unit_value": 120, "scale": 300, "cost": 9_000_000, "horizon": 26, "min_effect": 5}
    context = {
        "question": "Стало ли больше заказов после запуска доставки?",
        "assignment": "staged",
        "lang": "ru",
    }
    args = dict(
        path="panel.parquet",
        kind="panel",
        unit="unit",
        time="t",
        outcome="y",
        cohort="g",
        covariates=list(panel.covariates),
        decision=decision,
        **context,
    )
    direct = lift.Study(panel, decision=lift.Decision(**decision), **context)
    await call("load_table", **args)
    for bad in (
        {"scale": True},
        {"horizon": 1.5},
        {"cost": "NaN"},
        {"cost": "9000000"},
        {"unit_value": None},
        {"path": "../x"},
        {"horizon": 0},
    ):
        assert (await client.call_tool("load_table", dict(args, decision=decision | bad))).is_error
    method = "did.att_gt"
    for bad in (
        {"robustness": ["../x"]},
        {"robustness": ["experiment.mean"]},
        {"params": {"level": True}},
        {"params": {"level": 1}},
        {"params": {"level": "0.9"}},
    ):
        assert (await client.call_tool("declare", dict(method=method, **bad))).is_error
    alternatives = ["did.imputation", "synth.sdid"]
    direct.declare(method, robustness=alternatives)
    await call("declare", method=method, robustness=alternatives)
    expected = direct.run()
    actual = await call("run")
    assert actual["verdict"] == expected.verdict.code == "stop"
    assert not actual["exploratory"]
    assert actual["effect"] == json.loads(expected.effect.to_json())
    assert actual["robustness"] == [json.loads(e.to_json()) for e in expected.robustness]
    assert actual["money"] == {k: v for k, v in vars(expected.money).items() if k != "draws"}
    checks = direct.refute().checks
    assert (await call("refute"))["checks"] == [
        {"id": c.id, "status": c.status, "critical": c.critical, "text": c.text("ru")}
        for c in checks
    ]
    await call("declare", method=method, params={"level": 0.9})
    assert (await call("run"))["effect"]["level"] == 0.9


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_inputs(bad):
    pytest.importorskip("mcp")
    from prodlift.agent.server import _decision_type

    inputs = _decision_type()
    for field in ("unit_value", "scale", "cost", "half_life", "min_effect", "max_loss", "horizon"):
        with pytest.raises(ValueError):
            inputs.model_validate({"unit_value": 1, "scale": 1, field: bad})
