"""Local checks for file capabilities, diagnostics and publication scans."""

from pathlib import Path

import pytest

from prodlift.agent.server import _checked, _directory, _open, _read
from prodlift.core.errors import DataProblem
from tools.check_public import rules, scan


def test_input_cannot_alias_an_external_file(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("value\n1\n", encoding="utf-8")
    (data / "alias.csv").hardlink_to(outside)
    with _directory(data, data.parts[1:]) as root, pytest.raises(DataProblem):
        _read(root, "alias.csv")


def test_recheck_subdirectory_on_every_access(tmp_path: Path) -> None:
    data = tmp_path / "data"
    sub = data / "sub"
    sub.mkdir(parents=True)
    (sub / "in.csv").write_text("value\n1\n", encoding="utf-8")
    with _directory(data, data.parts[1:]) as root:
        assert _read(root, "sub/in.csv").iloc[0, 0] == 1
        sub.rename(tmp_path / "moved")
        sub.symlink_to(tmp_path / "moved", target_is_directory=True)
        with pytest.raises(DataProblem):
            _read(root, "sub/in.csv")
        with pytest.raises(DataProblem):
            _open(root, "sub/out.html", write=True)
        assert not (sub / "out.html").exists()


def test_parser_error_is_private(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError

    (tmp_path / "input.csv").write_bytes(b"x\n\xff")
    with _directory(tmp_path, tmp_path.parts[1:]) as root, pytest.raises(ToolError) as error:
        _checked(_read)(root, "input.csv")
    assert "0xff" not in str(error.value)
    assert error.value.__suppress_context__ and error.value.__cause__ is None


@pytest.mark.parametrize("prefix", ["ghs_", "gho_", "ghr_", "ghu_"])
def test_credential_diagnostics(prefix: str, capsys: pytest.CaptureFixture[str]) -> None:
    sample = prefix + "a" * 36
    assert scan("history", sample, rules())
    assert sample not in capsys.readouterr().err


def test_method_provenance() -> None:
    from prodlift.core.registry import methods

    evidence = Path(__file__).parents[2] / "docs/evidence/security.md"
    rows = evidence.read_text(encoding="utf-8").splitlines()
    for method in methods().itertuples():
        assert method.references
        prefix = f"| `{method.id}` |"
        (row,) = [line for line in rows if line.startswith(prefix)]
        for reference in method.references:
            assert f"`{reference}`" in row


def test_root_identity(tmp_path: Path) -> None:
    import os

    from prodlift.agent.server import _root

    data = tmp_path / "data"
    data.mkdir()
    with _directory(data, data.parts[1:]) as handle:
        assert _root(data, handle) == handle
        if os.name == "nt":
            with pytest.raises(PermissionError):
                data.rename(tmp_path / "moved")
        else:
            data.rename(tmp_path / "moved")
            data.mkdir()
            with pytest.raises(DataProblem):
                _root(data, handle)
