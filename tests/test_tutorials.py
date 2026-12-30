"""Check the notebook sources independently of the optional Jupyter environment."""

import json
from pathlib import Path


def test_tutorial_sources() -> None:
    paths = sorted(Path("docs/tutorials").glob("*.ipynb"))
    assert [p.name[:2] for p in paths] == [f"{i:02}" for i in range(1, 9)]
    for path in paths:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["metadata"]["kernelspec"]["name"] == "python3"
        cells = notebook["cells"]
        assert cells[0]["cell_type"] == cells[-1]["cell_type"] == "markdown"
        assert "?" in "".join(cells[0]["source"])
        code = [cell for cell in cells if cell["cell_type"] == "code"]
        assert code, path
        for cell in code:
            assert cell["execution_count"] is None and cell["outputs"] == [], path
            compile("".join(cell["source"]), str(path), "exec")
