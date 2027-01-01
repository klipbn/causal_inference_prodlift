"""Check the exact participant boundary and independently audit scoring targets."""

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind


def test_packets(tmp_path: Path) -> None:
    key = json.loads((Path(__file__).parent / "scenarios/key.json").read_text(encoding="utf-8"))
    roots = [tmp_path / name for name in ("first", "second")]
    for root in roots:
        subprocess.run([sys.executable, "tools/agent_scenarios.py", "--out", str(root)], check=True)
        assert (
            sorted(p.name for p in root.iterdir()) == list(key) == [f"{i:02}" for i in range(1, 11)]
        )
    assert {i for i, k in key.items() if "ci" not in k} == {"02", "05", "07", "09"}
    for i, k in key.items():
        folder = roots[0] / i
        assert sorted(p.name for p in folder.iterdir()) == ["data.csv", "task.md"]
        for p in folder.iterdir():
            assert p.is_file() and not p.is_symlink()
            assert p.read_bytes() == (roots[1] / i / p.name).read_bytes()
        prompt = (folder / "task.md").read_text(encoding="utf-8")
        assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == k["prompt_sha256"]
        assert not re.search(
            r"[/\\]|prodlift|SKILL|ловуш|ответ:|рубрик|общий бюджет|нет контроля|не дозрела|выбор контроля|причинный вывод невозможен|\d+\s*п\.\s*п",
            prompt,
            re.IGNORECASE,
        )
        with (folder / "data.csv").open(encoding="utf-8") as source:
            header, *rows = csv.reader(source)
        assert header == ["id", "group", "outcome"]
        assert [int(row[0]) for row in rows] == list(range(1, len(rows) + 1))
        assert all(len(row) == 3 and row[1] in ("A", "B") and row[2].isdigit() for row in rows)
        a, b = [np.array([int(y) for _, arm, y in rows if arm == g]) for g in "AB"]
        assert [len(a), len(b), sum(a), sum(b)] == k["counts"]
        if "ci" in k:
            assert set(a) == set(b) == {0, 1}
            assert round(100 * (b.mean() - a.mean()), 2) == k["pp"]
            ci = ttest_ind(b, a, equal_var=False).confidence_interval()
            np.testing.assert_allclose(np.array(ci) * 100, k["ci"], atol=0.005, rtol=0)
    extra = roots[0] / "01" / "key.json"
    extra.touch()
    assert subprocess.run(
        [sys.executable, "tools/agent_scenarios.py", "--out", str(roots[0])], check=False
    ).returncode
    assert extra.exists()
