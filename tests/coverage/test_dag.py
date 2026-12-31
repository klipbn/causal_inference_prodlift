import os

import numpy as np
import pandas as pd

from prodlift.dag import Graph


def test_family_error() -> None:
    rng = np.random.default_rng(42)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    graph = Graph("Z->X; Z->Y; Z->W")
    errors = hits = 0
    for _ in range(runs):
        z, x, y, w = rng.normal(size=(4, 150))
        frame = pd.DataFrame({"Z": z, "X": x + z, "Y": y + z, "W": w + z})
        errors += any(c.status == "fail" for c in graph.test(frame))
        frame["Y"] += x
        hits += any(c.status == "fail" for c in graph.test(frame))
    print(runs, errors / runs, hits / runs)
    assert 0.01 <= errors / runs <= (0.065 if runs >= 2000 else 0.085)
    assert hits / runs > 0.95
