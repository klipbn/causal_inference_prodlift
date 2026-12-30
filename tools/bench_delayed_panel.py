"""Measure delayed ATT on two million rows, excluding panel construction."""

from time import perf_counter

import numpy as np
import pandas as pd

from prodlift import Panel
from prodlift.did import att_gt
from prodlift.longterm import maturity_from_table


def main() -> None:
    rng = np.random.default_rng(42)
    t = np.repeat(np.arange(-100, 20), 2)
    table = pd.DataFrame(
        {"t": t, "lag": np.arange(len(t)) % 2, "n": 100, "y": rng.binomial(50, 0.5, len(t))}
    ).iloc[:-1]
    m = maturity_from_table(table, cohort="t", lag="lag", exposed="n", value="y", horizon=2)
    i, t = np.indices((100_000, 20)).reshape(2, -1)
    frame = pd.DataFrame({"i": i, "t": t, "g": (i % 2) * 10, "y": rng.poisson(5, len(i))})
    p = Panel(frame, "i", "t", "y", cohort="g", maturity=m, maturity_mode="correct")
    start = perf_counter()
    e = att_gt(p)
    print(len(frame), perf_counter() - start, e.absolute.value, e.se)


if __name__ == "__main__":
    main()
