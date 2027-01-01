"""Time only construction of a shuffled two-million-row panel."""

from time import perf_counter

import numpy as np
import pandas as pd

from prodlift import Panel


def main() -> None:
    rows = np.random.default_rng(42).permutation(2_000_000)
    data = pd.DataFrame({"i": rows // 20, "t": rows % 20, "y": rows, "g": 10})
    start = perf_counter()
    panel = Panel(data, "i", "t", "y", cohort="g")
    elapsed = perf_counter() - start
    print(f"{len(panel.data)} rows in {elapsed:.3f} s")


if __name__ == "__main__":
    main()
