"""Time geographic estimators on fixed inputs, excluding data generation."""

from timeit import repeat

import numpy as np
import pandas as pd

import prodlift as pl


def main() -> None:
    panel = pl.sim.panel(n=40, periods=12, start=8, treated=2, staggered=False).data
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "g": list(range(40)) * 2,
            "d": [0] * 40 + [1] * 40,
            "x": np.r_[np.zeros(40), rng.uniform(5, 15, 40)],
            "y": rng.normal(size=80),
        }
    )
    pairs = pl.Trial(frame, "d", 0, (pl.Mean("y", "y"), pl.Mean("x", "x")), strata="g")
    for name, run in (
        ("tbr", lambda: pl.geo.tbr(panel, 100)),
        ("trimmed_match", lambda: pl.geo.trimmed_match(pairs, "y", "x")),
    ):
        run()
        print(name, min(repeat(run, repeat=5, number=100)) * 10, "ms/call")


if __name__ == "__main__":
    main()
