"""Time all five default learners including prediction on 100k rows."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd

from prodlift import CrossSection, uplift


def main() -> None:
    rng = np.random.default_rng(10)
    x = rng.normal(size=(100_000, 5))
    df = pd.DataFrame(x, columns=list("abcef"))
    d = rng.integers(2, size=len(x))
    y = x[:, 1] + d * (1 + x[:, 0]) + rng.normal(size=len(x))
    cs = CrossSection(df.assign(d=d, y=y), "y", "d", tuple(df))
    start = perf_counter()
    if "--forest" in sys.argv:
        from prodlift.bridge.econml import forest

        pred = forest(cs).predict(x)
        print("forest", perf_counter() - start, np.mean(pred))
        return
    for kind in ("s", "t", "x", "r", "dr"):
        before = perf_counter()
        pred = uplift.learner(cs, kind=kind).predict(x)
        print(kind, perf_counter() - before, np.mean(pred))
    print("total seconds", perf_counter() - start)


if __name__ == "__main__":
    main()
