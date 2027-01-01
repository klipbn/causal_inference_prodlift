"""Time both long-term estimators on a trial with a direct outcome path."""

from timeit import repeat

import numpy as np
import pandas as pd

from prodlift import Mean, Trial
from prodlift.longterm import ppi, surrogate_index


def main() -> None:
    rng = np.random.default_rng(11)
    n = 20_000
    a = np.repeat([0, 1], n // 2)
    m = np.arange(n) % 4 == 0
    s = rng.normal(size=n) + 0.3 * a
    y = np.where(m, 2 * s + a + rng.normal(size=n), np.nan)
    h = rng.normal(size=n)
    history = pd.DataFrame({"s": h, "y": 2 * h + rng.normal(size=n)})
    df = pd.DataFrame({"a": a, "s": s, "m": m, "y": y})
    trial = Trial(df, "a", 0, (Mean("s", "s"),))
    for run in (
        lambda: ppi(trial, metric="y", surrogates=["s"], labeled="m"),
        lambda: surrogate_index(trial, history=history, surrogates=["s"], outcome="y"),
    ):
        result = run()
        seconds = np.median(repeat(run, number=1, repeat=9))
        print(result.method, result.absolute, f"{seconds * 1000:.2f} ms")


if __name__ == "__main__":
    main()
