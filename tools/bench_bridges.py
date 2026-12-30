"""Time one public adapter on generated data, including its lazy import."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd

import prodlift as lift
from prodlift import bridge


def main(name: str) -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(size=800)
    d = rng.integers(2, size=len(x))
    y = x + d * (1 + 3 * np.sign(x)) + rng.normal(size=len(x))
    df = pd.DataFrame({"x": x, "d": d, "y": y})
    cs = lift.CrossSection(df, "y", "d", ("x",))
    a, b = rng.normal(size=(2, 40))
    t = np.arange(40)
    treated = 0.25 * a + 0.75 * b + 3 * (t >= 30) + rng.normal(0, 0.1, len(t))
    frame = pd.DataFrame(
        {"i": np.repeat(range(3), 40), "t": np.tile(t, 3), "y": np.r_[treated, a, b]}
    )
    panel = lift.Panel(
        frame.assign(d=((frame.i == 0) & (frame.t >= 30)).astype(int)), "i", "t", "y", treated="d"
    )
    graph = lift.dag.Graph("x -> y")
    effect = lift.obs.aipw(cs)
    calls = {
        "tree": lambda: bridge.causalml.tree(cs, seed=4),
        "bcf": lambda: bridge.stochtree.bcf(cs, seed=4),
        "refute": lambda: bridge.dowhy.refute(effect, cs),
        "attribute": lambda: bridge.dowhy.attribute(df, df.assign(y=df.y + 4), graph),
        "synthetic_control": lambda: bridge.causalpy.synthetic_control(
            panel, draws=150, tune=150, seed=8
        ),
    }
    start = perf_counter()
    result = calls[name]()
    print(name, result.meta["package_version"], round(perf_counter() - start, 3), "s")


if __name__ == "__main__":
    main(sys.argv[1])
