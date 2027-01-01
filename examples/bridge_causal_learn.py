"""Inspect a PC hypothesis before deciding whether to accept directions."""

import numpy as np
import pandas as pd

import prodlift as lift


def main() -> None:
    x, y, noise = np.random.default_rng(7).normal(size=(3, 500))
    data = pd.DataFrame({"x": x, "y": y, "z": x + y + noise})
    graph = lift.bridge.causal_learn.pc(data, bootstrap=100, seed=123)
    print(graph.summary())


if __name__ == "__main__":
    main()
