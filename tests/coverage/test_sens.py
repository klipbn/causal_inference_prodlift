import os

import numpy as np
import pandas as pd

import prodlift as pl
from prodlift.sens import dml_ovb


def test_hidden() -> None:
    rng = np.random.default_rng(87)
    results = []
    for seed in range(int(os.getenv("PRODLIFT_RUNS", "300"))):
        x, u, v, w = rng.normal(size=(4, 800))
        d = x + u + v
        y = 2 * d + x + u + w
        cs = pl.CrossSection(pd.DataFrame({"x": x, "d": d, "y": y}), "y", "d", ("x",))
        e = pl.obs.dml_plr(cs, folds=3, repeats=1, seed=seed)
        # U explains half the residual D variance and one third of residual Y.
        b = dml_ovb(e, 1 / 3, 0.5)
        results.append((e.absolute.low <= 2 <= e.absolute.high, b.low <= 2 <= b.high, b.bias))
    ordinary, bounded, bias = np.mean(results, axis=0)
    print(len(results), ordinary, bounded, bias)
    assert (
        ordinary == 0
        and bounded >= (0.935 if len(results) >= 2000 else 0.91)
        and abs(bias - 0.5) < 0.02
    )


def test_null_diagnostics() -> None:
    """Check false alarms under independent treatment and a true null."""
    from prodlift.stats.linear import ols

    rng = np.random.default_rng(870)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    flags = []
    for _ in range(runs):
        x, d, y = rng.normal(size=(3, 800))
        fit = ols(y, np.column_stack([np.ones(len(d)), x, d]), vcov="classic")
        a, b = rng.binomial(400, 0.5, 2)
        log_rr = np.log(a / b)
        margin = 1.96 * np.sqrt(1 / a + 1 / b - 2 / 400)
        rr = pl.Interval(*np.exp([log_rr, log_rr - margin, log_rr + margin]))
        flags.append(
            (
                pl.sens.ovb(fit).rv_alpha > 0,
                pl.sens.evalue(rr).limit > 1,
                pl.sens.rosenbaum(y).gamma > 1,
                pl.sens.tipping_point(fit.coef[-1] - 1.645 * fit.se[-1]).shift > 0,
            )
        )
    rates = np.mean(flags, axis=0)
    print(runs, "null rejection ovb evalue rosenbaum tipping", rates)
    assert np.all(rates <= (0.065 if runs >= 2000 else 0.085))
