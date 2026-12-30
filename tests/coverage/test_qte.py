import os

import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection, Panel, qte


@pytest.mark.parametrize("cic", [False, True])
def test_qte(cic):
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    rng = np.random.default_rng(432)
    n = 2000
    records = []
    for _ in range(runs):
        x, z = rng.normal(size=(2, n))
        if cic:
            d = np.arange(n) >= n // 2
            y = np.column_stack((x, 0.6 * x + 0.8 * z + 1)).ravel()
            p = Panel(
                pd.DataFrame(
                    {
                        "i": np.repeat(np.arange(n), 2),
                        "t": [0, 1] * n,
                        "d": np.column_stack((np.zeros(n), d)).ravel(),
                        "y": y,
                    }
                ),
                "i",
                "t",
                "y",
                treated="d",
            )
            estimates = qte.changes_in_changes(p, q=[0.5, 0.9])
        else:
            d = rng.random(n) < 1 / (1 + np.exp(-0.6 * x))
            cs = CrossSection(
                pd.DataFrame({"y": x + z, "x": x, "d": d.astype(int)}), "y", "d", ("x",)
            )
            estimates = qte.effect(cs, q=[0.5, 0.9])
        records.append(estimates[0].tables["quantiles"])
    frame = pd.concat(records)
    low, high, bias = (0.935, 0.965, 0.1) if runs >= 2000 else (0.91, 0.985, 0.2)
    for q, f in frame.groupby("q"):
        hit = ((f.low <= 0) & (f.high >= 0)).mean()
        ratio = abs(f.value.mean()) / f.se.mean()
        print(cic, q, hit, 1 - hit, ratio)
        assert (
            low <= hit <= high and ratio <= bias and 1 - hit <= (0.065 if runs >= 2000 else 0.085)
        )
    band = (
        ((frame.band_low <= 0) & (frame.band_high >= 0))
        .to_numpy()
        .reshape(-1, 2)
        .all(axis=1)
        .mean()
    )
    print("band", band)
    assert low <= band <= high
