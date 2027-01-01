import os

import numpy as np
import pandas as pd

from prodlift import CrossSection, iv


def test_shift_share():
    rng = np.random.default_rng(42)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    shares = np.repeat(np.eye(20), 15, axis=0)
    estimates, regional, shock, covered, wald = [], [], [], [], []
    for _ in range(runs):
        g, common = rng.normal(size=(2, 20))
        u, v = rng.normal(size=(2, len(shares)))
        z = shares @ g
        d = z + u
        y = 2 * d + shares @ common + v
        cs = CrossSection(pd.DataFrame({"y": y, "d": d, "z": z}), "y", "d")
        e = iv.shift_share(cs, shares, g)
        b = e.absolute.value
        estimates.append(b)
        shock.append(e.se)
        residual = y - b * d
        regional.append(
            np.linalg.norm((z - z.mean()) * (residual - residual.mean())) / abs((z - z.mean()) @ d)
        )
        covered.append(e.absolute.low <= 2 <= e.absolute.high)
        wald.append(abs(b - 2) <= 2.100922 * e.se)
    error = np.abs(np.array(estimates) - 2)
    naive = np.mean(error <= 1.96 * np.array(regional))
    print(
        "regional, shock SE, regional coverage, AR, Wald, bias",
        np.mean(regional),
        np.mean(shock),
        naive,
        np.mean(covered),
        np.mean(wald),
        np.mean(estimates) - 2,
    )
    assert np.mean(regional) < np.mean(shock) and naive < 0.91
    for rate in (np.mean(covered), np.mean(wald)):
        assert 0.935 <= rate <= 0.965 if runs >= 2000 else 0.91 <= rate <= 0.985
    assert abs(np.mean(estimates) - 2) < (0.1 if runs >= 2000 else 0.2) * np.std(estimates)
