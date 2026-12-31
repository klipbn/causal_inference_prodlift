"""Prepare the audit inputs. The external estimators receive only the tables."""

from pathlib import Path

import numpy as np
import pandas as pd


def supplemental() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(20261231)
    n = 2400
    cluster = np.repeat(np.arange(120), 20)
    z = (cluster % 2).astype(int)
    x = rng.normal(size=n)
    d = (rng.random(n) < 0.2 + 0.48 * z).astype(int)
    y = 50 + 1.4 * d + 8 * x + rng.normal(size=120)[cluster] + rng.normal(size=n)
    trials = pd.DataFrame(
        {
            "treat": z,
            "re78": y,
            "re75": x,
            "educ": rng.integers(1, 18, n),
            "group": cluster,
            "exposed": d,
        }
    )
    i, t = np.indices((150, 9)).reshape(2, -1)
    g = np.choose(i % 3, [0, 4, 6])
    outcome = rng.normal(size=150)[i] + 0.7 * t + 2 * (t >= g) * (g > 0) + rng.normal(size=len(i))
    panel = pd.DataFrame({"countyreal": i, "year": t, "first.treat": g, "lemp": outcome})
    z, x, u, e = rng.normal(size=(4, 1600))
    d = 0.7 * z + 0.4 * x + u
    instrument = pd.DataFrame({"z": z, "x": x, "d": d, "y": 1.5 * d + x + 0.6 * u + e})
    x, v, h = rng.normal(size=(3, 1500))
    d = rng.binomial(1, 1 / (1 + np.exp(-0.45 * x + 0.25 * v)))
    observed = pd.DataFrame({"d": d, "x": x, "v": v, "y": 1.3 * d + 2 * x - v + h})
    t = np.arange(45)
    shock = rng.normal(size=(45, 3))
    y = 60 + np.cos(t * 0.6)[:, None] + shock @ rng.normal(size=(3, 22)) + rng.normal(size=(45, 22))
    y[32:, 0] += 1.3
    donors = pd.DataFrame(y, columns=["California"] + [f"R{j}" for j in range(1, 22)])
    donors["Year"] = t
    synthetic = donors.melt("Year", var_name="State", value_name="PacksPerCapita")
    return {
        "other_trial": trials,
        "other_panel": panel,
        "other_iv": instrument,
        "other_obs": observed,
        "other_synth": synthetic,
    }


def prepare(out: Path) -> None:
    from prodlift.data import load

    names = [
        "mpdta",
        "ehec",
        "castle",
        "nsw_mixtape",
        "nhefs_complete",
        "sipp1991",
        "darfur",
        "close_college",
        "senate",
        "prop99",
    ]
    tables = {name: load(name) for name in names}
    out.mkdir(exist_ok=True)
    for name, df in (tables | supplemental()).items():
        df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8", float_format="%.17g")


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]))
