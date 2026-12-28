"""Run with .venv/bin/python tools/compare_prop99.py."""

import numpy as np
import pandas as pd

import prodlift as lift


def prop99() -> lift.Panel:
    """Treat California from 1989 onward."""
    df = lift.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    return lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")


def compare() -> pd.DataFrame:
    """Compare ATT in packs per capita with Arkhangelsky et al. (2021), Table 1."""
    p = prop99()
    estimates = [
        lift.synth.sdid(p, unit_weights=False, time_weights=False),
        lift.synth.sc(p),
        lift.synth.sdid(p),
        lift.synth.matrix_completion(p),
    ]
    return pd.DataFrame(
        {
            "prodlift": [e.absolute.value for e in estimates],
            "Arkhangelsky et al. (2021), Table 1": [-27.3, -19.6, -15.6, -20.2],
        },
        index=["DiD", "SC", "SDID", "MC"],
    )


if __name__ == "__main__":
    print(compare().round(3).to_string())
