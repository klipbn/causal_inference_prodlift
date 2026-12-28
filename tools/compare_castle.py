"""Run with uv run --locked python tools/compare_castle.py.

Compare log homicide estimates (cluster SE). Two-period DiD uses the first
adoption and units still untreated. Switchers estimates the launch effect.
LP and stacked use horizons 0 and 1. Castle supplies neither a dose nor an
eligible subgroup, so continuous and triple are inapplicable.
"""

import numpy as np
import pandas as pd

import prodlift as lift


def compare() -> pd.DataFrame:
    d = lift.data.load("castle")
    d["y"] = np.log(d.homicide)
    start = d.sid.map(d[d.post > 0].groupby("sid").year.min())
    results = {}
    for shift, label in [(0, "first post"), (-1, "one year earlier")]:
        d["g"] = start + shift
        p = lift.Panel(d, "sid", "year", "y", cohort="g")
        first = d.g.min()
        pair = d[d.year.isin([first - 1, first])].copy()
        pair["g"] = pair.g.where(pair.g == first)
        estimates = [
            lift.did.two_by_two(lift.Panel(pair, "sid", "year", "y", cohort="g")),
            lift.did.att_gt(p, control="never"),
            lift.did.imputation(p),
            lift.did.interaction_weighted(p),
            lift.did.etwfe(p),
            lift.did.stacked(p, pre=1, post=1),
            lift.did.lp(p, pre=1, post=1),
            lift.did.switchers(p),
            lift.did.twfe(p),
        ]
        results[label] = {e.method: f"{e.absolute.value:.5f} ({e.se:.5f})" for e in estimates}
    return pd.DataFrame(results)


if __name__ == "__main__":
    print(compare().to_string())
