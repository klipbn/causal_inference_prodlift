import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift.obs._overlap import diagnose


def test_entropy_nsw(golden):
    n = lift.data.load("nsw_mixtape")
    df = pd.concat([n[n.treat == 1], lift.data.load("cps_mixtape")], ignore_index=True)
    df = df.assign(age2=df.age**2, educ2=df.educ**2)
    names = ("age", "age2", "educ", "educ2", "marr", "nodegree", "black", "hisp", "re74", "re75")
    cs = lift.CrossSection(df, "re78", "treat", names)
    e = lift.obs.entropy_balance(cs)
    a = diagnose(cs, weights=e.tables["weights"].weight)
    print(e.absolute.value, a.groups.ess[0], a.balance.after.abs().max(), a.status)
    assert a.status == "pass"
    assert a.balance.after.abs().max() < 1e-6
    # The reference generator averages unweighted treated outcomes in source
    # precision (float32). Compare both reductions without weakening tolerance.
    t = df.treat.to_numpy() == 1
    y = df.re78.to_numpy()
    baseline = np.average(y[~t], weights=a.weights[~t])
    source_att = float(y[t].mean()) - baseline
    print("source ATT", source_att)
    assert e.absolute.value == pytest.approx(y[t].mean(dtype=float) - baseline, abs=1e-9)
    assert source_att == pytest.approx(golden("observational.nsw.entropy_balancing_att"), abs=1e-4)
    assert a.groups.ess[0] == pytest.approx(
        golden("observational.nsw.entropy_balancing_ess"), abs=1e-4
    )
