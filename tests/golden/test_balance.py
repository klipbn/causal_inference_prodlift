import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root
from scipy.special import softmax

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
    # Independently solve the normalized moment equations without an intercept.
    t = df.treat.to_numpy() == 1
    x = df[list(names)].to_numpy(dtype=float)
    z = (x[~t] - x[t].mean(axis=0)) / x[t].std(axis=0)
    solution = root(lambda beta: z.T @ softmax(z @ beta), np.zeros(len(names)), tol=1e-11)
    assert solution.success
    weights = softmax(z @ solution.x)
    assert np.max(np.abs(z.T @ weights)) < 1e-9
    y = df.re78.to_numpy()
    reference = y[t].mean(dtype=float) - weights @ y[~t]
    print("float64 reference", reference)
    assert e.absolute.value == pytest.approx(reference, abs=1e-7)

    # make_golden.py reduces only the treated mean in the source dtype.
    source_delta = float(y[t].mean()) - y[t].mean(dtype=float)
    assert e.absolute.value + source_delta == pytest.approx(
        golden("observational.nsw.entropy_balancing_att"), abs=1e-4
    )
    assert a.groups.ess[0] == pytest.approx(
        golden("observational.nsw.entropy_balancing_ess"), abs=1e-4
    )
