import numpy as np
import pandas as pd
import pytest
from scipy.optimize import least_squares
from scipy.special import softmax

from prodlift.core.contracts import CrossSection
from prodlift.data import load
from prodlift.obs._overlap import diagnose


def test_nsw_overlap(golden):
    n = load("nsw_mixtape")
    df = pd.concat([n[n.treat == 1], load("cps_mixtape")], ignore_index=True)
    df = df.assign(age2=df.age**2, educ2=df.educ**2)
    names = ("age", "age2", "educ", "educ2", "marr", "nodegree", "black", "hisp", "re74", "re75")
    cs = CrossSection(df, "re78", "treat", names)
    raw = diagnose(cs)
    assert raw.status == "fail"
    t = df.treat.to_numpy() == 1
    x = df[list(names)].to_numpy(float)
    z = (x[~t] - x[t].mean(0)) / x[t].std(0)
    fit = least_squares(lambda b: softmax(z @ b) @ z, np.zeros(len(names)), gtol=1e-12)
    w = np.ones(len(df))
    w[~t] = softmax(z @ fit.x)
    a = diagnose(cs, weights=w)
    ess = a.groups.loc[0, "ess"]
    print(raw.balance.before.abs().max(), a.balance.after.abs().max(), ess)
    assert a.status == "pass"
    assert a.balance.after.abs().max() < 1e-6
    assert ess == pytest.approx(golden("observational.nsw.entropy_balancing_ess"), abs=1e-4)
