import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root
from scipy.special import softmax

import prodlift as lift
from prodlift.obs._overlap import diagnose


@pytest.fixture(scope="module")
def nsw():
    n = lift.data.load("nsw_mixtape")
    df = pd.concat([n[n.treat == 1], lift.data.load("cps_mixtape")], ignore_index=True)
    df = df.assign(age2=df.age**2, educ2=df.educ**2)
    names = ("age", "age2", "educ", "educ2", "marr", "nodegree", "black", "hisp", "re74", "re75")
    return df, names


@pytest.fixture(scope="module")
def fitted_nsw(nsw):
    df, names = nsw
    cs = lift.CrossSection(df, "re78", "treat", names)
    return cs, lift.obs.entropy_balance(cs)


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="make_golden.py averages treated re78 in float32, while CrossSection uses float64",
)
def test_entropy_nsw_golden_att(fitted_nsw, golden):
    _, effect = fitted_nsw
    target = golden("observational.nsw.entropy_balancing_att")
    print(effect.absolute.value, target, abs(effect.absolute.value - target))
    assert effect.absolute.value == pytest.approx(target, abs=1e-4, rel=0)


def test_entropy_nsw_balance(fitted_nsw, golden):
    cs, e = fitted_nsw
    a = diagnose(cs, weights=e.tables["weights"].weight)
    print(e.absolute.value, a.groups.ess[0], a.balance.after.abs().max(), a.status)
    assert a.status == "pass"
    assert a.balance.after.abs().max() < 1e-6
    assert a.groups.ess[0] == pytest.approx(
        golden("observational.nsw.entropy_balancing_ess"), abs=1e-4, rel=0
    )


@pytest.fixture(scope="module")
def independent_nsw(nsw):
    df, names = nsw
    # Independently solve the normalized moment equations without an intercept.
    t = df.treat.to_numpy() == 1
    x = df[list(names)].to_numpy(dtype=float)
    z = (x[~t] - x[t].mean(axis=0)) / x[t].std(axis=0)
    solution = root(lambda beta: z.T @ softmax(z @ beta), np.zeros(len(names)), tol=1e-11)
    assert solution.success
    weights = softmax(z @ solution.x)
    assert np.max(np.abs(z.T @ weights)) < 1e-9
    y = df.re78.to_numpy()
    return y[t], weights @ y[~t]


def test_entropy_nsw_float64(fitted_nsw, independent_nsw):
    _, effect = fitted_nsw
    treated, control = independent_nsw
    reference = treated.mean(dtype=np.float64) - control
    print("float64 reference", reference)
    assert effect.absolute.value == pytest.approx(reference, abs=1e-7, rel=0)


def test_entropy_nsw_source_precision(independent_nsw, golden):
    treated, control = independent_nsw
    assert treated.dtype == np.float32
    reference = treated.mean() - control
    print("source reference", reference)
    assert reference == pytest.approx(
        golden("observational.nsw.entropy_balancing_att"), abs=1e-4, rel=0
    )


def test_entropy_nsw_gap_decomposition(fitted_nsw, independent_nsw, golden):
    cs, effect = fitted_nsw
    treated, independent_control = independent_nsw
    accurate = math.fsum(treated) / len(treated)
    assert treated.mean(dtype=np.float64) == pytest.approx(accurate, abs=1e-10, rel=0)
    shift = float(treated.mean()) - accurate
    target = golden("observational.nsw.entropy_balancing_att")
    gap = target - effect.absolute.value
    controls = cs.data.treat == 0
    weights = effect.tables["weights"].weight.to_numpy()[controls]
    control = np.average(cs.data.re78.to_numpy()[controls], weights=weights)
    print("ATT gap, mean shift, residual", gap, shift, gap - shift)
    assert control == pytest.approx(independent_control, abs=1e-7, rel=0)
    assert effect.absolute.value + control == pytest.approx(accurate, abs=1e-10, rel=0)
    assert shift > 1e-4
    assert gap == pytest.approx(shift, abs=1e-4, rel=0)
