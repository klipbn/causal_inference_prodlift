import numpy as np
import statsmodels.formula.api as smf

from prodlift.stats.logit import Logit, fit


def test_nhefs(dataset, golden):
    data = dataset("nhefs_complete")
    data["_a"] = data.qsmk.astype(int)
    ref = smf.logit("_a ~ " + golden("observational.nhefs.formula"), data).fit(disp=False)
    x = ref.model.exog
    model = fit(data._a, x)
    p = model.predict(x)
    error = np.max(abs(model.coef - ref.params.to_numpy()))
    print("NHEFS max coefficient error", error)
    assert error < 1e-6
    np.testing.assert_allclose(
        [p.min(), p.max()], golden("observational.nhefs.propensity_range"), atol=1e-6, rtol=0
    )


def test_sipp(dataset):
    data = dataset("sipp1991")
    x = data[["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]].to_numpy()
    assert x.dtype == np.float32

    def probabilities(a):
        z = np.column_stack((np.ones(len(a), dtype=a.dtype), a))
        return np.stack(
            [fit(data.e401, z).predict(z), Logit().fit(a, data.e401).predict_proba(a)[:, 1]]
        )

    p = probabilities(x)
    assert np.all(p.std(axis=1) > 0.05)
    error = np.max(abs(p - probabilities(x.astype(float))))
    print("SIPP max probability error", error)
    assert error < 1e-6
