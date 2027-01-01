import os

import numpy as np
import pandas as pd
import pytest

from prodlift import Claim, CrossSection, iv


@pytest.mark.parametrize("method", [iv.tsls, iv.liml])
@pytest.mark.parametrize("weak", [True, False])
def test_iv(method, weak):
    rng = np.random.default_rng(42)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    ar = wald = warnings = 0
    estimates = []
    errors = []
    for _ in range(runs):
        z, u, v = rng.normal(size=(3, 500))
        d = (0.02 if weak else 1) * z + u
        y = d + u + 0.3 * v
        cs = CrossSection(pd.DataFrame({"y": y, "d": d, "z": z}), "y", "d", instruments=("z",))
        e = method(cs, assume_exclusion=True, exclusion="Only participation changes the outcome")
        ar += 1 in iv.IntervalSet(e.meta["ar"])
        wald += abs(e.absolute.value - 1) <= 1.95996398454 * e.se
        estimates.append(e.absolute.value)
        errors.append((e.absolute.value - 1, e.se, e.absolute.low <= 1 <= e.absolute.high))
        warnings += e.claim == Claim.ASSOCIATION
    print(method.__name__, weak, ar / runs, wald / runs, warnings / runs)
    assert 0.935 <= ar / runs <= 0.965 if runs >= 2000 else 0.91 <= ar / runs <= 0.985
    if weak:
        assert wald / runs < 0.91 and warnings / runs > 0.95
    else:
        bias, se, coverage = np.mean(errors, axis=0)
        print(runs, coverage, 1 - coverage, bias / se)
        assert 0.935 <= coverage <= 0.965 if runs >= 2000 else 0.91 <= coverage <= 0.985
        assert abs(bias / se) <= (0.1 if runs >= 2000 else 0.2)
        assert warnings == 0
        assert abs(np.mean(estimates) - 1) < (0.1 if runs >= 2000 else 0.2) * np.std(estimates)


def test_diagnostics():
    rng = np.random.default_rng(12)
    runs = int(os.getenv("PRODLIFT_RUNS", "300"))
    covered = weak = rejected = 0
    for _ in range(runs):
        z, w, u, v = rng.normal(size=(4, 500))
        d = u + 0.02 * (z + w)
        y = d + v
        cs = CrossSection(
            pd.DataFrame({"z": z, "w": w, "d": d, "y": y}), "y", "d", instruments=("z", "w")
        )
        covered += 1 in iv.anderson_rubin(cs)
        weak += iv.effective_f(cs).status == "fail"
        strong = CrossSection(
            cs.data.assign(d=u + z + w, y=u + z + w + v), "y", "d", instruments=("z", "w")
        )
        rejected += iv.liml(strong).meta["sargan_p"] < 0.05
    print("joint AR, weak flag, Sargan", covered / runs, weak / runs, rejected / runs)
    assert 0.935 <= covered / runs <= 0.965 if runs >= 2000 else 0.91 <= covered / runs <= 0.985
    assert weak / runs > 0.95
    assert rejected / runs <= (0.065 if runs >= 2000 else 0.085)
