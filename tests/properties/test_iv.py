from math import inf

import numpy as np
import pandas as pd

from prodlift import Claim, CrossSection, Effect, decide_claim, iv
from prodlift.iv.anderson_rubin import _quadratic


def test_sets():
    for a, b, c, parts in [
        (1e-200, 0, -1e-200, ((-1, 1),)),
        (-1e200, 0, 1e200, ((-inf, -1), (1, inf))),
        (1, 0, -1, ((-1, 1),)),
        (-1, 0, 1, ((-inf, -1), (1, inf))),
        (0, 2, -4, ((-inf, 2),)),
        (0, -2, 4, ((2, inf),)),
        (1, -38, 361, ((19, 19),)),
        (-1, 38, -361, ((-inf, inf),)),
        (1, 2, 1, ((-1, -1),)),
        (1, 0, 1, ()),
        (0, 0, 0, ((-inf, inf),)),
    ]:
        s = _quadratic(a, b, c)
        assert s.parts == parts
        assert inf not in s and -inf not in s


def test_multi():
    z, w, u, v = np.random.default_rng(19).normal(size=(4, 500))
    d = z + w + u
    y = d + u + v
    cs = CrossSection(
        pd.DataFrame({"z": z, "w": w, "d": d, "y": y}), "y", "d", instruments=("z", "w")
    )
    assert decide_claim("iv.tsls", "random", []) == Claim.ASSOCIATION
    for method in (iv.liml, iv.tsls):
        assert method(cs).claim == Claim.ASSOCIATION
        for reason in (
            "Z affects Y only through Z",
            "Z влияет на Y только через Z",
            "Z affects Y only through W",
            "не знаю",
            "Инструмент напрямую влияет на исход",
            "I don't know",
            "The instrument directly affects outcomes",
            "random assignment",
            "Only participants see the offer but the instrument also affects sales",
        ):
            result = method(cs, exclusion=reason)
            assert Effect.from_json(result.to_json()).claim == Claim.ASSOCIATION
        assert method(cs, exclusion="Предложение видят только участники").claim == Claim.CAUSAL_IF
        e = method(cs, exclusion="Invitation was hidden until participation")
        assert e.claim == Claim.CAUSAL_IF
        assert e.absolute.value in iv.anderson_rubin(cs)
        assert e.meta["sargan_p"] > 0.05
        assert Effect.from_json(e.to_json()).summary("ru") == e.summary("ru")
        assert iv.effective_f(cs).status == "pass"


def test_weak_summary_and_replay():
    from prodlift import rerun

    z, u, v = np.random.default_rng(42).normal(size=(3, 500))
    d = u + 0.02 * z
    cs = CrossSection(pd.DataFrame({"z": z, "d": d, "y": d + u + v}), "y", "d", instruments=("z",))
    e = iv.tsls(cs, exclusion="Only participants see the offer")
    assert e.claim == Claim.ASSOCIATION
    assert any(not np.isfinite(b) for part in e.meta["ar"] for b in part)
    restored = Effect.from_json(e.to_json())
    assert restored.summary("ru").startswith("Слабый инструмент")
    assert restored.summary("en").startswith("Weak instrument")
    assert "∞)" in restored.summary("en")
    assert rerun(restored, cs).meta["ar"] == e.meta["ar"]


def test_joint_wald():
    from scipy.stats import chi2

    z, w, u, v = np.random.default_rng(1).normal(size=(4, 300))
    x = np.column_stack((np.ones(len(z)), z, w))
    mapping = np.linalg.pinv(x)
    for scale in [0.01, 1.0]:
        d = u + scale * (w + z)
        y = d + u + v
        cs = CrossSection(
            pd.DataFrame({"z": z, "w": w, "d": d, "y": y}), "y", "d", instruments=("z", "w")
        )
        ar = iv.anderson_rubin(cs)
        for b in np.linspace(-5, 5, 201):
            coef = mapping @ (y - b * d)
            scores = mapping[1:] * (y - b * d - x @ coef)
            cov = scores @ scores.T * 300 / 297
            stat = coef[1:] @ np.linalg.solve(cov, coef[1:])
            assert (b in ar) == (stat <= chi2.ppf(0.95, 2))


def test_invalid_instrument_blocks_claim():
    z, w, u, v = np.random.default_rng(15).normal(size=(4, 500))
    d = z + w + u
    cs = CrossSection(
        pd.DataFrame({"z": z, "w": w, "d": d, "y": d + z + v}), "y", "d", instruments=("z", "w")
    )
    e = iv.tsls(cs, exclusion="Invitation was hidden until participation")
    assert e.meta["sargan_p"] < 0.05
    assert e.claim == Claim.ASSOCIATION
    assert e.meta["ar"] == ()
    assert Effect.from_json(e.to_json()).meta["ar"] == ()
