from math import inf

import numpy as np
import pandas as pd

from prodlift import Claim, CrossSection, Effect, decide_claim, iv
from prodlift.iv.anderson_rubin import _quadratic
from tests.compare import same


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


def test_near_double_roots() -> None:
    h = 2.0**-27
    c = 1 + h
    assert _quadratic(1, -(1 + c), c).parts == ((1, c),)
    assert _quadratic(-1, 1 + c, -c).parts == ((-inf, 1), (c, inf))
    # The exact product exceeds one but rounds to one in binary64.
    d = 1 - h + 2.0**-53
    assert _quadratic(c, -2, d).parts == ()
    assert _quadratic(-c, 2, -d).parts == ((-inf, inf),)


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
        assert (
            method(cs, assume_exclusion=True, exclusion="Предложение видят только участники").claim
            == Claim.CAUSAL_IF
        )
        e = method(cs, assume_exclusion=True, exclusion="Invitation was hidden until participation")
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
    e = iv.tsls(cs, assume_exclusion=True, exclusion="Only participants see the offer")
    assert e.claim == Claim.ASSOCIATION
    assert any(not np.isfinite(b) for part in e.meta["ar"] for b in part)
    restored = Effect.from_json(e.to_json())
    assert restored.summary("ru").startswith("Слабый инструмент")
    assert restored.summary("en").startswith("Weak instrument")
    assert "∞)" in restored.summary("en")
    assert same(rerun(restored, cs).meta["ar"], e.meta["ar"])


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
    e = iv.tsls(cs, assume_exclusion=True, exclusion="Invitation was hidden until participation")
    assert e.meta["sargan_p"] < 0.05
    assert e.claim == Claim.ASSOCIATION
    assert e.meta["ar"] == ()
    assert Effect.from_json(e.to_json()).meta["ar"] == ()


def test_direct_channel_without_confirmation():
    z, u, v = np.random.default_rng(42).normal(size=(3, 500))
    cs = CrossSection(pd.DataFrame({"z": z, "d": z + u, "y": z + v}), "y", "d", instruments=("z",))
    for method in (iv.tsls, iv.liml):
        e = method(cs, exclusion="Только участники видят погоду")
        assert e.absolute.low > 0 and e.checks[0].status == "pass"
        assert e.claim == Claim.ASSOCIATION
        for reason in (None, " ", "...", "123", "ok"):
            assert method(cs, assume_exclusion=True, exclusion=reason).claim == Claim.ASSOCIATION


def test_declared_exclusion_replay():
    from prodlift import rerun

    z, u, v = np.random.default_rng(42).normal(size=(3, 500))
    cs = CrossSection(
        pd.DataFrame({"z": z, "d": z + u, "y": z + u + v}), "y", "d", instruments=("z",)
    )
    reason = "The lottery only unlocks access and its result remains private."
    for method in (iv.tsls, iv.liml):
        assert method(cs, exclusion=reason).claim == Claim.ASSOCIATION
        for robust in (True, False):
            e = method(
                cs, robust=robust, assume_exclusion=True, exclusion=reason, level=0.9, seed=17
            )
            restored = Effect.from_json(e.to_json())
            assert restored.claim == rerun(restored, cs).claim == Claim.CAUSAL_IF
            assert restored.level == 0.9 and restored.meta["seed"] == 17
            assert "90%" in restored.summary("en")
            assert "user" in restored.summary("en") and "пользовател" in restored.summary("ru")
            assert rerun(restored, cs, assume_exclusion=False).claim == Claim.ASSOCIATION
            assert rerun(restored, cs, exclusion=None).claim == Claim.ASSOCIATION
            parts = iv.anderson_rubin(cs, robust=robust, level=0.9, seed=17).parts
            assert same(e.meta["ar"], parts)
            assert rerun(restored, cs, level=0.95).absolute.low < e.absolute.low
            assert iv.effective_f(cs, level=0.9, seed=17).status == "pass"


def test_degenerate_first_stage():
    import pytest

    from prodlift import NotIdentified

    y = np.arange(100)
    z = y % 2
    x = y // 2
    for d in (0, 1, 3 + 2 * x):
        frame = pd.DataFrame({"y": y, "z": z, "x": x, "d": d})
        cs = CrossSection(frame, "y", "d", ("x",) if np.ndim(d) else (), ("z",))
        for method in (iv.effective_f, iv.tsls, iv.liml):
            with pytest.raises(NotIdentified):
                method(cs)
    cs = CrossSection(frame.assign(d=z), "y", "d", ("x",), ("z",))
    assert iv.effective_f(cs).status == "pass"
    assert iv.effective_f(CrossSection(frame.assign(d=x), "y", "d", (), ("z",))).status == "fail"


def test_adjusted_compliers():
    import pytest

    from prodlift import Study

    # Within each stratum the increase is 1/2, pooled it is 3/4.
    x = np.repeat([0, 1], 8)
    z = np.repeat([0, 1, 0, 1], [6, 2, 2, 6])
    d = np.repeat([0, 1, 0, 1], [7, 1, 1, 7])
    df = pd.DataFrame(
        {"x": np.tile(x, 50), "z": np.tile(z, 50), "d": np.tile(d, 50), "y": np.arange(800)}
    )
    for name in ("iv.tsls", "iv.liml"):
        cs = CrossSection(df, "y", "d", ("x",), ("z",))
        study = Study(cs, question="Outcome?", assignment="instrument")
        study.declare(name, assume_exclusion=True, exclusion="Only enrollment unlocks access")
        effect = study.run().effect
        assert Effect.from_json(effect.to_json()).meta["complier_share"] == pytest.approx(0.5)
        for lang, words in (
            ("en", ("compliers", "monotonicity", "covariates", "50.0%")),
            ("ru", ("откликнувшихся", "монотонност", "ковариат", "50,0%")),
        ):
            for fmt in ("json", "html", "md"):
                report = study.report(lang=lang, format=fmt)
                assert all(w in report for w in words)
        reverse = CrossSection(df.assign(d=1 - df.d), "y", "d", ("x",), ("z",))
        result = getattr(iv, name.split(".")[1])(reverse)
        assert "complier_share" not in result.meta
        assert any(c.id == "iv.share_invalid" and c.critical for c in result.checks)


def test_share_above_one_and_strength_boundary():
    from prodlift.iv.diagnostics import strength_check

    assert strength_check(np.nextafter(23.109, 0)).status == "fail"
    assert strength_check(23.109).status == "pass"
    z = np.tile([0, 0, 1, 1], 100)
    d = np.tile([0, 1, 0, 1], 100)
    # D = 4 Z - 4 X gives a coefficient of four despite binary uptake.
    df = pd.DataFrame({"x": z - d / 4, "z": z, "d": d, "y": np.arange(len(z))})
    cs = CrossSection(df, "y", "d", ("x",), ("z",))
    effect = iv.tsls(cs, assume_exclusion=True, exclusion="Only enrollment unlocks access")
    assert "complier_share" not in effect.meta
    assert effect.claim == Claim.ASSOCIATION


def test_shifted_collinear_participation() -> None:
    import pytest

    from prodlift import NotIdentified

    i = np.arange(100)
    for offset in (100000, 0):
        frame = pd.DataFrame({"y": i**2, "d": i, "z": (i == 0) * 1, "x": i + offset})
        for data in (frame, frame.astype("float32"), frame.astype("float64")):
            for sample in (data, data.rename(index=str)):
                cs = CrossSection(sample, "y", "d", ("x",), ("z",))
                for method in (iv.effective_f, iv.tsls, iv.liml):
                    with pytest.raises(NotIdentified):
                        method(cs)


def test_first_stage_affine_invariance() -> None:
    import pytest

    i = np.arange(100)
    frame = pd.DataFrame({"y": i**2, "d": i % 7 + i % 2, "z": i % 2, "x": i})
    transformed = frame.assign(x=2**40 - 4 * i, z=2**36 + 2 * frame.z, d=2**42 - 8 * frame.d)
    base, shifted = [
        iv.effective_f(CrossSection(data, "y", "d", ("x",), ("z",)))
        for data in (frame, transformed)
    ]
    assert shifted.statistic == pytest.approx(base.statistic, rel=1e-12)
    assert shifted.status == base.status
    for scale in (1e-180, -1e180):
        sample = frame.assign(d=scale * frame.d)
        check = iv.effective_f(CrossSection(sample, "y", "d", ("x",), ("z",)))
        assert check.statistic == pytest.approx(base.statistic, rel=1e-12)


def test_zero_first_stage_report():
    import json
    import re

    from prodlift import Decision, Study

    z, d = np.tile([[0, 0, 1, 1], [0, 1, 0, 1]], 100)
    y = d + np.random.default_rng(0).normal(size=400)
    for shift in (0, 2):
        cs = CrossSection(
            pd.DataFrame({"z": z, "d": d, "y": y + shift * z}), "y", "d", instruments=("z",)
        )
        ar = iv.anderson_rubin(cs).parts
        assert len(ar) == (2 if shift else 1)
        for method in ("iv.tsls", "iv.liml"):
            study = Study(cs, question="Outcome?", assignment="instrument", decision=Decision(1, 1))
            study.declare(method, assume_exclusion=True, exclusion="Only enrollment unlocks access")
            result = study.run()
            assert result.effect is result.money is None
            assert result.verdict.code == "no_claim"
            assert any(c.critical and same(c.params.get("ar"), ar) for c in result.plan.checks)
            for lang, warning in (("en", "point estimate"), ("ru", "точечн")):
                report = study.report(lang=lang, format="json")
                first = json.loads(report)["summary"]
                assert warning in first.lower()
                assert ("Rubin" if lang == "en" else "Рубина") in first
                assert first in study.report(lang=lang).splitlines()[0]
                assert first in study.report(lang=lang, format="html").split("</h1>")[0]
                assert "-∞" in first and "∞)" in first and ("∪" in first) == bool(shift)
                assert not re.search(r"\bnan\b", report, re.IGNORECASE)


def test_invalid_stage_still_raises_in_manual_run():
    import pytest

    from prodlift import NotIdentified, Study

    z, d = np.tile([[0, 0, 1, 1], [0, 1, 0, 1]], 100)
    for instrument, uptake in ((z, d * 0), (z * 0, d)):
        cs = CrossSection(
            pd.DataFrame({"z": instrument, "d": uptake, "y": np.arange(400)}),
            "y",
            "d",
            instruments=("z",),
        )
        study = Study(cs, question="Outcome?", assignment="instrument")
        study.declare("iv.tsls")
        with pytest.raises(NotIdentified):
            study.run()
