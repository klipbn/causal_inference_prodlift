import numpy as np
import pandas as pd
import pytest

from prodlift import Claim, CrossSection, Effect, iv, rerun
from tests.compare import same


@pytest.mark.parametrize("method", [iv.dml_pliv, iv.dml_iivm])
@pytest.mark.parametrize("controls", [(), ("x",)])
def test_iv_claim(method, controls):
    rng = np.random.default_rng(99)
    z, d = rng.integers(0, 2, (2, 800))
    x, u = rng.normal(size=(2, len(z)))
    df = pd.DataFrame({"x": x, "z": z, "d": z | d, "y": 2 * (z | d) + x + u})
    cs = CrossSection(df, "y", "d", controls, ("z",))
    reason = "Only participants see the offer"
    assert method(cs, exclusion=reason).claim == Claim.ASSOCIATION
    assert method(cs, assume_exclusion=True, exclusion=" ").claim == Claim.ASSOCIATION
    e = method(cs, assume_exclusion=True, exclusion=reason)
    assert e.claim == Claim.CAUSAL_IF
    assert same(rerun(Effect.from_json(e.to_json()), cs), e)
    if not controls:
        means = df.groupby("z").mean().diff().iloc[-1]
        assert e.absolute.value == pytest.approx(means.y / means.d)
        assert same(e.absolute, iv.tsls(cs).absolute)
    weak = CrossSection(df.assign(d=d), "y", "d", controls, ("z",))
    result = method(weak, assume_exclusion=True, exclusion=reason)
    assert result.checks[0].id == "iv.weak"
    assert result.claim == Claim.ASSOCIATION


def test_iivm_overlap_and_direction() -> None:
    rng = np.random.default_rng(41)
    x = rng.normal(size=600)
    z = rng.binomial(1, 0.5, len(x))
    d = z * rng.binomial(1, 0.8, len(x))
    df = pd.DataFrame({"x": x, "z": z, "d": d, "y": d + x})
    for data, clip, key in [
        (df, 0.49, "iv.clipped"),
        (df.assign(z=1 - z), 0.01, "iv.share_invalid"),
    ]:
        cs = CrossSection(data, "y", "d", ("x",), ("z",))
        e = iv.dml_iivm(
            cs, clip=clip, assume_exclusion=True, exclusion="Only participants see the offer"
        )
        assert e.checks[0].id == "iv.strong"
        assert key in {c.id for c in e.checks}
        assert e.claim == Claim.ASSOCIATION
        assert e.summary("ru") != e.summary("en")
