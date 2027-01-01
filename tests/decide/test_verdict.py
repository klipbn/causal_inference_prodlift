from dataclasses import replace

import pytest

import prodlift as lift


@pytest.mark.parametrize("claim", list(lift.Claim))
def test_claim(claim: lift.Claim) -> None:
    e = lift.Effect("did", "y", "ATT", lift.Interval(2, 0, 4), se=1, claim=claim)
    d = lift.Decision(1, 1)
    m = lift.decide.money(e, d)
    assert lift.decide.verdict(e, m, d).code == (
        "ship" if claim.value.startswith("causal") else "no_claim"
    )


def test_rules() -> None:
    e = lift.Effect(
        "did",
        "y",
        "ATT",
        lift.Interval(1, -1, 3),
        se=1,
        claim=lift.Claim.CAUSAL_IF,
        n={"units": 100},
    )
    d = lift.Decision(1, 1, max_loss=1)
    m = lift.decide.money(e, d)
    v = lift.decide.verdict(e, m, d)
    assert v.code == "more_data" and v.required_n == 165 and "165" in v.summary("ru")
    for p, w, l, code in [
        (0.9, 0.5, -1, "ship"),
        (0.9, 0.49, 0, "more_data"),
        (0.95, 1, -2, "more_data"),
        (0.1, 1, 0, "stop"),
    ]:
        assert (
            lift.decide.verdict(e, replace(m, prob_positive=p, prob_worth=w, p10=l), d).code == code
        )


def test_post_periods() -> None:
    e = lift.Effect("series.its", "y", "ATT", lift.Interval(1, -1, 3), se=1, n={"post": 10})
    e = replace(e, method="synth.sc", claim=lift.Claim.CAUSAL_IF)
    d = lift.Decision(1, 1)
    v = lift.decide.verdict(e, lift.decide.money(e, d), d)
    assert v.required_n == 17 and "17 post-treatment periods" in v.summary("en")
