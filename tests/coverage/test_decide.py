import os

import numpy as np

import prodlift as lift


def test_net_interval() -> None:
    rng = np.random.default_rng(12)
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    hits = 0
    for value in rng.normal(2, 1, runs):
        e = lift.Effect("did", "y", "ATT", lift.Interval(value, value - 1.96, value + 1.96), se=1)
        m = lift.decide.money(e, lift.Decision(3, 4, 5), draws=100)
        hits += int(m.p10 <= 19 <= m.p90)
    print(runs, hits / runs)
    assert abs(hits / runs - 0.8) < 3 * np.sqrt(0.16 / runs)


def test_boundary_actions() -> None:
    runs = int(os.environ.get("PRODLIFT_RUNS", "300"))
    d = lift.Decision(2, 1, 2)
    actions = []
    for value in np.random.default_rng(42).normal(1, 1, runs):
        e = lift.Effect(
            "did",
            "y",
            "ATT",
            lift.Interval(value, value - 1.96, value + 1.96),
            se=1,
            claim=lift.Claim.CAUSAL,
        )
        actions.append(lift.decide.verdict(e, lift.decide.money(e, d, draws=100), d).code)
    for code in ("ship", "stop"):
        print(code, runs, actions.count(code) / runs)
        assert abs(actions.count(code) / runs - 0.1) < 3 * np.sqrt(0.09 / runs)
