"""Check each reassignment against exhaustive candidate regressions."""

import numpy as np
import pandas as pd

import prodlift as lift


def test_forward_refits() -> None:
    y = np.random.default_rng(17).normal(size=(8, 15))
    i, t = np.indices(y.shape)
    df = pd.DataFrame(
        {"i": i.ravel(), "t": t.ravel(), "y": y.ravel(), "g": np.where(i.ravel() == 3, 5, 0)}
    )
    result = lift.synth.forward(lift.Panel(df, "i", "t", "y", cohort="g"))
    scores = []
    for k, target in enumerate(y):
        x = np.ones((15, 1))
        remaining = set(range(len(y))) - {k}
        for _ in range(4):
            candidates = {}
            for j in remaining:
                design = np.column_stack((x, y[j]))
                beta = np.linalg.lstsq(design[:5], target[:5], rcond=None)[0]
                gap = target - design @ beta
                candidates[j] = (np.linalg.norm(gap[:5]), design, gap)
            best = (
                min(j for j in remaining if candidates[j][0] < 1e-12)
                if len(remaining) == 4
                else min(remaining, key=lambda j: candidates[j][0])
            )
            remaining.remove(best)
            _, x, gap = candidates[best]
        scores.append(gap[5:].mean())
    np.testing.assert_allclose(result.tables["placebos"].att, scores, atol=1e-10, rtol=0)
    assert result.p_value == np.mean(np.abs(scores) >= abs(scores[3]))
