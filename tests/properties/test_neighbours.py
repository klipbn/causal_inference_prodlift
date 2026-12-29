import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_joint_clusters() -> None:
    i = np.arange(80)
    d = pd.DataFrame(
        {"i": i, "t": 1, "g": 2 * (i < 40), "c": (i // 2) * 17, "y": 20, "b": 10, "z": 30}
    )
    x = np.random.default_rng(1).normal(size=len(i))
    post = d.assign(t=2, y=20 + x, b=10 - x * 0.8, z=30 + x * 0.1)
    df = pd.concat([d, post], ignore_index=True).sample(frac=1, random_state=2)
    p = lift.Panel(df, "i", "t", "y", cohort="g", cluster="c", related=("b", "z"))
    s = lift.Study(p, question="Net?", assignment="staged", primary="did.two_by_two")
    *parts, net = s.run().neighbours
    assert net.absolute.value == pytest.approx(sum(e.absolute.value for e in parts))
    scores = sum(e.influence[:, 0] for e in parts) / len(i)
    assert net.se == pytest.approx(
        np.linalg.norm(pd.Series(scores).groupby(p.arrays().clusters).sum())
    )
