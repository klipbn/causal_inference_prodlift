import numpy as np
import pandas as pd
import pytest

import prodlift as lift
from prodlift import obs, uplift


@pytest.mark.parametrize("options", [{}, {"repeats": 2}, {"repeats": 4}])
def test_random_assignment(options):
    rng = np.random.default_rng(37)
    x = rng.normal(size=1200)
    d = rng.integers(2, size=len(x))
    cs = lift.CrossSection(
        pd.DataFrame({"x": x, "d": d, "y": x + d + rng.normal(size=len(x))}), "y", "d", ("x",)
    )
    model = uplift.learner(cs, **options)
    ref = obs.aipw(cs, **options).absolute.value
    print("AIPW", ref, "score mean", model.scores.mean())
    assert abs(model.scores.mean() - ref) < 1e-9
    assert lift.rerun(model.effect, cs).absolute == model.effect.absolute
