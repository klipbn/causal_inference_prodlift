import pandas as pd
import pytest

import prodlift as lift


def test_hand_contrasts():
    # Cell means 1, 3, 4, 10. ITT=5, exposure difference=1/2.
    df = pd.DataFrame(
        {
            "z": [0] * 4 + [1] * 4,
            "b": [0, 0, 1, 1] * 2,
            "y": [0, 2, 2, 4, 3, 5, 9, 11],
            "d": [0] * 6 + [1] * 2,
            "c": range(8),
        }
    )
    t = lift.Trial(df, "z", 0, (lift.Mean("m", "y"),), exposed="d", cluster="c")
    for fn, kwargs, value in [
        (lift.experiment.cluster, {}, 5),
        (lift.experiment.cace, {}, 10),
        (lift.experiment.interaction, {"other": "b"}, 4),
    ]:
        e = fn(t, metric="m", **kwargs)
        assert e.absolute.value == pytest.approx(value, abs=1e-9)
        assert lift.rerun(e, t).to_json() == e.to_json()
