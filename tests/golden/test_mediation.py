import numpy as np
import pandas as pd

from prodlift import CrossSection, mediation


def test_four_cells():
    # P(M=1|D) = .25, .75. E[Y(1,M(0))] = 3 + 4*.25.
    d = np.repeat([0, 1], 200)
    m = np.repeat([0, 1, 0, 1], [150, 50, 50, 150])
    y = 1 + 2 * d + m + 3 * m * d
    cs = CrossSection(pd.DataFrame({"y": y, "d": d, "m": m}), "y", "d", mediator="m")
    effects = mediation.natural(cs, folds=1)
    print([e.absolute.value for e in effects], [2.75, 2, 4.75])
    np.testing.assert_allclose(
        [e.absolute.value for e in effects], [2.75, 2, 4.75], atol=1e-9, rtol=0
    )
