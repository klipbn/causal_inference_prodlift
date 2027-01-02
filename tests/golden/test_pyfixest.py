import numpy as np
import pytest

import prodlift as lift
from tests.compare import same


def test_twfe(golden):
    pytest.importorskip("pyfixest")
    d = lift.data.load("mpdta")
    g = d["first.treat"]
    d["D"] = ((g > 0) & (d.year >= g)).astype(int)
    e = lift.bridge.pyfixest.feols("lemp ~ D | countyreal + year", d, vcov={"CRV1": "countyreal"})
    print(e.absolute.value, e.se)
    np.testing.assert_allclose(
        [e.absolute.value, e.se], golden("did_mpdta.twfe"), rtol=1e-6, atol=0
    )
    assert same(lift.rerun(e, d), e)
