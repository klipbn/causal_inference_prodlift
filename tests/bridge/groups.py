"""Explicit smoke tests for extras without dedicated model adapters."""

import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift

group = os.environ["GROUP"]


@pytest.mark.parametrize("extra", ["ml", "plot", "mcp"] if group == "all" else [group])
def test_group(extra):
    if extra == "ml":
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(21)
        x = rng.normal(size=400)
        d = rng.integers(2, size=len(x))
        df = pd.DataFrame({"x": x, "d": d, "y": x + d})
        cs = lift.CrossSection(df, "y", "d", ("x",))
        e = lift.obs.aipw(cs, outcome_model=LinearRegression())
        assert e.absolute.value == pytest.approx(1)
    elif extra == "plot":
        c = lift.Contributions(pd.DataFrame({"contribution": [2.0]}), 2.0)
        assert c.plot().patches[0].get_width() == 2
    else:
        from mcp.server import MCPServer

        assert extra == "mcp"
        server = MCPServer("prodlift")
        assert server.name == "prodlift"
