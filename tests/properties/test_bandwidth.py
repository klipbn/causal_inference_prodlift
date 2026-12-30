import pytest

import prodlift as pl
from prodlift import rdd


@pytest.mark.parametrize("p,kernel", [(0, "uniform"), (1, "triangular"), (2, "epanechnikov")])
def test_bandwidth(p: int, kernel: str) -> None:
    cs = pl.sim.threshold(seed=3).data
    result = rdd.sharp(cs, p=p, kernel=kernel)
    table = result.tables["bandwidth"]
    assert table.index.tolist() == [0.5, 1, 2]
    rho = {"uniform": 1, "triangular": 0.850, "epanechnikov": 0.924}[kernel]
    assert table.loc[1, "b"] == pytest.approx(table.loc[1, "h"] / rho)
    for scale, row in table.iterrows():
        assert row.h == scale * table.loc[1, "h"]
        assert row.coef == pytest.approx(
            rdd.sharp(cs, h=row.h, b=row.b, p=p, kernel=kernel).absolute.value
        )
    cer = rdd.sharp(cs, p=p, kernel=kernel, h="cer").tables["bandwidth"]
    assert cer.loc[1, "h"] == pytest.approx(
        table.loc[1, "h"] * len(cs.data) ** (-p / ((2 * p + 3) * (p + 3)))
    )
    frame = cs.data.assign(x=cs.data.x * 4, y=-cs.data.y * 2)
    scaled = rdd.sharp(pl.CrossSection(frame, "y", running="x"), p=p, kernel=kernel)
    assert scaled.absolute.value == pytest.approx(-2 * result.absolute.value)
    assert scaled.tables["bandwidth"].loc[1, "h"] == pytest.approx(4 * table.loc[1, "h"])
