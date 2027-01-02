import numpy as np
import pandas as pd
import pytest

from prodlift import CrossSection
from prodlift.rdd import density, placebo_cutoffs


def test_reflection() -> None:
    x = np.random.default_rng(3).normal(size=2000)

    def check(z: np.ndarray) -> float:
        result = density(CrossSection(pd.DataFrame({"x": z, "y": 0.0}), "y", running="x"))
        assert result.text("ru") != result.text("en")
        assert result.statistic is not None
        return result.statistic

    assert check(x) == pytest.approx(-check(-3 * x[::-1]))


def test_placebos() -> None:
    x = np.linspace(-2, 2, 4001)
    rng = np.random.default_rng(2)
    data = pd.DataFrame(
        {
            "x": x,
            "y": rng.normal(size=len(x)) + 5 * (x >= -1) + 3 * (abs(x) < 0.05) * (x >= 0),
            "z": rng.normal(size=len(x)) + 4 * (x >= 0),
        }
    )
    cs = CrossSection(data, "y", running="x", covariates=("z",))
    result = placebo_cutoffs(cs, donut=0.05)
    assert result.status == "fail"
    assert result.params["placebos"][0]["estimate"] == pytest.approx(5, abs=1)
    assert result.params["covariates"]["z"]["estimate"] == pytest.approx(4, abs=1)
    assert abs(result.params["donut"]["estimate"]) < 1
    assert result.text("ru") != result.text("en")
    data.loc[0, "x"] = data.loc[1, "x"]
    assert density(CrossSection(data, "y", running="x")).params["repeat_share"] == pytest.approx(
        1 / len(x)
    )


@pytest.mark.parametrize(("rows", "status"), [(5000, "pass"), (100, "warn")])
def test_density_passes_only_with_enough_rows(rows: int, status: str) -> None:
    x = np.random.default_rng(1).uniform(20, 80, rows)
    result = density(CrossSection(pd.DataFrame({"x": x, "y": 0.0}), "y", running="x", cutoff=50))
    assert result.status == status
    assert result.params["density"] == pytest.approx(1 / 60, rel=0.3)
