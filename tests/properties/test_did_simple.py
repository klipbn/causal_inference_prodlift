import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def panel(d: pd.DataFrame, cov: bool = False) -> lift.Panel:
    return lift.Panel(d, "i", "t", "y", cohort="g", covariates=("x",) if cov else ())


def test_triple_target() -> None:
    # The group trend gap depends on X and eligibility changes its distribution.
    i = np.arange(40)
    g = i % 2
    a = (i // 2) % 2
    x = (i // 4 < 2 + 6 * a).astype(float)
    change = g * x + 3 * a + 2 * g * a
    d = pd.DataFrame({"i": i, "t": 1, "g": g * 2, "a": a, "x": x, "y": 0.0})
    d = pd.concat([d, d.assign(t=2, y=change)], ignore_index=True)
    for cov in (False, True):
        e = lift.did.triple(panel(d, cov), eligible="a")
        first, second = [
            lift.did.two_by_two(panel(d[d.a == k], cov)).absolute.value for k in (1, 0)
        ]
        assert first - second == pytest.approx(2.6)
        assert e.absolute.value == pytest.approx(2 if cov else first - second)
        assert e.influence is not None
        assert e.se == pytest.approx(np.linalg.norm(e.influence) / len(i))
    with pytest.raises(lift.DataProblem):
        lift.did.triple(panel(d.assign(a=d.t - 1)), eligible="a")
    with pytest.raises(lift.NotIdentified):
        lift.did.triple(panel(d[d.a == 1]), eligible="a")


def test_triple_independent_cell_variances() -> None:
    cells = np.repeat(np.arange(4), [3, 4, 5, 6])
    change = np.arange(len(cells), dtype=float)
    d = pd.DataFrame({"i": change, "t": 1, "g": (cells // 2) * 2, "a": cells % 2, "y": 0.0})
    e = lift.did.triple(
        panel(pd.concat([d, d.assign(t=2, y=change)], ignore_index=True)), eligible="a"
    )
    variance = sum(x.var(ddof=1) / len(x) for x in (change[cells == j] for j in range(4)))
    assert e.se is not None and e.se**2 == pytest.approx(variance)


@pytest.mark.parametrize("role", ["weight", "denominator"])
@pytest.mark.parametrize("varying", [False, True])
def test_triple_corrects_weighted_cells(role: str, varying: bool) -> None:
    rng = np.random.default_rng(5)
    cells = np.repeat(np.arange(4), [3, 4, 5, 6])
    n = len(cells)
    w = np.exp(rng.normal(size=n)) if varying else np.full(n, 0.3)
    change = rng.normal(size=n)
    d = pd.DataFrame({"i": range(n), "t": 1, "g": (cells // 2) * 2, "a": cells % 2, "w": w})
    d = pd.concat([d.assign(y=0.0), d.assign(t=2, y=change)], ignore_index=True)
    plain = lift.did.triple(panel(d), eligible="a")
    if role == "denominator":
        d["y"] *= d.w
    weighted = lift.Panel(d, "i", "t", "y", cohort="g", **{role: "w"})
    e = lift.did.triple(weighted, eligible="a")
    variance = 0.0
    for j in range(4):
        share = w[cells == j] / w[cells == j].sum()
        residual = change[cells == j] - share @ change[cells == j]
        variance += np.sum((share * residual) ** 2 / (1 - share))
    assert e.se == pytest.approx(np.sqrt(variance))
    if not varying:
        assert e.se == pytest.approx(plain.se) and e.absolute.value == pytest.approx(
            plain.absolute.value
        )


def test_triple_keeps_single_unit_cells() -> None:
    cells = np.repeat(np.arange(4), [1, 4, 5, 6])
    change = np.arange(len(cells), dtype=float)
    d = pd.DataFrame({"i": change, "t": 1, "g": (cells // 2) * 2, "a": cells % 2, "y": 0.0})
    d = pd.concat([d, d.assign(t=2, y=change)], ignore_index=True)
    e = lift.did.triple(panel(d), eligible="a")
    assert e.se is not None and np.isfinite(e.se) and e.se > 0
