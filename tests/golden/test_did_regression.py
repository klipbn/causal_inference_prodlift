from collections.abc import Callable

import numpy as np
import pytest

import prodlift as lift


@pytest.mark.parametrize("shift", [None, 0, -1])
def test_regression(golden: Callable[[str], object], shift: int | None) -> None:
    if shift is None:
        p = lift.Panel(lift.data.load("mpdta"), "countyreal", "year", "lemp", cohort="first.treat")
        key = "did_mpdta"
    else:
        d = lift.data.load("castle")
        d["y"] = np.log(d.homicide)
        d["g"] = d.sid.map(d[d.post > 0].groupby("sid").year.min()) + shift
        p = lift.Panel(d, "sid", "year", "y", cohort="g")
        key = "did_castle.cohort_" + ("one_year_earlier" if shift else "first_post_year")
    results = {"twfe": lift.did.twfe(p), "sun_abraham": lift.did.interaction_weighted(p)}
    if shift is None:
        results.update(
            etwfe_wooldridge=lift.did.etwfe(p), stacked=lift.did.stacked(p, pre=1, post=1)
        )
        # Same balanced contrast, different parameter counts in the two fits.
        stacked = results["stacked"]
        path = stacked.tables["event"]
        assert stacked.influence is not None
        n = 3 * (500 + 40 + 309)
        assert path.att.mean() == pytest.approx(stacked.absolute.value)
        assert np.linalg.norm(stacked.influence.mean(axis=1)) / 500 == pytest.approx(
            stacked.se * np.sqrt((n - 6) / (n - 8)), rel=1e-10
        )
        assert results["etwfe_wooldridge"].absolute.value == pytest.approx(
            lift.did.imputation(p).absolute.value
        )
    for ref, e in results.items():
        print(ref, e.absolute.value, e.se)
        np.testing.assert_allclose(
            [e.absolute.value, e.se], golden(f"{key}.{ref}"), rtol=1e-6, atol=0, err_msg=ref
        )


def test_event(golden: Callable[[str], object]) -> None:
    raw = lift.data.load("ehec").astype({"year": int, "stfips": str})
    d = raw[(raw.year < 2016) & (raw.yexp2 != 2015)].copy()
    d["g"] = d.yexp2.where(d.yexp2 == 2014)
    e = lift.did.twfe(lift.Panel(d, "stfips", "year", "dins", cohort="g"), event=True)
    print(e.tables["event"][["att", "se"]].to_numpy())
    for col, key in [("att", "betahat"), ("se", "se")]:
        np.testing.assert_allclose(
            e.tables["event"][col], golden("honest." + key), rtol=1e-6, atol=0
        )
    assert e.influence is not None
    np.testing.assert_allclose(
        np.linalg.norm(e.influence, axis=0) / len(e.influence), e.tables["event"].se
    )
