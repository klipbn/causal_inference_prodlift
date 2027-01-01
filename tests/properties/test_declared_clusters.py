"""A declared cluster changes the interval, or the result says that it was not used."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.stats import t as student

import prodlift as lift
from prodlift.core.registry import _unused_cluster

ESTIMATORS = ("ipw", "regression", "cbps", "entropy_balance", "aipw")


def section(treated: int, clusters: int, *, split: bool = False, declared: bool = True):
    """Assign whole clusters or, with split, half of the rows in every cluster."""
    rng = np.random.default_rng(4)
    c = np.repeat(np.arange(clusters), 20)
    x = rng.normal(size=clusters)[c] + rng.normal(size=len(c))
    z = np.arange(len(c)) % 2 if split else (c < treated).astype(int)
    y = x + rng.normal(size=clusters)[c] + rng.normal(size=len(c))
    frame = pd.DataFrame({"c": c, "x": x, "z": z, "y": y, "m": z + rng.normal(size=len(c))})
    roles = {"cluster": "c"} if declared else {}
    return lift.CrossSection(frame, "y", "z", ("x",), mediator="m", **roles)


@pytest.mark.parametrize("name", ESTIMATORS)
@pytest.mark.parametrize(("treated", "split", "df"), [(4, False, 3), (9, False, 2), (0, True, 11)])
def test_smaller_arm_sets_the_degrees_of_freedom(name, treated, split, df) -> None:
    cs = section(treated, 12, split=split)
    e = getattr(lift.obs, name)(cs)
    sums = pd.Series(e.influence.ravel()).groupby(cs.data.c).sum()
    if name != "aipw":  # The median of several splits adds their spread.
        assert e.se == pytest.approx(np.sqrt(12 / 11 * np.sum(sums**2)), rel=1e-9)
    half = student.ppf(0.975, df) * e.se
    assert e.absolute.high - e.absolute.value == pytest.approx(half, rel=1e-9)
    assert e.p_value == pytest.approx(2 * student.sf(abs(e.absolute.value) / e.se, df), rel=1e-9)
    assert e.n["clusters"] == 12
    # Matrix products on Intel Macs can change the last digit between calls.
    again = lift.rerun(e, cs)
    same = pytest.approx([e.absolute.low, e.absolute.high, e.se], rel=1e-12)
    assert [again.absolute.low, again.absolute.high, again.se] == same
    assert again.meta["df"] == df and again.n == e.n
    assert [(c.id, c.status) for c in again.checks] == [(c.id, c.status) for c in e.checks]


@pytest.mark.parametrize("name", ESTIMATORS)
def test_independent_rows_keep_the_normal_interval(name) -> None:
    e = getattr(lift.obs, name)(section(4, 12, declared=False))
    half = e.absolute.high - e.absolute.value
    assert half == pytest.approx(norm.ppf(0.975) * e.se, rel=1e-9) and "clusters" not in e.n


@pytest.mark.parametrize("name", ESTIMATORS[:-1])
def test_one_treated_cluster_has_no_interval(name) -> None:
    """Its residuals sum to zero, so the data hold no measure of its noise."""
    e = getattr(lift.obs, name)(section(1, 12))
    assert (e.absolute.low, e.absolute.high) == (-np.inf, np.inf)
    assert np.isfinite(e.absolute.value) and e.se is None and e.p_value is None
    check = next(c for c in e.checks if c.id == "study.cluster_replication")
    assert check.status == "fail" and check.critical
    for lang in ("en", "ru"):
        assert check.text(lang) in e.summary(lang)
    assert lift.Effect.from_json(e.to_json()).absolute == e.absolute


def test_mediation_follows_the_same_rule() -> None:
    for e in lift.mediation.natural(section(4, 12), draws=99):
        assert e.absolute.high - e.absolute.value == pytest.approx(
            student.ppf(0.975, 3) * e.se, rel=1e-9
        )


def test_cross_fitting_needs_two_treated_clusters() -> None:
    for fit in (lift.obs.aipw, lift.mediation.natural):
        with pytest.raises(lift.NotIdentified):
            fit(section(1, 12))
    for e in lift.mediation.natural(section(1, 12), folds=1, draws=99):
        assert e.absolute.high == np.inf and e.se is None and e.claim == "association"


def panel(per_cluster: int, **roles) -> lift.Panel:
    rng = np.random.default_rng(5)
    i, t = np.indices((24, 12)).reshape(2, -1)
    frame = pd.DataFrame({"i": i, "t": t, "g": np.where(i < 3, 8, 0), "c": i // per_cluster})
    frame["y"] = 10 + rng.normal(size=24)[i] + rng.normal(size=len(i))
    return lift.Panel(frame, "i", "t", "y", cohort="g", **roles)


@pytest.mark.parametrize(
    "fit",
    [lift.synth.sdid, lift.synth.factor, lift.synth.staggered, lift.geo.lift, lift.geo.tbr],
    ids=lambda f: f.__name__,
)
def test_synthetic_controls_report_an_unused_cluster(fit) -> None:
    def note(e):
        found = [c for c in e.checks if c.id == "data.unused_cluster"]
        assert len(found) <= 1
        return found[0] if found else None

    check = note(fit(panel(3, cluster="c")))
    assert check.status == "warn" and check.params["column"] == "c"
    assert check.text("en") != check.text("ru") and "c" in check.text("en")
    assert note(fit(panel(3))) is None
    assert note(fit(panel(1, cluster="c"))) is None


def test_optional_synthetic_control_follows_the_same_rule() -> None:
    notes = _unused_cluster("bridge.causalpy.synthetic_control", panel(3, cluster="c"))
    assert [c.id for c in notes] == ["data.unused_cluster"]
    assert not _unused_cluster("did.att_gt", panel(3, cluster="c"))


def test_exposure_reports_an_unused_cluster() -> None:
    cs = section(4, 12)
    e = lift.interference.exposure(cs, [[]] * len(cs.data), {(0,): 0, (1,): 1}, 0.5)
    assert any(c.id == "data.unused_cluster" for c in e.checks)
    assert "unused_cluster" not in lift.obs.ipw(cs).to_json()


def test_density_counts_a_cluster_once() -> None:
    """Ten visits of one user with one score are not ten draws from the density."""
    rng = np.random.default_rng(6)
    once = pd.DataFrame({"s": rng.uniform(-1, 1, 400), "y": 0.0, "c": np.arange(400)})
    many = once.loc[once.index.repeat(10)]
    a, b = (
        lift.rdd.density(lift.CrossSection(d, "y", running="s", cluster="c")) for d in (once, many)
    )
    assert a == b
    rows = lift.rdd.density(lift.CrossSection(many, "y", running="s"))
    assert abs(rows.statistic) > 2 * abs(a.statistic)
