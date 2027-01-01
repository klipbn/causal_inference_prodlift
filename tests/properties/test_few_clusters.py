"""Cluster-robust intervals need replication among treated and control clusters."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student

import prodlift as lift
from prodlift.did._few import expected_coverage

POOLED = ("att_gt", "twfe", "lp", "switchers")
BY_COHORT = ("etwfe", "imputation", "interaction_weighted", "stacked")


def panel(cohorts: dict[int, int], control: int, per_cluster: int = 1, **roles) -> lift.Panel:
    """Put the given number of clusters into each launch date."""
    start = np.repeat([*np.repeat(list(cohorts), list(cohorts.values())), *[0] * control], 1)
    start = np.repeat(start, per_cluster)
    rng = np.random.default_rng(len(start))
    i, t = np.indices((len(start), 8)).reshape(2, -1)
    frame = pd.DataFrame({"i": i, "t": t, "g": start[i], "c": i // per_cluster})
    frame["y"] = rng.normal(size=len(start))[i] + t + rng.normal(size=len(i))
    return lift.Panel(frame, "i", "t", "y", cohort="g", **roles)


def few(e: lift.Effect) -> lift.core.checks.Check | None:
    return next((c for c in e.checks if c.id == "did.few_clusters"), None)


@pytest.mark.parametrize(
    ("sizes", "shares"),
    [
        ([1, 30], [1, 1]),
        ([2, 30], [1, 1]),
        ([5, 30], [1, 1]),
        ([20, 2], [1, 1]),
        ([20, 30], [1, 1]),
        ([2, 2, 2, 2, 2, 30], [0.2, 0.2, 0.2, 0.2, 0.2, 1]),
        ([1, 10, 30], [1 / 11, 10 / 11, 1]),
    ],
)
@pytest.mark.parametrize("corrected", [False, True])
def test_prediction_matches_group_means(sizes, shares, corrected) -> None:
    # Draw group means and sums of squares directly, without any estimator.
    if corrected and min(sizes) == 1:
        pytest.skip("No correction without replication")
    rng = np.random.default_rng(1)
    k, w = np.array(sizes, dtype=float), np.array(shares)
    full = (w / k) ** 2
    error = (w * rng.normal(size=(200_000, len(k))) / np.sqrt(k)).sum(1)
    square = np.stack([rng.chisquare(j - 1, 200_000) if j > 1 else np.zeros(200_000) for j in k], 1)
    variance = (full * square * (k / np.maximum(k - 1, 1) if corrected else 1)).sum(1)
    q = student.ppf(0.975, k.sum() - 1 if k.sum() < 30 else np.inf)
    observed = np.mean(abs(error) <= q * np.sqrt(variance))
    predicted = expected_coverage(k, full, full * (1 if corrected else 1 - 1 / k))
    assert predicted == pytest.approx(observed, abs=0.03)


@pytest.mark.parametrize("name", POOLED + BY_COHORT)
def test_one_treated_cluster_is_not_causal(name: str) -> None:
    e = getattr(lift.did, name)(panel({4: 1}, 30))
    check = few(e)
    assert e.claim == "association" and check.status == "fail" and check.critical
    assert check.statistic < 0.35 and check.params["treated"] == 1
    for lang in ("en", "ru"):
        assert "synth.sdid" in check.text(lang) and check.text(lang) in e.summary(lang)
    assert check.text("en") != check.text("ru")
    assert lift.Effect.from_json(e.to_json()).checks == e.checks


@pytest.mark.parametrize("name", POOLED + BY_COHORT)
def test_replication_decides(name: str) -> None:
    fit = getattr(lift.did, name)
    assert few(fit(panel({4: 20}, 30))) is None
    warned = fit(panel({4: 5}, 30))
    assert few(warned).status == "warn" and warned.claim == "causal_if"
    assert 0.8 < few(warned).statistic < 0.9
    # The same rule protects the comparison group.
    assert few(fit(panel({4: 20}, 1))).status == "fail"


@pytest.mark.parametrize("name", POOLED + BY_COHORT)
def test_single_unit_cohorts(name: str) -> None:
    e = getattr(lift.did, name)(panel({3: 1, 4: 1, 5: 1, 6: 1, 7: 1}, 30))
    assert few(e).params["dates"] == 5
    # Estimators with one coefficient per cohort fit such a unit exactly.
    assert few(e).status == ("fail" if name in BY_COHORT else "warn")


def test_clusters_count_rather_than_units() -> None:
    p = panel({4: 2}, 20, per_cluster=10, cluster="c")
    check = few(lift.did.att_gt(p))
    assert check.statistic == few(lift.did.att_gt(panel({4: 2}, 20))).statistic < 0.8
    assert (check.params["treated"], check.params["control"]) == (2, 20)


def test_last_cohort_serves_as_control() -> None:
    p = panel({4: 20, 6: 1}, 0)
    check = few(lift.did.att_gt(p))
    assert check.status == "fail" and check.params["control"] == 1
    assert few(lift.did.att_gt(panel({4: 20, 6: 20}, 0))) is None


def test_two_periods_and_triple() -> None:
    assert few(lift.did.two_by_two(panel({4: 1}, 30).window(3, 4))).status == "fail"
    assert few(lift.did.two_by_two(panel({4: 20}, 30).window(3, 4))) is None
    for size, flagged in ((1, True), (10, False)):
        cells = np.repeat(np.arange(4), [size, 10, 10, 10])
        d = pd.DataFrame({"i": range(len(cells)), "g": (cells < 2) * 4, "a": 1 - cells % 2})
        d = pd.concat([d.assign(t=t) for t in (3, 4)], ignore_index=True)
        d["y"] = np.random.default_rng(0).normal(size=len(d))
        e = lift.did.triple(lift.Panel(d, "i", "t", "y", cohort="g"), eligible="a")
        assert (few(e) is not None) == flagged


def test_late_controls_matter() -> None:
    # Two never-treated units are the only controls of the last launch date.
    p = panel({3: 20, 4: 20, 5: 20, 6: 20, 7: 20}, 2)
    assert few(lift.did.att_gt(p)).params["control"] == 2
    assert few(lift.did.etwfe(p)).status == "warn"
    # Precision weights give that date little influence on a pooled slope.
    assert few(lift.did.lp(p)) is None


def test_study_reports_it() -> None:
    study = lift.Study(panel({6: 2}, 30), question="?", assignment="staged", lang="en")
    assert study.plan().recommended == "synth.sdid"
    study.declare("did.att_gt")
    assert study.run().effect.claim == "association"


def test_continuous_and_reversals() -> None:
    p = panel({4: 2}, 30)
    d = p.data.assign(dose=(p.data.g == 4) * (1.0 + p.data.i))
    dose = lift.did.continuous(lift.Panel(d, "i", "t", "y", cohort="g"), dose="dose")
    assert few(dose).status == "fail"
    d["d"] = ((p.data.g == 4) & (p.data.t == 4)).astype(int)
    assert few(lift.did.switchers(lift.Panel(d, "i", "t", "y", treated="d"))).status == "fail"
