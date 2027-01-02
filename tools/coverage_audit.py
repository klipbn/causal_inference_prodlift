"""Trace registered implementations and check the scenario matrix independently of tiers."""

import inspect
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from types import CodeType, FrameType
from typing import Any

from prodlift.core import registry

# Each key is a concrete pytest scenario. A list of methods means a joint test.
# Only primary evidence belongs here, never a baseline or a negative control.
CASES = {
    "95% CI": """
bridge::predictive bridge.causalpy.synthetic_control
other_bridges::ols bridge.pyfixest.feols
uplift::interval[tree] bridge.causalml.tree
uplift::interval[bcf] bridge.stochtree.bcf
uplift::interval[learner] uplift.learner
delayed_panel::delayed_panel did.att_gt
did_cells_coverage::att_gt did.att_gt
regression_coverage::regression_coverage did.etwfe did.interaction_weighted did.lp did.stacked did.twfe
imputation_coverage::imputation did.imputation
did_switchers::switchers_and_dose did.switchers
did_simple_coverage::pair_coverage[dr] did.two_by_two
did_simple_coverage::pair_coverage[reg] did.two_by_two
did_simple_coverage::pair_coverage[ipw] did.two_by_two
did_simple_coverage::pair_coverage[triple] did.triple
did_simple_coverage::weighted_triple[False] did.triple
did_simple_coverage::weighted_triple[True] did.triple
did::did[single] did.two_by_two did.triple did.att_gt did.imputation did.interaction_weighted did.etwfe did.twfe did.stacked did.lp did.switchers
staggered_random::random_rollout did.staggered_random
staggered_random::short_waves[8] did.staggered_random
staggered_random::short_waves[16] did.staggered_random
budget::budget_inference[budget_split] experiment.budget_split
budget::budget_inference[cannibalization] experiment.cannibalization
budget::budget_inference[holdout] experiment.holdout
factorial::randomized[cace] experiment.cace
factorial::randomized[cluster] experiment.cluster
factorial::randomized[interaction] experiment.interaction
factorial::cluster_ratio experiment.cluster
factorial::small_arm[mean] experiment.cluster
factorial::small_arm[ratio] experiment.cluster
variance::variance[cupac] experiment.cupac
variance::variance[cuped] experiment.cuped
variance::variance[stratified] experiment.stratified
experiment::unit_inference[mean] experiment.mean
experiment::unit_inference[ratio] experiment.ratio
experiment::unit_inference[quantile] experiment.quantile
stress::stress[t3] experiment.mean
stress::stress[binary_p005] experiment.mean
stress::stress[allocation_1_to_19] experiment.mean
stress::stress[ar095] experiment.cluster
geo::geo_lift geo.lift
geo_methods::geo_methods[tbr] geo.tbr
geo_methods::geo_methods[tbr_ar] geo.tbr
geo_methods::geo_methods[pairs] geo.trimmed_match
interference::exposure interference.exposure
interference::two_stage interference.two_stage
iv::iv[False-tsls] iv.tsls
iv::iv[False-liml] iv.liml
maturity::immature_cohorts longterm.maturity
longterm::longterm longterm.ppi
mediation::interaction mediation.natural
many::pool meta.pool
aipw::robustness[False-True-aipw] obs.aipw
aipw::robustness[False-True-tmle] obs.tmle
dml::dml_coverage[dml_irm] obs.dml_irm
dml::dml_coverage[dml_plr] obs.dml_plr
balance::balance_inference[ATT-entropy_balance] obs.entropy_balance
obs::obs_null[ATE-ipw] obs.ipw
obs::obs_null[ATE-regression] obs.regression
match::three_features obs.match
qte::qte[True] qte.changes_in_changes
qte::qte[False] qte.effect
rdd_extensions::threshold_inference[window] rdd.local_randomization
sharp::sharp_null rdd.sharp
rdd::bandwidth_coverage[auto-linear] rdd.sharp
rdd::bandwidth_coverage[auto-quadratic] rdd.sharp
rdd::bandwidth_coverage[auto-sine] rdd.sharp
rdd::bandwidth_coverage[cer-linear] rdd.sharp
rdd::bandwidth_coverage[cer-quadratic] rdd.sharp
rdd::bandwidth_coverage[cer-sine] rdd.sharp
series_coverage::short_prediction[fixed] series.structural
series_coverage::short_prediction[local] series.structural
series_coverage::short_prediction[trend] series.structural
rdd_extensions::strong_fuzzy rdd.fuzzy
segments::segment_intervals uplift.segments
series_coverage::series_null[counterfactual] series.counterfactual
series_coverage::series_null[its] series.its
series_coverage::short_autocorrelated_its[40-20-0.0] series.its
series_coverage::short_autocorrelated_its[80-40-0.5] series.its
series_coverage::series_null[structural] series.structural
switchback::switchback_effect[regression-200] switchback.effect
low_rank::low_rank[factor] synth.factor
low_rank::many_factor_targets synth.factor
policy::policy_value[threshold] uplift.policy
rate::constant uplift.rate
""",
    "95% set, Anderson–Rubin": """
iv::diagnostics iv.anderson_rubin
iv_dml::iv_dml[False] iv.dml_pliv
iv_dml::iv_dml[True] iv.dml_iivm
rdd_extensions::threshold_inference[weak] rdd.fuzzy
""",
    "Conservative / placebo": """
stress::stress[four_clusters] experiment.cluster
obs::few_clusters[ipw] obs.ipw
obs::few_clusters[entropy_balance] obs.entropy_balance
obs::few_clusters[aipw] obs.aipw
sharp::cluster_threshold[60] rdd.sharp
sharp::cluster_threshold[24] rdd.sharp
synth::refits[augmented] synth.augmented
synth::refits[matrix_completion] synth.matrix_completion
synth::refits[multi_outcome] synth.multi_outcome
synth::refits[penalized] synth.penalized
synth::refits[robust] synth.robust
synth::many_refitted_targets synth.robust
synth::refits[staggered] synth.staggered
synth::seasonal_placebo[1] synth.sdid
synth::seasonal_placebo[5] synth.sdid
sdid_null::sdid_null synth.sdid
sdid_null::few_resampled_units[20-5] synth.sdid
sdid_null::few_resampled_units[5-10] synth.sdid
synth_inference::split_ar synth.sc
sc_placebo::sc_null synth.sc
forward::forward_null synth.forward
segments::homogeneous uplift.gates
""",
    "Size / power": """
dag::family_error dag.test
design::diagnostics design.aa design.srm
design::power design.sample_size design.mde
backtest::control_selection design.backtest
did_diagnostics_coverage::pretrend_power did.pretrend_power
honest_coverage::honest_coverage did.honest
explain::detection explain.segments
geo::geo_design geo.design
iv::diagnostics iv.effective_f
negative_control::negative_control_size obs.negative_control
density::density_size_power rdd.density
density::placebo_size_power rdd.placebo_cutoffs
sens::null_diagnostics sens.evalue sens.ovb sens.rosenbaum sens.tipping_point
switchback_design::switchback_power switchback.design
segments::small_groups uplift.segments uplift.gates
segments::rare_binary uplift.segments uplift.gates
segments::homogeneous uplift.segments
backtest::sim_panel design.backtest
""",
    "Identity / transport": """
mmm::transport bridge.mmm.lift_tests bridge.mmm.roi_prior
did_diagnostics_coverage::bacon did.bacon
explain::identity explain.kitagawa explain.lmdi explain.shapley
""",
    "Procedure / false alarms": """
decide::boundary_actions decide.verdict
series_coverage::short_structural_control series.structural
refute::false_alarm[60] refute.run
""",
    "80% interval": "decide::net_interval decide.money",
    "Marginal empirical Bayes": "many::winners experiment.shrinkage",
    "Prediction risk": "uplift::accuracy[learner] uplift.learner",
    "Bias / prediction error": """
synth_factors::shared_factors synth.augmented synth.multi_outcome synth.penalized synth.staggered
low_rank::low_rank[matrix_completion] synth.matrix_completion
low_rank::low_rank[robust] synth.robust
""",
    "Bias only": "rate::constant uplift.qini",
    "Sensitivity bound": "sens::hidden sens.dml_ovb",
    "Simulator calibration": "sim::gaussian_series sim.coverage",
    "Conservative Webb + exact (Webb alone fails)": "stress::wild_unequal experiment.cluster",
    "Anytime size": "sequential::monitoring experiment.sequential",
}

# A single plan, vectorized fit or fixed training history is evaluated across draws.
SHARED = {
    "design.mde",
    "design.sample_size",
    "geo.design",
    "switchback.design",
    "did.pretrend_power",
    "bridge.causalpy.synthetic_control",
    "bridge.mmm.lift_tests",
    "sim.coverage",
}


def matrix() -> dict[str, Any]:
    registry.methods()
    audit = {}
    for kind, group in CASES.items():
        for line in group.strip().splitlines():
            case, *methods = line.split()
            path = "test_" + case.replace("::", ".py::test_")
            for name in methods:
                spec = registry.lookup(name)
                if path.partition("[")[0] not in spec.coverage:
                    raise ValueError((name, path))
                item = audit.setdefault(name, {"kind": kind, "tier": spec.tier, "required": {}})
                item["required"][path] = kind
    for name, item in audit.items():
        mapped = {path.partition("[")[0] for path in item["required"]}
        if mapped != set(registry.lookup(name).coverage):
            raise ValueError((name, mapped))
    expected = {s.id for s in registry._specs.values() if s.tier != "experimental"}
    if expected != set(audit):
        raise ValueError(expected.symmetric_difference(audit))
    return dict(sorted(audit.items()))


def replications(path: str, runs: int) -> int | None:
    name = path.partition("[")[0].split("::")[-1]
    if name in {"test_gaussian_power_ceiling", "test_replay"}:
        return None
    return {
        "test_parallel": 32,
        "test_failures": 3,
        "test_seed_streams": 20,
        "test_accuracy": 100 if path.endswith("[forest]") else runs,
        "test_power": 10 * runs,
        "test_pretrend_power": 20 * runs,
        "test_control_selection": max(800, runs),
    }.get(name, runs)


@contextmanager
def trace_calls(names: dict[CodeType, str]) -> Iterator[Counter[str]]:
    counts: Counter[str] = Counter()

    def hit(code: CodeType, offset: int) -> None:
        counts[names[code]] += 1

    if sys.version_info >= (3, 12):
        monitor = sys.monitoring
        slot = next(i for i in range(6) if monitor.get_tool(i) is None)
        monitor.use_tool_id(slot, "prodlift evidence")
        event = monitor.events.PY_START
        try:
            monitor.register_callback(slot, event, hit)
            for code in names:
                monitor.set_local_events(slot, code, event)
            yield counts
        finally:
            for code in names:
                monitor.set_local_events(slot, code, 0)
            monitor.register_callback(slot, event, None)
            monitor.free_tool_id(slot)
    else:

        def profile(frame: FrameType, event: str, arg: Any) -> None:
            if event == "call" and frame.f_code in names:
                hit(frame.f_code, 0)

        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            yield counts
        finally:
            sys.setprofile(previous)


def implementations(audit: dict[str, Any]) -> dict[CodeType, str]:
    return {inspect.unwrap(registry._functions[name]).__code__: name for name in audit}


def gaps(audit: dict[str, Any], rows: list[dict[str, Any]], runs: int) -> list[str]:
    observed = {r["scenario"].removeprefix("tests/coverage/"): r for r in rows}
    missing = []
    for name, item in audit.items():
        for path in item["required"]:
            row = observed.get(path, {})
            minimum = 1 if name in SHARED or path == "test_backtest.py::test_sim_panel" else runs
            if (
                row.get("status") != "passed"
                or not row.get("metrics")
                or (row.get("replications") or 0) < runs
                or row.get("methods", {}).get(name, 0) < minimum
            ):
                missing.append(f"{name} / {path}")
    return missing
