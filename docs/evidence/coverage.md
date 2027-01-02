# Simulation results

2027-01-02 UTC · Full suite · PRODLIFT_RUNS=2000 · Python 3.13.15, prodlift 0.11.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, econml 0.17.1, causalml 0.18.0, stochtree 0.4.5, causalpy 0.9.0, pyfixest 0.70.1, causal-learn 0.1.4.9, linearmodels 7.1, statsmodels 0.15.0.

Refresh with `make coverage EVIDENCE_DIR=tools/evidence`, then run `make evidence` to render the saved results.
See `tools/evidence/coverage.json` for the recorded values and full test IDs.
Each status applies to the entire test. A dash means no numeric diagnostic was recorded.
Skipped checks provide no evidence.

The run setting is a default. Some checks use fixed sample counts or test identities.
For switchback randomization, rates give effect, carryover and anticipation null
rejections followed by carryover power. Single-market rates give size and power.

## Method audit

106 registered methods · 0 missing or failed links · 13592.9 s summed test time.

A link requires a passing case, a measurement and calls to the named implementation. The table below reports repetitions per condition and actual calls separately. Plans, vectorized transports, simulator runs and conditional predictions can reuse one fit. The experimental forest accuracy check uses 100 training sets. Selection uses 100 heterogeneous sets and the run setting for the null.

At 2,000 repetitions the 95% coverage range is 0.935–0.965, size ≤ 0.065 and absolute bias ≤ 0.1 SE. Conservative procedures have no upper coverage limit. A passing test can demonstrate a limitation. See the counterexamples below.

| Method | Tier | Check | Required scenario | Evidence |
| --- | --- | --- | --- | --- |
| `bridge.causalml.tree` | validated | 95% CI | `test_uplift.py::test_interval[tree]` | observed |
| `bridge.causalpy.synthetic_control` | validated | 95% CI | `test_bridge.py::test_predictive` | observed |
| `bridge.mmm.lift_tests` | validated | Identity / transport | `test_mmm.py::test_transport` | observed |
| `bridge.mmm.roi_prior` | validated | Identity / transport | `test_mmm.py::test_transport` | observed |
| `bridge.pyfixest.feols` | validated | 95% CI | `test_other_bridges.py::test_ols` | observed |
| `bridge.stochtree.bcf` | validated | 95% CI | `test_uplift.py::test_interval[bcf]` | observed |
| `dag.test` | validated | Size / power | `test_dag.py::test_family_error` | observed |
| `decide.money` | validated | 80% interval | `test_decide.py::test_net_interval` | observed |
| `decide.verdict` | validated | Procedure / false alarms | `test_decide.py::test_boundary_actions` | observed |
| `design.aa` | validated | Size / power | `test_design.py::test_diagnostics` | observed |
| `design.backtest` | validated | Size / power | `test_backtest.py::test_control_selection` | observed |
| `design.backtest` | validated | Size / power | `test_backtest.py::test_sim_panel` | observed |
| `design.mde` | validated | Size / power | `test_design.py::test_power` | observed |
| `design.sample_size` | validated | Size / power | `test_design.py::test_power` | observed |
| `design.srm` | certified | Size / power | `test_design.py::test_diagnostics` | observed |
| `did.att_gt` | certified | 95% CI | `test_delayed_panel.py::test_delayed_panel` | observed |
| `did.att_gt` | certified | 95% CI | `test_did_cells_coverage.py::test_att_gt` | observed |
| `did.att_gt` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.bacon` | certified | Identity / transport | `test_did_diagnostics_coverage.py::test_bacon` | observed |
| `did.etwfe` | certified | 95% CI | `test_regression_coverage.py::test_regression_coverage` | observed |
| `did.etwfe` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.honest` | certified | Size / power | `test_honest_coverage.py::test_honest_coverage` | observed |
| `did.imputation` | certified | 95% CI | `test_imputation_coverage.py::test_imputation` | observed |
| `did.imputation` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.interaction_weighted` | certified | 95% CI | `test_regression_coverage.py::test_regression_coverage` | observed |
| `did.interaction_weighted` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.lp` | validated | 95% CI | `test_regression_coverage.py::test_regression_coverage` | observed |
| `did.lp` | validated | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.pretrend_power` | validated | Size / power | `test_did_diagnostics_coverage.py::test_pretrend_power` | observed |
| `did.stacked` | certified | 95% CI | `test_regression_coverage.py::test_regression_coverage` | observed |
| `did.stacked` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.staggered_random` | validated | 95% CI | `test_staggered_random.py::test_random_rollout` | observed |
| `did.staggered_random` | validated | 95% CI | `test_staggered_random.py::test_short_waves[8]` | observed |
| `did.staggered_random` | validated | 95% CI | `test_staggered_random.py::test_short_waves[16]` | observed |
| `did.switchers` | validated | 95% CI | `test_did_switchers.py::test_switchers_and_dose` | observed |
| `did.switchers` | validated | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.triple` | validated | 95% CI | `test_did_simple_coverage.py::test_pair_coverage[triple]` | observed |
| `did.triple` | validated | 95% CI | `test_did_simple_coverage.py::test_weighted_triple[False]` | observed |
| `did.triple` | validated | 95% CI | `test_did_simple_coverage.py::test_weighted_triple[True]` | observed |
| `did.triple` | validated | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.twfe` | certified | 95% CI | `test_regression_coverage.py::test_regression_coverage` | observed |
| `did.twfe` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `did.two_by_two` | certified | 95% CI | `test_did_simple_coverage.py::test_pair_coverage[dr]` | observed |
| `did.two_by_two` | certified | 95% CI | `test_did_simple_coverage.py::test_pair_coverage[reg]` | observed |
| `did.two_by_two` | certified | 95% CI | `test_did_simple_coverage.py::test_pair_coverage[ipw]` | observed |
| `did.two_by_two` | certified | 95% CI | `test_did.py::test_did[single]` | observed |
| `experiment.budget_split` | validated | 95% CI | `test_budget.py::test_budget_inference[budget_split]` | observed |
| `experiment.cace` | certified | 95% CI | `test_factorial.py::test_randomized[cace]` | observed |
| `experiment.cannibalization` | validated | 95% CI | `test_budget.py::test_budget_inference[cannibalization]` | observed |
| `experiment.cluster` | certified | 95% CI | `test_factorial.py::test_randomized[cluster]` | observed |
| `experiment.cluster` | certified | 95% CI | `test_factorial.py::test_cluster_ratio` | observed |
| `experiment.cluster` | certified | 95% CI | `test_factorial.py::test_small_arm[mean]` | observed |
| `experiment.cluster` | certified | 95% CI | `test_factorial.py::test_small_arm[ratio]` | observed |
| `experiment.cluster` | certified | 95% CI | `test_stress.py::test_stress[ar095]` | observed |
| `experiment.cluster` | certified | Conservative / placebo | `test_stress.py::test_stress[four_clusters]` | observed |
| `experiment.cluster` | certified | Conservative Webb + exact (Webb alone fails) | `test_stress.py::test_wild_unequal` | observed |
| `experiment.cupac` | validated | 95% CI | `test_variance.py::test_variance[cupac]` | observed |
| `experiment.cuped` | certified | 95% CI | `test_variance.py::test_variance[cuped]` | observed |
| `experiment.holdout` | validated | 95% CI | `test_budget.py::test_budget_inference[holdout]` | observed |
| `experiment.interaction` | validated | 95% CI | `test_factorial.py::test_randomized[interaction]` | observed |
| `experiment.mean` | certified | 95% CI | `test_experiment.py::test_unit_inference[mean]` | observed |
| `experiment.mean` | certified | 95% CI | `test_stress.py::test_stress[t3]` | observed |
| `experiment.mean` | certified | 95% CI | `test_stress.py::test_stress[binary_p005]` | observed |
| `experiment.mean` | certified | 95% CI | `test_stress.py::test_stress[allocation_1_to_19]` | observed |
| `experiment.quantile` | validated | 95% CI | `test_experiment.py::test_unit_inference[quantile]` | observed |
| `experiment.ratio` | certified | 95% CI | `test_experiment.py::test_unit_inference[ratio]` | observed |
| `experiment.sequential` | validated | Anytime size | `test_sequential.py::test_monitoring` | observed |
| `experiment.shrinkage` | validated | Marginal empirical Bayes | `test_many.py::test_winners` | observed |
| `experiment.stratified` | validated | 95% CI | `test_variance.py::test_variance[stratified]` | observed |
| `explain.kitagawa` | certified | Identity / transport | `test_explain.py::test_identity` | observed |
| `explain.lmdi` | certified | Identity / transport | `test_explain.py::test_identity` | observed |
| `explain.segments` | validated | Size / power | `test_explain.py::test_detection` | observed |
| `explain.shapley` | certified | Identity / transport | `test_explain.py::test_identity` | observed |
| `geo.design` | validated | Size / power | `test_geo.py::test_geo_design` | observed |
| `geo.lift` | validated | 95% CI | `test_geo.py::test_geo_lift` | observed |
| `geo.tbr` | validated | 95% CI | `test_geo_methods.py::test_geo_methods[tbr]` | observed |
| `geo.tbr` | validated | 95% CI | `test_geo_methods.py::test_geo_methods[tbr_ar]` | observed |
| `geo.trimmed_match` | validated | 95% CI | `test_geo_methods.py::test_geo_methods[pairs]` | observed |
| `interference.exposure` | validated | 95% CI | `test_interference.py::test_exposure` | observed |
| `interference.two_stage` | validated | 95% CI | `test_interference.py::test_two_stage` | observed |
| `iv.anderson_rubin` | certified | 95% set, Anderson–Rubin | `test_iv.py::test_diagnostics` | observed |
| `iv.dml_iivm` | validated | 95% set, Anderson–Rubin | `test_iv_dml.py::test_iv_dml[True]` | observed |
| `iv.dml_pliv` | validated | 95% set, Anderson–Rubin | `test_iv_dml.py::test_iv_dml[False]` | observed |
| `iv.effective_f` | certified | Size / power | `test_iv.py::test_diagnostics` | observed |
| `iv.liml` | certified | 95% CI | `test_iv.py::test_iv[False-liml]` | observed |
| `iv.tsls` | certified | 95% CI | `test_iv.py::test_iv[False-tsls]` | observed |
| `longterm.maturity` | validated | 95% CI | `test_maturity.py::test_immature_cohorts` | observed |
| `longterm.ppi` | validated | 95% CI | `test_longterm.py::test_longterm` | observed |
| `mediation.natural` | validated | 95% CI | `test_mediation.py::test_interaction` | observed |
| `meta.pool` | validated | 95% CI | `test_many.py::test_pool` | observed |
| `obs.aipw` | certified | 95% CI | `test_aipw.py::test_robustness[False-True-aipw]` | observed |
| `obs.aipw` | certified | Conservative / placebo | `test_obs.py::test_few_clusters[aipw]` | observed |
| `obs.dml_irm` | certified | 95% CI | `test_dml.py::test_dml_coverage[dml_irm]` | observed |
| `obs.dml_plr` | certified | 95% CI | `test_dml.py::test_dml_coverage[dml_plr]` | observed |
| `obs.entropy_balance` | validated | 95% CI | `test_balance.py::test_balance_inference[ATT-entropy_balance]` | observed |
| `obs.entropy_balance` | validated | Conservative / placebo | `test_obs.py::test_few_clusters[entropy_balance]` | observed |
| `obs.ipw` | certified | 95% CI | `test_obs.py::test_obs_null[ATE-ipw]` | observed |
| `obs.ipw` | certified | Conservative / placebo | `test_obs.py::test_few_clusters[ipw]` | observed |
| `obs.match` | validated | 95% CI | `test_match.py::test_three_features` | observed |
| `obs.negative_control` | validated | Size / power | `test_negative_control.py::test_negative_control_size` | observed |
| `obs.regression` | certified | 95% CI | `test_obs.py::test_obs_null[ATE-regression]` | observed |
| `obs.tmle` | validated | 95% CI | `test_aipw.py::test_robustness[False-True-tmle]` | observed |
| `qte.changes_in_changes` | validated | 95% CI | `test_qte.py::test_qte[True]` | observed |
| `qte.effect` | validated | 95% CI | `test_qte.py::test_qte[False]` | observed |
| `rdd.density` | certified | Size / power | `test_density.py::test_density_size_power` | observed |
| `rdd.fuzzy` | validated | 95% CI | `test_rdd_extensions.py::test_strong_fuzzy` | observed |
| `rdd.fuzzy` | validated | 95% set, Anderson–Rubin | `test_rdd_extensions.py::test_threshold_inference[weak]` | observed |
| `rdd.local_randomization` | validated | 95% CI | `test_rdd_extensions.py::test_threshold_inference[window]` | observed |
| `rdd.placebo_cutoffs` | validated | Size / power | `test_density.py::test_placebo_size_power` | observed |
| `rdd.sharp` | certified | 95% CI | `test_sharp.py::test_sharp_null` | observed |
| `rdd.sharp` | certified | 95% CI | `test_rdd.py::test_bandwidth_coverage[auto-linear]` | observed |
| `rdd.sharp` | certified | 95% CI | `test_rdd.py::test_bandwidth_coverage[auto-quadratic]` | observed |
| `rdd.sharp` | certified | 95% CI | `test_rdd.py::test_bandwidth_coverage[auto-sine]` | observed |
| `rdd.sharp` | certified | 95% CI | `test_rdd.py::test_bandwidth_coverage[cer-linear]` | observed |
| `rdd.sharp` | certified | 95% CI | `test_rdd.py::test_bandwidth_coverage[cer-quadratic]` | observed |
| `rdd.sharp` | certified | 95% CI | `test_rdd.py::test_bandwidth_coverage[cer-sine]` | observed |
| `rdd.sharp` | certified | Conservative / placebo | `test_sharp.py::test_cluster_threshold[60]` | observed |
| `rdd.sharp` | certified | Conservative / placebo | `test_sharp.py::test_cluster_threshold[24]` | observed |
| `refute.run` | validated | Procedure / false alarms | `test_refute.py::test_false_alarm[60]` | observed |
| `sens.dml_ovb` | validated | Sensitivity bound | `test_sens.py::test_hidden` | observed |
| `sens.evalue` | certified | Size / power | `test_sens.py::test_null_diagnostics` | observed |
| `sens.ovb` | certified | Size / power | `test_sens.py::test_null_diagnostics` | observed |
| `sens.rosenbaum` | validated | Size / power | `test_sens.py::test_null_diagnostics` | observed |
| `sens.tipping_point` | validated | Size / power | `test_sens.py::test_null_diagnostics` | observed |
| `series.counterfactual` | validated | 95% CI | `test_series_coverage.py::test_series_null[counterfactual]` | observed |
| `series.its` | certified | 95% CI | `test_series_coverage.py::test_series_null[its]` | observed |
| `series.its` | certified | 95% CI | `test_series_coverage.py::test_short_autocorrelated_its[40-20-0.0]` | observed |
| `series.its` | certified | 95% CI | `test_series_coverage.py::test_short_autocorrelated_its[80-40-0.5]` | observed |
| `series.structural` | certified | 95% CI | `test_series_coverage.py::test_short_prediction[fixed]` | observed |
| `series.structural` | certified | 95% CI | `test_series_coverage.py::test_short_prediction[local]` | observed |
| `series.structural` | certified | 95% CI | `test_series_coverage.py::test_short_prediction[trend]` | observed |
| `series.structural` | certified | 95% CI | `test_series_coverage.py::test_series_null[structural]` | observed |
| `series.structural` | certified | Procedure / false alarms | `test_series_coverage.py::test_short_structural_control` | observed |
| `sim.coverage` | validated | Simulator calibration | `test_sim.py::test_gaussian_series` | observed |
| `switchback.design` | validated | Size / power | `test_switchback_design.py::test_switchback_power` | observed |
| `switchback.effect` | validated | 95% CI | `test_switchback.py::test_switchback_effect[regression-200]` | observed |
| `synth.augmented` | validated | Conservative / placebo | `test_synth.py::test_refits[augmented]` | observed |
| `synth.augmented` | validated | Bias / prediction error | `test_synth_factors.py::test_shared_factors` | observed |
| `synth.factor` | validated | 95% CI | `test_low_rank.py::test_low_rank[factor]` | observed |
| `synth.factor` | validated | 95% CI | `test_low_rank.py::test_many_factor_targets` | observed |
| `synth.forward` | validated | Conservative / placebo | `test_forward.py::test_forward_null` | observed |
| `synth.matrix_completion` | validated | Conservative / placebo | `test_synth.py::test_refits[matrix_completion]` | observed |
| `synth.matrix_completion` | validated | Bias / prediction error | `test_low_rank.py::test_low_rank[matrix_completion]` | observed |
| `synth.multi_outcome` | validated | Conservative / placebo | `test_synth.py::test_refits[multi_outcome]` | observed |
| `synth.multi_outcome` | validated | Bias / prediction error | `test_synth_factors.py::test_shared_factors` | observed |
| `synth.penalized` | validated | Conservative / placebo | `test_synth.py::test_refits[penalized]` | observed |
| `synth.penalized` | validated | Bias / prediction error | `test_synth_factors.py::test_shared_factors` | observed |
| `synth.robust` | validated | Conservative / placebo | `test_synth.py::test_refits[robust]` | observed |
| `synth.robust` | validated | Conservative / placebo | `test_synth.py::test_many_refitted_targets` | observed |
| `synth.robust` | validated | Bias / prediction error | `test_low_rank.py::test_low_rank[robust]` | observed |
| `synth.sc` | certified | Conservative / placebo | `test_synth_inference.py::test_split_ar` | observed |
| `synth.sc` | certified | Conservative / placebo | `test_sc_placebo.py::test_sc_null` | observed |
| `synth.sdid` | certified | Conservative / placebo | `test_synth.py::test_seasonal_placebo[1]` | observed |
| `synth.sdid` | certified | Conservative / placebo | `test_synth.py::test_seasonal_placebo[5]` | observed |
| `synth.sdid` | certified | Conservative / placebo | `test_sdid_null.py::test_sdid_null` | observed |
| `synth.sdid` | certified | Conservative / placebo | `test_sdid_null.py::test_few_resampled_units[20-5]` | observed |
| `synth.sdid` | certified | Conservative / placebo | `test_sdid_null.py::test_few_resampled_units[5-10]` | observed |
| `synth.staggered` | validated | Conservative / placebo | `test_synth.py::test_refits[staggered]` | observed |
| `synth.staggered` | validated | Bias / prediction error | `test_synth_factors.py::test_shared_factors` | observed |
| `uplift.gates` | validated | Conservative / placebo | `test_segments.py::test_homogeneous` | observed |
| `uplift.gates` | validated | Size / power | `test_segments.py::test_small_groups` | observed |
| `uplift.gates` | validated | Size / power | `test_segments.py::test_rare_binary` | observed |
| `uplift.learner` | validated | 95% CI | `test_uplift.py::test_interval[learner]` | observed |
| `uplift.learner` | validated | Prediction risk | `test_uplift.py::test_accuracy[learner]` | observed |
| `uplift.policy` | validated | 95% CI | `test_policy.py::test_policy_value[threshold]` | observed |
| `uplift.qini` | certified | Bias only | `test_rate.py::test_constant` | observed |
| `uplift.rate` | validated | 95% CI | `test_rate.py::test_constant` | observed |
| `uplift.segments` | validated | 95% CI | `test_segments.py::test_segment_intervals` | observed |
| `uplift.segments` | validated | Size / power | `test_segments.py::test_small_groups` | observed |
| `uplift.segments` | validated | Size / power | `test_segments.py::test_rare_binary` | observed |
| `uplift.segments` | validated | Size / power | `test_segments.py::test_homogeneous` | observed |

## Scenarios

Calls include controls and nested estimators. Only the links above count toward the method audit. A dash in repetitions denotes an identity or an incomplete check. The single-market size and power tests share draws.

| Scenario | Outcome | Measurements | Repetitions | Calls | Seconds | Scope and limitations |
| --- | --- | --- | --- | --- | --- | --- |
| `test_synth.py::test_refits[matrix_completion]` | passed | `name=matrix_completion, runs=2000, hits.mean(0)=[0.9515], rejects.mean(0)=[0.0485], bias=[0.0174927846]` | 2000 | `synth.matrix_completion=42000` | 2495.4873 | Pooled AR(0) and AR(0.7), alternating draws |
| `tests/sim/test_coverage.py::test_calibration` | passed | `n=2000, good=bias=-0.00211504419, rmse=0.0902745549, coverage=0.947, size=0.053, power=None, width=0.350445407, failures=0, mean_se=0.0893993384, runs=2000, bad=bias=-0.00211504419, rmse=0.0902745549, coverage=0.7995, size=0.2005, power=None, width=0.233630271, failures=0, mean_se=0.0595995589, runs=2000` | 2000 | `sim.coverage=2` | 2.3914 |  |
| `tests/sim/test_coverage.py::test_parallel` | passed | — | 32 | `sim.coverage=2` | 0.5452 |  |
| `tests/sim/test_coverage.py::test_failures` | passed | — | 3 | `sim.coverage=2` | 0.0036 |  |
| `tests/sim/test_coverage.py::test_seed_streams` | passed | — | 20 | `sim.coverage=3` | 0.6724 |  |
| `test_aggregates.py::test_merged_mean` | passed | `runs=2000, coverage=0.9505, 1 - coverage=0.0495, bias=-0.0116967999` | 2000 | — | 5.1422 |  |
| `test_aipw.py::test_robustness[False-True-aipw]` | passed | `method=aipw, bad_y=False, bad_p=True, cov=0.947, 1 - cov=0.053, bias / se=-0.0552892328` | 2000 | `obs.aipw=2000` | 6.7445 |  |
| `test_aipw.py::test_robustness[False-True-tmle]` | passed | `method=tmle, bad_y=False, bad_p=True, cov=0.947, 1 - cov=0.053, bias / se=-0.0552901049` | 2000 | `obs.tmle=2000` | 7.9986 |  |
| `test_aipw.py::test_robustness[True-False-aipw]` | passed | `method=aipw, bad_y=True, bad_p=False, cov=0.9545, 1 - cov=0.0455, bias / se=-0.0587586796` | 2000 | `obs.aipw=2000` | 6.7227 |  |
| `test_aipw.py::test_robustness[True-False-tmle]` | passed | `method=tmle, bad_y=True, bad_p=False, cov=0.954, 1 - cov=0.046, bias / se=-0.0569392847` | 2000 | `obs.tmle=2000` | 8.2152 |  |
| `test_aipw.py::test_robustness[True-True-aipw]` | passed | `method=aipw, bad_y=True, bad_p=True, cov=0.6575, 1 - cov=0.3425, bias / se=1.56749642` | 2000 | `obs.aipw=2000` | 6.5999 | Both nuisance models wrong, undercoverage expected |
| `test_aipw.py::test_robustness[True-True-tmle]` | passed | `method=tmle, bad_y=True, bad_p=True, cov=0.6575, 1 - cov=0.3425, bias / se=1.56749642` | 2000 | `obs.tmle=2000` | 8.3115 | Both nuisance models wrong, undercoverage expected |
| `test_backtest.py::test_control_selection` | passed | `runs=2000, hits / runs=[0.519, 0.2725, 0.058]` | 2000 | `design.backtest=2000` | 61.021 | Naive selection inflates false positives |
| `test_balance.py::test_balance_inference[ATT-entropy_balance]` | passed | `name=entropy_balance, target=ATT, runs=2000, coverage=0.9515, size=0.0485, bias / se=0.0379028636` | 2000 | `obs.entropy_balance=2000` | 4.2027 |  |
| `test_balance.py::test_balance_inference[ATT-cbps]` | passed | `name=cbps, target=ATT, runs=2000, coverage=0.9515, size=0.0485, bias / se=0.0379028636` | 2000 | — | 3.7526 |  |
| `test_balance.py::test_balance_inference[ATE-entropy_balance]` | passed | `name=entropy_balance, target=ATE, runs=2000, coverage=0.9545, size=0.0455, bias / se=0.0175229201` | 2000 | `obs.entropy_balance=2000` | 4.8268 |  |
| `test_balance.py::test_balance_inference[ATE-cbps]` | passed | `name=cbps, target=ATE, runs=2000, coverage=0.9555, size=0.0445, bias / se=0.0186139819` | 2000 | — | 4.03 |  |
| `test_balance.py::test_balance_inference[ATO-entropy_balance]` | passed | `name=entropy_balance, target=ATO, runs=2000, coverage=0.9545, size=0.0455, bias / se=0.0164567737` | 2000 | `obs.entropy_balance=2000` | 4.4993 |  |
| `test_balance.py::test_balance_inference[ATO-cbps]` | passed | `name=cbps, target=ATO, runs=2000, coverage=0.9545, size=0.0455, bias / se=0.0164567737` | 2000 | — | 4.5118 |  |
| `test_bridge.py::test_predictive` | passed | `runs=2000, coverage=0.953, 1 - coverage=0.047, bias=0.0198892273` | 2000 | `bridge.causalpy.synthetic_control=1` | 27.7625 | Conditional on one fitted history |
| `test_budget.py::test_budget_inference[budget_split]` | passed | `method=budget_split, runs=2000, cov=0.9565, size=0.0435, bias / se=-0.0434978604` | 2000 | `experiment.budget_split=2000` | 6.1512 |  |
| `test_synth.py::test_refits[staggered]` | passed | `name=staggered, runs=2000, hits.mean(0)=[0.9395], rejects.mean(0)=[0.0605], bias=[0.00846597243]` | 2000 | `synth.staggered=42000` | 2095.8335 | Pooled AR(0) and AR(0.7), alternating draws |
| `test_budget.py::test_budget_inference[holdout]` | passed | `method=holdout, runs=2000, cov=0.9495, size=0.0505, bias / se=0.0154630606` | 2000 | `experiment.holdout=2000, experiment.mean=2000` | 5.8984 |  |
| `test_budget.py::test_budget_inference[cannibalization]` | passed | `method=cannibalization, runs=2000, cov=0.9555, size=0.0445, bias / se=0.0261723358` | 2000 | `experiment.cannibalization=2000` | 13.1722 |  |
| `test_budget.py::test_market_lift` | passed | `market +10%, runs=2000, truth=0.0176589194, lift_mean=0.017607302, cov=0.9455, bias / se=-0.0322550597` | 2000 | `experiment.budget_split=2000` | 13.253 |  |
| `test_contract_ratio.py::test_denominator_weighted_ratio` | passed | — | 2000 | — | 3.0733 |  |
| `test_dag.py::test_family_error` | passed | `runs=2000, errors / runs=0.054, hits / runs=1` | 2000 | `dag.test=4000` | 2.4898 |  |
| `test_decide.py::test_net_interval` | passed | `runs=2000, hits / runs=0.7885` | 2000 | `decide.money=2000` | 0.0682 |  |
| `test_decide.py::test_boundary_actions` | passed | `code=ship, runs=2000, actions.count(code) / runs=0.093` | 2000 | `decide.money=2000, decide.verdict=2000` | 0.0741 |  |
| `test_decide.py::test_boundary_actions` | passed | `code=stop, runs=2000, actions.count(code) / runs=0.114` | 2000 | `decide.money=2000, decide.verdict=2000` | 0.0741 |  |
| `test_delayed_panel.py::test_delayed_panel` | passed | `runs=2000, raw=2.9766375, est=3.97364258, se=0.612935187, coverage=0.956` | 2000 | `did.att_gt=4000` | 23.0594 |  |
| `test_density.py::test_density_size_power` | passed | `runs=2000, size=0.0505, power=1` | 2000 | `rdd.density=4000` | 4.3514 |  |
| `test_density.py::test_density_promised_power` | passed | `promised, runs=2000, rows=300, np.mean(found)=0.2385, np.mean(promised)=0.232776514` | 2000 | `rdd.density=4000` | 2.717 |  |
| `test_density.py::test_density_promised_power` | passed | `promised, runs=2000, rows=800, np.mean(found)=0.4285, np.mean(promised)=0.441656623` | 2000 | `rdd.density=4000` | 2.717 |  |
| `test_density.py::test_placebo_size_power` | passed | `placebo, runs=2000, size=0.049, power=1` | 2000 | `rdd.placebo_cutoffs=4000, rdd.sharp=16000` | 40.1742 |  |
| `test_design.py::test_power` | passed | `distribution=normal, n=1570, len(hits)=20000, np.mean(hits)=0.80115` | 20000 | `design.mde=2, design.sample_size=2` | 2.5073 |  |
| `test_design.py::test_power` | passed | `distribution=t, n=1571, len(hits)=20000, np.mean(hits)=0.79635` | 20000 | `design.mde=2, design.sample_size=2` | 2.5073 |  |
| `test_design.py::test_diagnostics` | passed | `runs=2000, size=0.055, detection=0.9815, aa_size=0.0502966667` | 2000 | `design.aa=2000, design.srm=2000` | 6.5474 |  |
| `test_did.py::test_did[single]` | passed | `did.att_gt · hit=0.948, reject=0.052, error=-0.00118571438, se=0.152062413, bias=-0.00779755074` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.continuous · hit=0.9515, reject=0.0485, error=-0.00115166709, se=0.192245121, bias=-0.00599061801` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.etwfe · hit=0.949, reject=0.051, error=-0.000563151895, se=0.118395097, bias=-0.00475654744` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.imputation · hit=0.9475, reject=0.0525, error=-0.000563151895, se=0.117778134, bias=-0.0047814639` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.interaction_weighted · hit=0.948, reject=0.052, error=-0.00118571438, se=0.152912444, bias=-0.00775420461` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.lp · hit=0.9535, reject=0.0465, error=-0.00208572127, se=0.167125662, bias=-0.0124799582` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.stacked · hit=0.9485, reject=0.0515, error=-0.00146315879, se=0.136360061, bias=-0.0107301124` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.switchers · hit=0.9515, reject=0.0485, error=-0.00115166709, se=0.192646888, bias=-0.00597812453` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.triple · hit=0.9395, reject=0.0605, error=-0.00344509894, se=0.386414541, bias=-0.00891555201` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.twfe · hit=0.949, reject=0.051, error=-0.000563151895, se=0.118271101, bias=-0.00476153421` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[single]` | passed | `did.two_by_two · hit=0.9515, reject=0.0485, error=-0.00115166709, se=0.192245121, bias=-0.00599061801` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 81.5211 |  |
| `test_did.py::test_did[staged]` | passed | `did.att_gt · hit=0.9465, reject=0.0535, error=-0.000322083255, se=0.12994681, bias=-0.00247857763` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.continuous · hit=0.944, reject=0.056, error=-0.00246974509, se=0.192390118, bias=-0.0128371723` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.etwfe · hit=0.9395, reject=0.0605, error=7.9437383e-05, se=0.104582391, bias=0.00075956748` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.imputation · hit=0.938, reject=0.062, error=7.9437383e-05, se=0.103964628, bias=0.000764080869` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.interaction_weighted · hit=0.9465, reject=0.0535, error=-0.000496638833, se=0.134475105, bias=-0.0036931656` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.lp · hit=0.9475, reject=0.0525, error=9.35818127e-05, se=0.126645793, bias=0.000738925554` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.stacked · hit=0.9465, reject=0.0535, error=0.000630817759, se=0.104498356, bias=0.00603662856` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.switchers · hit=0.9445, reject=0.0555, error=-0.00105697744, se=0.147484397, bias=-0.00716670684` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.triple · hit=0.9455, reject=0.0545, error=-0.000315125844, se=0.386750548, bias=-0.000814803873` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.twfe · hit=0.949, reject=0.051, error=0.000354048901, se=0.0967914179, bias=0.00365785426` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[staged]` | passed | `did.two_by_two · hit=0.944, reject=0.056, error=-0.00246974509, se=0.192390118, bias=-0.0128371723` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 86.2138 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.att_gt · hit=0.953, reject=0.047, error=0.00286124838, se=0.232867454, bias=0.0122870257` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.continuous · hit=0.954, reject=0.046, error=0.00418525709, se=0.221791643, bias=0.01887022` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.etwfe · hit=0.9475, reject=0.0525, error=0.00315405327, se=0.220342304, bias=0.0143143337` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.imputation · hit=0.9465, reject=0.0535, error=0.00315405327, se=0.219040752, bias=0.0143993903` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.interaction_weighted · hit=0.9505, reject=0.0495, error=0.00345227857, se=0.236377376, bias=0.014604945` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.lp · hit=0.951, reject=0.049, error=0.00107905927, se=0.174202293, bias=0.00619428853` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.stacked · hit=0.9505, reject=0.0495, error=0.00109847419, se=0.157938838, bias=0.00695506059` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.switchers · hit=0.944, reject=0.056, error=0.000437129033, se=0.167265056, bias=0.00261339124` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.triple · hit=0.9515, reject=0.0485, error=-0.00669008423, se=0.446068447, bias=-0.0149978871` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.twfe · hit=0.9535, reject=0.0465, error=0.00191709079, se=0.153072803, bias=0.0125240458` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[heterogeneous]` | passed | `did.two_by_two · hit=0.954, reject=0.046, error=0.00418525709, se=0.221791643, bias=0.01887022` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 88.5837 |  |
| `test_did.py::test_did[ar]` | passed | `did.att_gt · hit=0.937, reject=0.063, error=-0.0011029577, se=0.137433711, bias=-0.00802537964` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.continuous · hit=0.945, reject=0.055, error=-0.000728156683, se=0.144669682, bias=-0.00503323621` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.etwfe · hit=0.944, reject=0.056, error=-0.000714443331, se=0.136455427, bias=-0.00523572675` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.imputation · hit=0.9435, reject=0.0565, error=-0.000714443331, se=0.135649392, bias=-0.00526683772` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.interaction_weighted · hit=0.9355, reject=0.0645, error=-0.00126200458, se=0.143252291, bias=-0.0088096642` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.lp · hit=0.9455, reject=0.0545, error=0.000101148869, se=0.115158669, bias=0.0008783435` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.stacked · hit=0.9455, reject=0.0545, error=0.000372927475, se=0.116645363, bias=0.00319710502` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.switchers · hit=0.9415, reject=0.0585, error=-0.000959954172, se=0.111910663, bias=-0.00857786155` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.triple · hit=0.943, reject=0.057, error=0.00519440767, se=0.290838987, bias=0.0178600803` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.twfe · hit=0.9515, reject=0.0485, error=0.000141529509, se=0.117552903, bias=0.00120396438` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[ar]` | passed | `did.two_by_two · hit=0.945, reject=0.055, error=-0.000728156683, se=0.144669682, bias=-0.00503323621` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 71.6286 |  |
| `test_did.py::test_did[small]` | passed | `did.att_gt · hit=0.948, reject=0.052, error=-0.000963525689, se=0.127793299, bias=-0.00753971996` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.continuous · hit=0.945, reject=0.055, error=-0.00328641397, se=0.189990831, bias=-0.0172977504` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.etwfe · hit=0.9475, reject=0.0525, error=-0.000346673694, se=0.106710864, bias=-0.00324871977` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.imputation · hit=0.9385, reject=0.0615, error=-0.000346673694, se=0.102697703, bias=-0.00337567134` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.interaction_weighted · hit=0.95, reject=0.05, error=-0.00110763668, se=0.136951204, bias=-0.00808781994` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.lp · hit=0.948, reject=0.052, error=-0.000188501741, se=0.128115123, bias=-0.00147134652` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.stacked · hit=0.9495, reject=0.0505, error=0.000524180021, se=0.105679966, bias=0.00496006995` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.switchers · hit=0.9405, reject=0.0595, error=-0.00170548518, se=0.14896166, bias=-0.0114491553` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.triple · hit=0.9445, reject=0.0555, error=0.00497026354, se=0.369844345, bias=0.0134387982` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.twfe · hit=0.949, reject=0.051, error=0.000359787625, se=0.0982892228, bias=0.00366049924` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did.py::test_did[small]` | passed | `did.two_by_two · hit=0.945, reject=0.055, error=-0.00328641397, se=0.189990831, bias=-0.0172977504` | 2000 | `did.att_gt=2000, did.etwfe=2000, did.imputation=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.switchers=2000, did.triple=2000, did.twfe=2000, did.two_by_two=2000` | 69.7138 |  |
| `test_did_diagnostics_coverage.py::test_pretrend_power` | passed | `len(x)=40000, rate=0.500275` | 40000 | `did.pretrend_power=1` | 0.0029 |  |
| `test_did_diagnostics_coverage.py::test_bacon` | passed | `RUNS=2000, worst=6.66133815e-16` | 2000 | `did.bacon=2000` | 3.4736 |  |
| `test_uplift.py::test_interval[bcf]` | passed | `runs=2000, cov=0.9535, 1 - cov=0.0465, bias / se=-0.0441762012` | 2000 | `bridge.stochtree.bcf=2000` | 1487.4158 |  |
| `test_did_simple_coverage.py::test_pair_coverage[dr]` | passed | `method=dr, coverage=0.9535, 1 - coverage=0.0465, bias / se=-0.0315332061` | 2000 | `did.two_by_two=2000` | 6.2716 |  |
| `test_did_simple_coverage.py::test_pair_coverage[ipw]` | passed | `method=ipw, coverage=0.9525, 1 - coverage=0.0475, bias / se=-0.0209664033` | 2000 | `did.two_by_two=2000` | 7.2575 |  |
| `test_did_simple_coverage.py::test_pair_coverage[reg]` | passed | `method=reg, coverage=0.952, 1 - coverage=0.048, bias / se=-0.035620347` | 2000 | `did.two_by_two=2000` | 6.7594 |  |
| `test_did_simple_coverage.py::test_pair_coverage[triple]` | passed | `method=triple, coverage=0.943, 1 - coverage=0.057, bias / se=-0.0139249659` | 2000 | `did.triple=2000` | 11.1732 |  |
| `test_did_simple_coverage.py::test_weighted_triple[False]` | passed | `triple, 'varying' if varying else 'constant'=constant, coverage=0.9505` | 2000 | `did.triple=2000` | 6.0904 |  |
| `test_did_simple_coverage.py::test_weighted_triple[True]` | passed | `triple, 'varying' if varying else 'constant'=varying, coverage=0.9415` | 2000 | `did.triple=2000` | 6.5283 |  |
| `test_did_switchers.py::test_switchers_and_dose` | passed | `coverage=[0.952, 0.9515, 0.9465, 0.9445, 0.9465, 0.948], bias=[0.00786246613, -0.0488173929, -0.0187662933, -0.0110529237, -0.034482889, 0.00708287679]` | 2000 | `did.switchers=2000` | 14.5308 |  |
| `test_dml.py::test_dml_coverage[dml_plr]` | passed | `name=dml_plr, coverage bias/se size, cov=0.9475, bias / se=0.00115048073, size=0.0525` | 2000 | `obs.dml_plr=2000` | 8.9818 |  |
| `test_dml.py::test_dml_coverage[dml_irm]` | passed | `name=dml_irm, coverage bias/se size, cov=0.9515, bias / se=0.0162192514, size=0.0485` | 2000 | `obs.dml_irm=2000` | 85.1496 |  |
| `test_experiment.py::test_unit_inference[mean]` | passed | `method=mean, runs=2000, coverage=0.9425, size=0.0575, bias / se=-0.0154409712, naive / runs=0` | 2000 | `experiment.mean=2000` | 6.2654 |  |
| `test_experiment.py::test_unit_inference[ratio]` | passed | `method=ratio, runs=2000, coverage=0.9475, size=0.0525, bias / se=-0.00748777165, naive / runs=0.3205` | 2000 | `experiment.ratio=4000` | 20.7828 | Naive row analysis ignores repeated units |
| `test_experiment.py::test_unit_inference[quantile]` | passed | `method=quantile, runs=2000, coverage=0.949, size=0.051, bias / se=-0.0285575259, naive / runs=0` | 2000 | `experiment.quantile=2000` | 10.7718 |  |
| `test_explain.py::test_identity` | passed | `RUNS=2000, worst=7.10542736e-15` | 2000 | `explain.kitagawa=2000, explain.lmdi=4000, explain.shapley=2000` | 16.0363 |  |
| `test_explain.py::test_detection` | passed | `100, hits=100, false=3` | 2000 | `explain.segments=4000` | 12.125 |  |
| `test_explain.py::test_detection` | passed | `RUNS=2000, hits=1997, false=46` | 2000 | `explain.segments=4000` | 12.125 |  |
| `test_factorial.py::test_randomized[cluster]` | passed | `name=cluster, runs=2000, cover=0.9495, size=0.0505, bias / se=0.0105302448` | 2000 | `experiment.cluster=2000` | 7.8766 |  |
| `test_factorial.py::test_randomized[cace]` | passed | `name=cace, runs=2000, cover=0.9515, size=0.0485, bias / se=-0.0483685803` | 2000 | `experiment.cace=2000` | 4.6603 |  |
| `test_factorial.py::test_randomized[interaction]` | passed | `name=interaction, runs=2000, cover=0.943, size=0.057, bias / se=0.00393582172` | 2000 | `experiment.interaction=2000` | 4.1014 |  |
| `test_factorial.py::test_cluster_ratio` | passed | `cluster_ratio, runs=2000, cover=0.949, size=0.051, bias / se=0.0348049286` | 2000 | `experiment.cluster=2000, experiment.ratio=2000` | 7.7895 |  |
| `test_factorial.py::test_small_arm[mean]` | passed | `small_arm, kind=mean, runs=2000, cover=0.9365, size=0.0635, bias / se=-0.0425961406` | 2000 | `experiment.cluster=2000` | 6.5755 |  |
| `test_factorial.py::test_small_arm[ratio]` | passed | `small_arm, kind=ratio, runs=2000, cover=0.9445, size=0.0555, bias / se=0.00602598438` | 2000 | `experiment.cluster=2000` | 6.0201 |  |
| `test_low_rank.py::test_low_rank[matrix_completion]` | passed | `name=matrix_completion, runs=2000, bias=0.0256193352, hits / runs if name == 'factor' else None=None` | 2000 | `synth.matrix_completion=24000` | 1227.3477 |  |
| `test_forward.py::test_forward_null` | passed | `runs, placebo size, naive size, standardized bias, runs=2000, size=0.039, naive=0.16, bias=0.0115720452` | 2000 | `synth.forward=2000` | 34.8387 | Naive time test ignores donor selection |
| `test_geo.py::test_geo_design` | passed | `held out, plan.mde=0.03, plan.size=0, true, truth=0.0241795883, q25, np.quantile(random, 0.25)=0.0296122869` | 2000 | `design.backtest=49, geo.design=1, geo.lift=2000, synth.sdid=2519` | 7.7885 |  |
| `test_geo.py::test_geo_design` | passed | `size bias/se, size=0.049, bias / se=-0.0266526158` | 2000 | `design.backtest=49, geo.design=1, geo.lift=2000, synth.sdid=2519` | 7.7885 |  |
| `test_geo.py::test_geo_lift` | passed | `iROAS coverage bias/se, cov=0.9455, bias / se=0.00871217927` | 2000 | `geo.lift=2000, synth.sdid=2000` | 5.3878 |  |
| `test_geo_methods.py::test_geo_methods[tbr]` | passed | `scenario=tbr, coverage bias/se size, cov=0.9565, bias / se=-0.0114452119, size=0.0435` | 2000 | `geo.tbr=2000` | 4.2837 |  |
| `test_geo_methods.py::test_geo_methods[tbr_ar]` | passed | `scenario=tbr_ar, coverage bias/se size, cov=0.941, bias / se=-0.00365800406, size=0.059` | 2000 | `geo.tbr=2000` | 4.0418 |  |
| `test_geo_methods.py::test_geo_methods[pairs]` | passed | `scenario=pairs, coverage bias/se size, cov=0.9485, bias / se=0.00034239348, size=0.0515` | 2000 | `geo.trimmed_match=2000` | 3.6721 |  |
| `test_geo_methods.py::test_geo_methods[outliers]` | passed | `scenario=outliers, coverage bias/se size, cov=0.9575, bias / se=-0.00426457546, size=0.0425` | 2000 | `geo.trimmed_match=2000` | 3.4616 |  |
| `test_honest_coverage.py::test_honest_coverage` | passed | `kind=relative, hits=1910, n=2000` | 2000 | `did.honest=4000` | 7.4829 |  |
| `test_honest_coverage.py::test_honest_coverage` | passed | `kind=smoothness, hits=1896, n=2000` | 2000 | `did.honest=4000` | 7.4829 |  |
| `test_imputation_coverage.py::test_imputation` | passed | `coverage=[0.9495, 0.95], np.mean(errors, axis=0)=[-0.0317273773, -0.0317307181]` | 2000 | `did.imputation=4000` | 22.3424 |  |
| `test_interference.py::test_exposure` | passed | `ordinary, np.mean(naive)=0.999211993` | 2000 | `interference.exposure=6000` | 16.9769 |  |
| `test_interference.py::test_exposure` | passed | `name=network, truth=3, bias, bias=-0.00186303864, SE, se=0.0815015825, coverage, coverage=0.95` | 2000 | `interference.exposure=6000` | 16.9769 |  |
| `test_interference.py::test_exposure` | passed | `ordinary, np.mean(naive)=1.00006896` | 2000 | `interference.exposure=6000` | 16.9769 |  |
| `test_interference.py::test_exposure` | passed | `name=network, truth=1, bias, bias=-0.00288941672, SE, se=0.0816788126, coverage, coverage=0.961` | 2000 | `interference.exposure=6000` | 16.9769 |  |
| `test_interference.py::test_exposure` | passed | `ordinary, np.mean(naive)=0.00154403456` | 2000 | `interference.exposure=6000` | 16.9769 |  |
| `test_interference.py::test_exposure` | passed | `name=network, truth=0, bias, bias=0.000824493345, SE, se=0.0815947707, coverage, coverage=0.952` | 2000 | `interference.exposure=6000` | 16.9769 |  |
| `test_interference.py::test_two_stage` | passed | `name=direct, truth=2, bias, bias=0.000432030447, SE, se=0.0814547768, coverage, coverage=0.9505` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=indirect, truth=2, bias, bias=0.00275678134, SE, se=0.163245158, coverage, coverage=0.9475` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=total, truth=4, bias, bias=0.00318881178, SE, se=0.152676606, coverage, coverage=0.9505` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=overall, truth=3, bias, bias=0.00336318341, SE, se=0.149976567, coverage, coverage=0.9435` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=direct, truth=0, bias, bias=-0.00108540761, SE, se=0.0814858112, coverage, coverage=0.9385` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=indirect, truth=0, bias, bias=-0.000439766359, SE, se=0.163176042, coverage, coverage=0.9505` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=total, truth=0, bias, bias=-0.00152517397, SE, se=0.152383137, coverage, coverage=0.954` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_interference.py::test_two_stage` | passed | `name=overall, truth=0, bias, bias=-0.00186297466, SE, se=0.149682806, coverage, coverage=0.953` | 2000 | `interference.two_stage=4000` | 4.0285 |  |
| `test_iv.py::test_iv[True-tsls]` | passed | `method.__name__=tsls, weak=True, ar / runs=0.9495, wald / runs=0.6945, warnings / runs=1` | 2000 | `iv.tsls=2000` | 2.2913 | Weak instrument, Wald undercoverage expected, use AR |
| `test_iv.py::test_iv[True-liml]` | passed | `method.__name__=liml, weak=True, ar / runs=0.9495, wald / runs=0.6945, warnings / runs=1` | 2000 | `iv.liml=2000` | 2.4364 | Weak instrument, Wald undercoverage expected, use AR |
| `test_iv.py::test_iv[False-tsls]` | passed | `method.__name__=tsls, weak=False, ar / runs=0.9495, wald / runs=0.953, warnings / runs=0` | 2000 | `iv.tsls=2000` | 2.4215 |  |
| `test_iv.py::test_iv[False-tsls]` | passed | `runs=2000, coverage=0.9495, 1 - coverage=0.0505, bias / se=-0.0499668229` | 2000 | `iv.tsls=2000` | 2.4215 |  |
| `test_iv.py::test_iv[False-liml]` | passed | `method.__name__=liml, weak=False, ar / runs=0.9495, wald / runs=0.953, warnings / runs=0` | 2000 | `iv.liml=2000` | 2.3267 |  |
| `test_iv.py::test_iv[False-liml]` | passed | `runs=2000, coverage=0.9495, 1 - coverage=0.0505, bias / se=-0.0499668229` | 2000 | `iv.liml=2000` | 2.3267 |  |
| `test_iv.py::test_diagnostics` | passed | `joint AR, weak flag, Sargan, covered / runs=0.9425, weak / runs=1, rejected / runs=0.055` | 2000 | `iv.anderson_rubin=2000, iv.effective_f=2000, iv.liml=2000` | 5.8709 |  |
| `test_iv_dml.py::test_iv_dml[False]` | passed | `method.__name__=dml_pliv, runs=2000, coverage bias/SE size, cov=0.935, bias / se=0.00695459377, 1 - cov=0.065` | 2000 | `iv.dml_pliv=2000` | 30.4722 |  |
| `test_kalman_forecast.py::test_walk_prediction` | passed | `runs=2000, coverage=0.949, bias=0.0152187243` | 2000 | — | 15.6135 |  |
| `test_linear_intervals.py::test_linear_intervals` | passed | `coverage=[0.9425, 0.947], np.mean(errors, axis=0)=[-0.0601915925, -0.0267187942]` | 2000 | — | 0.4164 |  |
| `test_logit_wald.py::test_logit_wald` | passed | `runs=2000, coverage=0.9525, np.mean(z)=0.0208276126` | 2000 | — | 1.3354 |  |
| `test_longterm.py::test_longterm` | passed | `index · bias=-0.00149367529, se=0.100242011, coverage=0.953, ratio=0.449200897` | 2000 | `longterm.ppi=4000` | 6.8447 |  |
| `test_longterm.py::test_longterm` | passed | `s · bias=-0.00215280759, se=0.141229174, coverage=0.95, ratio=0.632715471` | 2000 | `longterm.ppi=4000` | 6.8447 |  |
| `test_longterm.py::test_longterm` | passed | `z · bias=-0.00266656729, se=0.222945583, coverage=0.941, ratio=0.998073636` | 2000 | `longterm.ppi=4000` | 6.8447 |  |
| `test_synth.py::test_refits[penalized]` | passed | `name=penalized, runs=2000, hits.mean(0)=[0.9425], rejects.mean(0)=[0.0575], bias=[0.0333034854]` | 2000 | `synth.penalized=42000` | 958.285 | Pooled AR(0) and AR(0.7), alternating draws |
| `test_low_rank.py::test_low_rank[robust]` | passed | `name=robust, runs=2000, bias=0.0371751471, hits / runs if name == 'factor' else None=None` | 2000 | `synth.robust=24000` | 10.3652 |  |
| `test_low_rank.py::test_low_rank[factor]` | passed | `name=factor, runs=2000, bias=0.036244283, hits / runs if name == 'factor' else None=0.96` | 2000 | `synth.factor=2000` | 8.0055 |  |
| `test_low_rank.py::test_many_factor_targets` | passed | `factor, runs=2000, hits.mean()=0.946, bias=0.0239985836` | 2000 | `synth.factor=2000` | 9.912 |  |
| `test_many.py::test_winners` | passed | `winner bias, np.mean(before)=1.211187, np.mean(after)=-0.0273627256, coverage, coverage=0.94093` | 2000 | `experiment.shrinkage=2000` | 2.8216 |  |
| `test_many.py::test_pool` | passed | `method=fixed, RUNS=2000, covered / RUNS=0.952, bias / se=0.0106353865, size=0.048` | 2000 | `meta.pool=4000` | 0.447 |  |
| `test_many.py::test_pool` | passed | `method=random, RUNS=2000, covered / RUNS=0.95, bias / se=0.00422187444, size=0.05` | 2000 | `meta.pool=4000` | 0.447 |  |
| `test_match.py::test_three_features` | passed | `runs=2000, bias=0.000664864353, se=0.0834709524, size=0.05, 1 - size=0.95, raw_bias=0.219856833` | 2000 | `obs.match=4000` | 17.4389 |  |
| `test_maturity.py::test_immature_cohorts` | passed | `runs=2000, truth=0.0976482254, raw=0.0829225125, est=0.0976534639, se=0.00165233616, coverage=0.9485` | 2000 | `longterm.maturity=2000` | 5.2085 |  |
| `test_mediation.py::test_interaction` | passed | `coverage, cov=[0.947, 0.945, 0.9455], size, 1 - cov[0]=0.053, bias/SE, bias / se=[-0.0230447488, 0.0182414508, 0.00375730902]` | 2000 | `mediation.natural=2000` | 110.619 |  |
| `test_mmm.py::test_transport` | passed | `hits=1910, runs=2000, hits / runs=0.955, size=0.045, bias=-0.00442633161` | 2000 | `bridge.mmm.lift_tests=1, bridge.mmm.roi_prior=2000` | 0.1261 |  |
| `test_multiplicity_delta.py::test_joint_null` | passed | `runs=2000, rejected=107, covered=[1905, 1906]` | 2000 | — | 1.4458 |  |
| `test_negative_control.py::test_negative_control_size` | passed | `runs=2000, size=0.055, 1 - size=0.945` | 2000 | `obs.aipw=4000, obs.negative_control=2000` | 54.8678 |  |
| `test_neighbours.py::test_net_coverage` | passed | `coverage=0.9435, np.mean(rejected)=0.0505, bias / se=0.0419223953` | 2000 | `did.two_by_two=12000` | 85.3285 |  |
| `test_obs.py::test_obs_null[ATE-ipw]` | passed | `name=ipw, target=ATE, runs=2000, coverage=0.95, size=0.05, bias=0.0409185885` | 2000 | `obs.ipw=2000` | 4.8875 |  |
| `test_obs.py::test_obs_null[ATE-regression]` | passed | `name=regression, target=ATE, runs=2000, coverage=0.9505, size=0.0495, bias=0.035558441` | 2000 | `obs.regression=2000` | 3.7156 |  |
| `test_obs.py::test_obs_null[ATT-ipw]` | passed | `name=ipw, target=ATT, runs=2000, coverage=0.95, size=0.05, bias=0.0407433474` | 2000 | `obs.ipw=2000` | 5.0624 |  |
| `test_obs.py::test_obs_null[ATT-regression]` | passed | `name=regression, target=ATT, runs=2000, coverage=0.9515, size=0.0485, bias=0.0431793785` | 2000 | `obs.regression=2000` | 3.5443 |  |
| `test_obs.py::test_obs_null[ATO-ipw]` | passed | `name=ipw, target=ATO, runs=2000, coverage=0.95, size=0.05, bias=0.0375705312` | 2000 | `obs.ipw=2000` | 5.1343 |  |
| `test_obs.py::test_obs_null[ATO-regression]` | passed | `name=regression, target=ATO, runs=2000, coverage=0.9505, size=0.0495, bias=0.0372665103` | 2000 | `obs.regression=2000` | 5.3878 |  |
| `test_obs.py::test_few_clusters[ipw]` | passed | `name=ipw, runs=2000, coverage=0.9505, size=0.0495, mean / se=0.0168579884` | 2000 | `obs.ipw=2000` | 4.2561 |  |
| `test_obs.py::test_few_clusters[entropy_balance]` | passed | `name=entropy_balance, runs=2000, coverage=0.9495, size=0.0505, mean / se=0.00965508005` | 2000 | `obs.entropy_balance=2000` | 4.0396 |  |
| `test_obs.py::test_few_clusters[aipw]` | passed | `name=aipw, runs=2000, coverage=0.973, size=0.027, mean / se=0.00384660508` | 2000 | `obs.aipw=2000` | 37.4279 |  |
| `test_many.py::test_many` | passed | `FWER, rejected=97, RUNS=2000, rejected / RUNS=0.0485` | 2000 | `experiment.mean=40000` | 354.5324 |  |
| `test_did_cells_coverage.py::test_att_gt` | passed | `coverage=[0.9465, 0.946, 0.9465, 0.9455, 0.9465, 0.945], np.mean(errors, axis=0)=[-0.0245441908, -0.0246387648, -0.0245331476, -0.0238091536, -0.0264673575, -0.0259334683]` | 2000 | `did.att_gt=12000` | 103.673 |  |
| `test_obs_overlap.py::test_normal_effect` | passed | `runs=2000, covered / runs=0.955, size / runs=0.045, bias=-0.0239961044` | 2000 | — | 1.7894 |  |
| `test_other_bridges.py::test_shuffled` | passed | `PC family size, hits / RUNS=0.015` | 2000 | — | 5.2431 |  |
| `test_other_bridges.py::test_ols` | passed | `OLS coverage, size, bias/SE, coverage=0.9505, size=0.0495, bias=0.0354947386` | 2000 | `bridge.pyfixest.feols=2000` | 8.7257 |  |
| `test_peeking.py::test_peeking` | passed | `hits=40, runs=2000` | 2000 | — | 0.4266 |  |
| `test_peeking.py::test_rare_bernoulli[0-1]` | passed | `hits=10, runs=2000` | 2000 | — | 3.7886 |  |
| `test_peeking.py::test_rare_bernoulli[2-1]` | passed | `hits=10, runs=2000` | 2000 | — | 3.5332 |  |
| `test_peeking.py::test_rare_bernoulli[2-3]` | passed | `hits=10, runs=2000` | 2000 | — | 3.4894 |  |
| `test_policy.py::test_policy_value[threshold]` | passed | `kind=threshold, runs=2000, cov=0.95, bias / se=0.0110291253` | 2000 | `uplift.learner=2000, uplift.policy=2000` | 44.9075 |  |
| `test_policy.py::test_policy_value[threshold]` | passed | `kind=threshold, runs=2000, cov=0.9415, bias / se=0.0146577093` | 2000 | `uplift.learner=2000, uplift.policy=2000` | 44.9075 |  |
| `test_policy.py::test_policy_value[tree]` | passed | `kind=tree, runs=2000, cov=0.9405, bias / se=0.0163963698` | 2000 | `uplift.learner=2000, uplift.policy=2000` | 39.8755 |  |
| `test_policy.py::test_policy_value[tree]` | passed | `kind=tree, runs=2000, cov=0.952, bias / se=-0.00846084872` | 2000 | `uplift.learner=2000, uplift.policy=2000` | 39.8755 |  |
| `test_qte.py::test_qte[False]` | passed | `cic=False, q=0.5, hit=0.9525, 1 - hit=0.0475, ratio=0.00937626856` | 2000 | `qte.effect=2000` | 9.3275 |  |
| `test_qte.py::test_qte[False]` | passed | `cic=False, q=0.9, hit=0.952, 1 - hit=0.048, ratio=0.00331612568` | 2000 | `qte.effect=2000` | 9.3275 |  |
| `test_qte.py::test_qte[False]` | passed | `band, band=0.9475` | 2000 | `qte.effect=2000` | 9.3275 |  |
| `test_qte.py::test_qte[True]` | passed | `cic=True, q=0.5, hit=0.9465, 1 - hit=0.0535, ratio=0.030738304` | 2000 | `qte.changes_in_changes=2000` | 8.2393 |  |
| `test_qte.py::test_qte[True]` | passed | `cic=True, q=0.9, hit=0.944, 1 - hit=0.056, ratio=0.0368696068` | 2000 | `qte.changes_in_changes=2000` | 8.2393 |  |
| `test_qte.py::test_qte[True]` | passed | `band, band=0.9445` | 2000 | `qte.changes_in_changes=2000` | 8.2393 |  |
| `test_rate.py::test_constant` | passed | `Qini AUC bias, auc.mean()=0.000328540448` | 2000 | `uplift.qini=2000, uplift.rate=4000` | 18.9523 |  |
| `test_rate.py::test_constant` | passed | `coverage, bias, width, coverage=0.947, v.mean()=0.000333972722, np.mean(high - low)=0.15877471` | 2000 | `uplift.qini=2000, uplift.rate=4000` | 18.9523 |  |
| `test_rate.py::test_constant` | passed | `coverage, bias, width, coverage=0.9505, v.mean()=0.0001125786, np.mean(high - low)=0.0457011108` | 2000 | `uplift.qini=2000, uplift.rate=4000` | 18.9523 |  |
| `test_rdd.py::test_bandwidth_coverage[auto-linear]` | passed | `h=auto, shape=linear, runs=2000, coverage=0.9465, size=0.0535, bias=0.0115819156` | 2000 | `rdd.sharp=2000` | 11.2423 |  |
| `test_rdd.py::test_bandwidth_coverage[auto-quadratic]` | passed | `h=auto, shape=quadratic, runs=2000, coverage=0.945, size=0.055, bias=0.0264848833` | 2000 | `rdd.sharp=2000` | 11.525 |  |
| `test_rdd.py::test_bandwidth_coverage[auto-sine]` | passed | `h=auto, shape=sine, runs=2000, coverage=0.946, size=0.054, bias=0.0665423638` | 2000 | `rdd.sharp=2000` | 10.9465 |  |
| `test_rdd.py::test_bandwidth_coverage[cer-linear]` | passed | `h=cer, shape=linear, runs=2000, coverage=0.9485, size=0.0515, bias=0.00452736455` | 2000 | `rdd.sharp=2000` | 10.9353 |  |
| `test_rdd.py::test_bandwidth_coverage[cer-quadratic]` | passed | `h=cer, shape=quadratic, runs=2000, coverage=0.944, size=0.056, bias=0.0070077907` | 2000 | `rdd.sharp=2000` | 10.6161 |  |
| `test_rdd.py::test_bandwidth_coverage[cer-sine]` | passed | `h=cer, shape=sine, runs=2000, coverage=0.943, size=0.057, bias=0.0185580664` | 2000 | `rdd.sharp=2000` | 10.5317 |  |
| `test_rdd_extensions.py::test_threshold_inference[weak]` | passed | `scenario=weak, runs=2000, coverage=0.951, size=0.049, unbounded=1521` | 2000 | `rdd.fuzzy=2000, rdd.sharp=2000` | 9.387 |  |
| `test_rdd_extensions.py::test_threshold_inference[kink]` | passed | `scenario=kink, runs=2000, coverage=0.943, size=0.057, unbounded=0` | 2000 | — | 7.2883 |  |
| `test_low_rank.py::test_low_rank[trop]` | passed | `name=trop, runs=2000, bias=0.0115543107, hits / runs if name == 'factor' else None=None` | 2000 | — | 312.4385 |  |
| `test_synth.py::test_refits[trop]` | passed | `name=trop, runs=2000, hits.mean(0)=[0.95], rejects.mean(0)=[0.05], bias=[0.0105455039]` | 2000 | — | 137.8882 | Pooled AR(0) and AR(0.7), alternating draws |
| `test_rdd_extensions.py::test_threshold_inference[window]` | passed | `scenario=window, runs=2000, coverage=0.96, size=0.0385, unbounded=0` | 2000 | `rdd.local_randomization=2000` | 1.41 |  |
| `test_rdd_extensions.py::test_strong_fuzzy` | passed | `runs=2000, coverage=0.951, size=0.049, bias / se=-0.00325877338` | 2000 | `rdd.fuzzy=2000, rdd.sharp=2000` | 9.6474 |  |
| `test_refute.py::test_false_alarm[60]` | passed | `failures=38, n=2000` | 2000 | `refute.run=2000, series.its=6660` | 27.9792 |  |
| `test_refute.py::test_false_alarm[120]` | passed | `failures=39, n=2000` | 2000 | `refute.run=2000, series.its=7164` | 30.8115 |  |
| `test_regression_coverage.py::test_regression_coverage` | passed | `c=[0.9485, 0.947, 0.9505, 0.9535, 0.9505], np.mean(errors, axis=0)=[-0.037495521, -0.0204068092, -0.0316083416, -0.0205099965, -0.0211916965]` | 2000 | `did.etwfe=2000, did.interaction_weighted=2000, did.lp=2000, did.stacked=2000, did.twfe=2000` | 80.1115 |  |
| `test_sc_placebo.py::test_sc_null` | passed | `runs, size, standardized bias, runs=2000, rejected / runs=0.0395, bias=0.00357217008` | 2000 | `synth.sc=2000` | 11.222 |  |
| `test_sdid_null.py::test_sdid_null` | passed | `covered / runs=0.944, runs, size, standardized bias, runs=2000, rejected / runs=0.056, bias=0.00706107798` | 2000 | `synth.sdid=2000` | 20.0448 |  |
| `test_sdid_null.py::test_few_resampled_units[20-5]` | passed | `bootstrap, treated=20, donors=5, runs=2000, coverage=0.9365, bias / se=0.0355429036` | 2000 | `synth.sdid=2000` | 50.9112 |  |
| `test_sdid_null.py::test_few_resampled_units[5-10]` | passed | `bootstrap, treated=5, donors=10, runs=2000, coverage=0.98, bias / se=-0.0178249189` | 2000 | `synth.sdid=2000` | 47.5879 |  |
| `test_segments.py::test_homogeneous` | passed | `RUNS=2000, GATES size, coverage, segment FWER before and after Q, raw and shrunk MSE, gate / RUNS=0.0035, covered / RUNS=0.998, family / RUNS=0.052, special / RUNS=0.022, raw / (20 * RUNS)=0.0202631653, shrunk / (20 * RUNS)=0.00183483457` | 2000 | `uplift.gates=2000, uplift.segments=2000` | 7.9946 |  |
| `test_segments.py::test_rare_binary` | passed | `RUNS=2000, binary GATES size, FWER before and after Q, raw and shrunk MSE, gate / RUNS=0.0005, family / RUNS=0.0015, special / RUNS=0, raw / (20 * RUNS)=0.000388055, shrunk / (20 * RUNS)=4.14788099e-05` | 2000 | `uplift.gates=2000, uplift.segments=2000` | 6.9251 |  |
| `test_segments.py::test_small_groups` | passed | `RUNS=2000, small GATES, family, special, MSE, gate=0, family=99, special=42, raw / (20 * RUNS)=0.398718952, shrunk / (20 * RUNS)=0.0445284458` | 2000 | `uplift.gates=2000, uplift.segments=2000` | 5.5307 | Segment family errors and shrinkage only, no posterior CI claim |
| `test_segments.py::test_segment_intervals` | passed | `RUNS=2000, Welch and pooled, coverage=[0.949775, 0.946325], 1 - coverage=[0.050225, 0.053675], bias / se=[0.00267219866, 0.00269843723]` | 2000 | `uplift.segments=4000` | 5.2407 |  |
| `test_sens.py::test_hidden` | passed | `len(results)=2000, ordinary=0, bounded=0.974, bias=0.499915015` | 2000 | `obs.dml_plr=2000, sens.dml_ovb=2000` | 7.8202 | Hidden confounding, ordinary interval misses |
| `test_sens.py::test_null_diagnostics` | passed | `runs=2000, null rejection ovb evalue rosenbaum tipping, rates=[0.049, 0.0555, 0.0525, 0.045]` | 2000 | `sens.evalue=2000, sens.ovb=2000, sens.rosenbaum=2000, sens.tipping_point=2000` | 0.5037 |  |
| `test_sequential.py::test_monitoring` | passed | `mean ratio cuped, hits=[30, 30, 39], runs=2000` | 2000 | `experiment.cuped=2002, experiment.mean=2002, experiment.ratio=2002, experiment.sequential=6006` | 20.2792 | Public first look on every path, subsequent looks use the interval kernel |
| `test_series_coverage.py::test_series_null[its]` | passed | `name=its, runs=2000, coverage=0.956, size=0.044, bias=0.0246037572, warnings=0.0485` | 2000 | `series.its=2000` | 12.5718 |  |
| `test_series_coverage.py::test_series_null[structural]` | passed | `name=structural, runs=2000, coverage=0.953, size=0.047, bias=0.011868356, warnings=0.0485` | 2000 | `series.structural=2000` | 44.029 |  |
| `test_series_coverage.py::test_series_null[counterfactual]` | passed | `name=counterfactual, runs=2000, coverage=0.955, size=0.045, bias=0.0077082935, warnings=0.0455` | 2000 | `series.counterfactual=2000` | 4.3055 |  |
| `test_series_coverage.py::test_mixed_controls[its]` | passed | `name=its, runs=2000, detections=2000, false_alarms=102` | 2000 | `series.its=2000` | 15.986 |  |
| `test_iv_dml.py::test_iv_dml[True]` | passed | `method.__name__=dml_iivm, runs=2000, coverage bias/SE size, cov=0.95, bias / se=-0.0175440365, 1 - cov=0.05` | 2000 | `iv.dml_iivm=2000` | 288.0162 |  |
| `test_backtest.py::test_sim_panel` | passed | `len(direct) // 3=2000, b.size=0.0495, b.power=0.0=0.0495, 0.05=0.17, 0.5=1, b.mde=0.5, b.coverage=0.9505` | 2000 | `design.backtest=1, synth.sdid=12000` | 129.4575 | One panel, scheduled placebo windows per effect |
| `test_series_coverage.py::test_mixed_controls[structural]` | passed | `name=structural, runs=2000, detections=2000, false_alarms=0` | 2000 | `series.structural=2000` | 102.6595 |  |
| `test_series_coverage.py::test_mixed_controls[counterfactual]` | passed | `name=counterfactual, runs=2000, detections=2000, false_alarms=115` | 2000 | `series.counterfactual=2000` | 5.8431 |  |
| `test_series_coverage.py::test_short_its_control` | passed | `short ITS, runs=2000, warnings=76` | 2000 | `series.its=2000` | 6.8692 |  |
| `test_series_coverage.py::test_short_structural_control` | passed | `short structural, runs=2000, warnings=96` | 2000 | `series.structural=2000` | 20.4425 |  |
| `test_series_coverage.py::test_short_prediction[fixed]` | passed | `level=fixed, runs=2000, warnings=101, rejections=108, misses=108` | 2000 | `series.structural=2000` | 5.0063 |  |
| `test_series_coverage.py::test_short_prediction[local]` | passed | `level=local, runs=2000, warnings=96, rejections=97, misses=97` | 2000 | `series.structural=2000` | 21.376 |  |
| `test_series_coverage.py::test_short_autocorrelated_its[40-20-0.0]` | passed | `its, pre=40, post=20, rho=0, runs=2000, coverage=0.963, bias / se=0.0227689681` | 2000 | `series.its=2000` | 4.6041 |  |
| `test_series_coverage.py::test_short_autocorrelated_its[80-40-0.5]` | passed | `its, pre=80, post=40, rho=0.5, runs=2000, coverage=0.943, bias / se=0.0131588579` | 2000 | `series.its=2000` | 4.1926 |  |
| `test_sharp.py::test_sharp_null` | passed | `runs=2000, coverage=0.952, size=0.048, bias=0.0138608934` | 2000 | `rdd.sharp=2000` | 4.906 |  |
| `test_sharp.py::test_cluster_threshold[60]` | passed | `right=60, runs=2000, coverage=0.9585, size=0.0415, value / se=-0.0133132383` | 2000 | `rdd.sharp=2000` | 15.0578 |  |
| `test_sharp.py::test_cluster_threshold[24]` | passed | `right=24, runs=2000, coverage=0.951, size=0.049, value / se=-0.00634134031` | 2000 | `rdd.sharp=2000` | 14.8028 |  |
| `test_shift_share.py::test_shift_share` | passed | `regional, shock SE, regional coverage, AR, Wald, bias, np.mean(regional)=0.0844653683, np.mean(shock)=0.267564484, naive=0.483, np.mean(covered)=0.95, np.mean(wald)=0.951, np.mean(estimates) - 2=0.00122045382` | 2000 | — | 3.7965 |  |
| `test_sim.py::test_replay[trial]` | passed | — | — | — | 0.0039 |  |
| `test_sim.py::test_replay[panel]` | passed | — | — | — | 0.0052 |  |
| `test_sim.py::test_replay[series]` | passed | — | — | — | 0.0028 |  |
| `test_sim.py::test_replay[cross_section]` | passed | — | — | — | 0.0019 |  |
| `test_sim.py::test_replay[threshold]` | passed | — | — | — | 0.0018 |  |
| `test_sim.py::test_replay[market]` | passed | — | — | — | 0.0026 |  |
| `test_sim.py::test_targets` | passed | — | 2000 | — | 10.7003 |  |
| `test_sim.py::test_gaussian_series` | passed | `runs=2000, coverage=0.955, report.size=0.045, report.bias=-0.00043775764` | 2000 | `sim.coverage=1` | 2.13 |  |
| `test_synth_factors.py::test_shared_factors` | passed | `x.mean(0)=[-0.00502420754, 0.00342711136, 0.00894805617, -0.00537704543, -0.00366208553, 0.00116238785, -0.00206502058, -0.00125886556, -0.00244430707], np.sqrt((x * x).mean(0))=[0.255549707, 0.248163669, 0.233397836, 0.204114659, 0.200338486, 0.20684185, 0.226361659, 0.226743792, 0.231551199]` | 2000 | `synth.augmented=16000, synth.multi_outcome=16000, synth.penalized=16000, synth.sc=6000, synth.staggered=14000` | 234.2011 |  |
| `test_select.py::test_selection` | passed | `heterogeneous, heterogeneous=True, wins=99, n=100` | 2000 | `uplift.learner=6300` | 163.8361 |  |
| `test_select.py::test_selection` | passed | `heterogeneous, heterogeneous=False, wins=1896, n=2000` | 2000 | `uplift.learner=6300` | 163.8361 |  |
| `test_staggered_random.py::test_random_rollout` | passed | `runs=2000, hit=0.947, size=0.053, bias=-0.00103193363, se=0.0612260567, other=0.0692569331` | 2000 | `did.att_gt=2000, did.staggered_random=2000` | 47.535 |  |
| `test_staggered_random.py::test_short_waves[8]` | passed | `runs=2000, hit=0.9385, bias=-0.00538762961, se=0.29334456` | 2000 | `did.staggered_random=2000` | 3.7873 |  |
| `test_staggered_random.py::test_short_waves[16]` | passed | `runs=2000, hit=0.941, bias=-0.00160335791, se=0.189779841` | 2000 | `did.staggered_random=2000` | 4.1733 |  |
| `test_stress.py::test_stress[t3]` | passed | `case=t3, runs=2000, len(y)=2000, coverage=0.943, size=0.057, bias / se=0.00390799613, unbounded=0` | 2000 | `experiment.mean=2000` | 10.1994 |  |
| `test_stress.py::test_stress[allocation_1_to_19]` | passed | `case=allocation_1_to_19, runs=2000, len(y)=2000, coverage=0.954, size=0.046, bias / se=-0.0136045589, unbounded=0` | 2000 | `experiment.mean=2000` | 9.9418 |  |
| `test_stress.py::test_stress[binary_p005]` | passed | `case=binary_p005, runs=2000, len(y)=10000, coverage=0.952, size=0.048, bias / se=-0.0370412836, unbounded=0` | 2000 | `experiment.mean=2000` | 32.419 |  |
| `test_stress.py::test_stress[ar095]` | passed | `case=ar095, runs=2000, len(y)=1200, coverage=0.955, size=0.045, bias / se=-0.00534595275, unbounded=0` | 2000 | `experiment.cluster=2000` | 8.1385 |  |
| `test_stress.py::test_stress[four_clusters]` | passed | `case=four_clusters, runs=2000, len(y)=48, coverage=1, size=0, bias / se=0.00502425094, unbounded=1` | 2000 | `experiment.cluster=2000` | 3.9432 | No resolution at 5%, unbounded exact intervals |
| `test_stress.py::test_wild_unequal` | passed | `wild only, runs=2000, old_cov=0.925, old_size=0.075, bias / se=0.0124090773` | 2000 | `experiment.cluster=2000` | 21.4772 | Eight unequal clusters, fixed assignment. **FAIL calibration** for Webb alone. Webb + exact uses conservative bounds. |
| `test_stress.py::test_wild_unequal` | passed | `wild + exact, runs=2000, coverage=0.987, size=0.013, bias / se=0.0124090773, warnings=2000` | 2000 | `experiment.cluster=2000` | 21.4772 | Eight unequal clusters, fixed assignment. **FAIL calibration** for Webb alone. Webb + exact uses conservative bounds. |
| `test_switchback.py::test_switchback_effect[regression-20]` | passed | `blocks=20, method=regression, cov=0.9455, size=0.0525, bias=0.000990399226` | 2000 | `switchback.design=2000, switchback.effect=4000` | 10.3055 |  |
| `test_switchback.py::test_switchback_effect[regression-200]` | passed | `blocks=200, method=regression, cov=0.956, size=0.044, bias=0.00618304583` | 2000 | `switchback.design=2000, switchback.effect=4000` | 10.6957 |  |
| `test_switchback.py::test_switchback_effect[ht-20]` | passed | `blocks=20, method=ht, cov=0.9475, size=0.047, bias=0.0284501128` | 2000 | `switchback.design=2000, switchback.effect=4000` | 10.8169 |  |
| `test_switchback.py::test_switchback_effect[ht-200]` | passed | `blocks=200, method=ht, cov=0.952, size=0.0445, bias=0.0169694197` | 2000 | `switchback.design=2000, switchback.effect=4000` | 10.972 |  |
| `test_switchback_design.py::test_switchback_power` | passed | `runs=2000, plan.mde=0.162025773, empirical=0.159860098, 1 - size=0.9485, size=0.0515, power=0.8035, errors.mean() / se=-0.00468550864` | 2000 | `switchback.design=1` | 4.5294 |  |
| `test_switchback_randomization.py::test_switchback_randomization[random]` | passed | `assignment=random, runs=2000, rates=[0.055, 0.046, 0, 0.6425]` | 2000 | `switchback.design=2000` | 13.6993 |  |
| `test_switchback_randomization.py::test_switchback_randomization[balanced]` | passed | `assignment=balanced, runs=2000, rates=[0.052, 0.048, 0, 0.6765]` | 2000 | `switchback.design=2000` | 14.779 |  |
| `test_switchback_randomization.py::test_single_market_size[random]` | passed | `assignment=random, single, runs=2000, rates=[0.0255, 0.0865]` | 2000 | `switchback.design=2000` | 5.16 |  |
| `test_switchback_randomization.py::test_single_market_power[random]` | **FAIL (expected)** `T7.3: one market with 12 blocks cannot meet the 50% carryover power target` | `power=0.0865` | 2000 | — | 0.0512 |  |
| `test_switchback_randomization.py::test_single_market_size[balanced]` | passed | `assignment=balanced, single, runs=2000, rates=[0, 0]` | 2000 | `switchback.design=2000` | 5.215 |  |
| `test_switchback_randomization.py::test_single_market_power[balanced]` | **FAIL (expected)** `T7.3: one market with 12 blocks cannot meet the 50% carryover power target` | `power=0` | 2000 | — | 0.0353 |  |
| `test_series_coverage.py::test_short_prediction[trend]` | passed | `level=trend, runs=2000, warnings=78, rejections=75, misses=75` | 2000 | `series.structural=2000` | 172.4945 |  |
| `test_synth.py::test_refits[augmented]` | passed | `name=augmented, runs=2000, hits.mean(0)=[0.9435], rejects.mean(0)=[0.0565], bias=[0.0326832988]` | 2000 | `synth.augmented=42000` | 162.0909 | Pooled AR(0) and AR(0.7), alternating draws |
| `test_switchback_randomization.py::test_gaussian_power_ceiling` | passed | — | — | `switchback.design=1` | 0.0013 |  |
| `test_synth.py::test_seasonal_placebo[1]` | passed | `treated=1, runs=2000, hits / runs=0.975, rejects / runs=0.025, bias=0.0247524781` | 2000 | `synth.sdid=2000` | 63.3829 | Pooled factorial grid, eight cells cycled in order |
| `test_synth.py::test_seasonal_placebo[5]` | passed | `treated=5, runs=2000, hits / runs=0.9615, rejects / runs=0.0385, bias=0.0196517464` | 2000 | `synth.sdid=2000` | 49.6586 | Pooled factorial grid, eight cells cycled in order |
| `test_synth.py::test_refits[multi_outcome]` | passed | `name=multi_outcome, runs=2000, hits.mean(0)=[0.948, 0.943], rejects.mean(0)=[0.052, 0.057], bias=[0.00825867847, 0.0579456711]` | 2000 | `synth.multi_outcome=42000` | 66.5666 | Pooled AR(0) and AR(0.7), alternating draws |
| `test_synth.py::test_refits[robust]` | passed | `name=robust, runs=2000, hits.mean(0)=[0.948], rejects.mean(0)=[0.052], bias=[0.00843598534]` | 2000 | `synth.robust=42000` | 14.1324 | Pooled AR(0) and AR(0.7), alternating draws |
| `test_synth.py::test_many_refitted_targets` | passed | `robust, treated=15, donors=45, runs=2000, coverage=0.95, bias=0.0277706868` | 2000 | `synth.robust=92000` | 63.1688 |  |
| `test_synth_inference.py::test_split_ar` | passed | `runs=2000, coverage=1, np.mean(point) - 2=-0.0131887695, np.mean(hi - lo)=19.5651237` | 2000 | `synth.sc=2000` | 5.9585 | Conservative time split, inspect interval width |
| `test_twfe_known_variance.py::test_known_variance_twfe` | passed | `runs=2000, coverage=0.95, errors.mean()=0.0433355933` | 2000 | — | 0.1552 |  |
| `test_uplift.py::test_accuracy[learner]` | passed | `runs=2000, wins, wins=1997, MSE T R, fit.__name__=learner, np.mean(losses, axis=0)=[0.0577805107, 0.0154738243, 0.0169984711]` | 2000 | `uplift.learner=6000` | 94.1182 |  |
| `test_uplift.py::test_accuracy[forest]` | passed | `runs=100, wins, wins=95, MSE T R, fit.__name__=forest, np.mean(losses, axis=0)=[0.0594756395, 0.0152615161, 0.0310955915]` | 100 | `uplift.learner=200` | 16.2629 |  |
| `test_uplift.py::test_interval[learner]` | passed | `runs=2000, cov=0.9535, 1 - cov=0.0465, bias / se=-0.0441762012` | 2000 | `uplift.learner=2000` | 44.8636 |  |
| `test_uplift.py::test_interval[forest]` | passed | `runs=2000, cov=0.9535, 1 - cov=0.0465, bias / se=-0.0441762012` | 2000 | — | 137.1649 |  |
| `test_uplift.py::test_interval[tree]` | passed | `runs=2000, cov=0.9535, 1 - cov=0.0465, bias / se=-0.0441762012` | 2000 | `bridge.causalml.tree=2000` | 49.5596 |  |
| `test_variance.py::test_variance[cuped]` | passed | `method=cuped, runs=2000, coverage=0.946, size=0.054, bias / se=-0.00768658844, se=0.146711199, np.mean(baseline) if baseline else ''=` | 2000 | `experiment.cuped=2000` | 8.6705 |  |
| `test_variance.py::test_variance[cupac]` | passed | `method=cupac, runs=2000, coverage=0.9535, size=0.0465, bias / se=-0.021489165, se=0.0916539556, np.mean(baseline) if baseline else ''=0.146711199` | 2000 | `experiment.cupac=2000, experiment.cuped=2000` | 18.1928 |  |
| `test_variance.py::test_variance[stratified]` | passed | `method=stratified, runs=2000, coverage=0.9495, size=0.0505, bias / se=0.0124249327, se=0.163510671, np.mean(baseline) if baseline else ''=` | 2000 | `experiment.stratified=2000` | 9.912 |  |
| `test_variance.py::test_variance[cuped_ratio]` | passed | `method=cuped_ratio, runs=2000, coverage=0.952, size=0.048, bias / se=0.0199432964, se=0.178016573, np.mean(baseline) if baseline else ''=` | 2000 | `experiment.cuped=2000` | 9.571 |  |
| `test_variance.py::test_variance[stratified_ratio]` | passed | `method=stratified_ratio, runs=2000, coverage=0.9625, size=0.0375, bias / se=0.0274583512, se=0.180582771, np.mean(baseline) if baseline else ''=` | 2000 | `experiment.stratified=2000` | 10.6665 |  |
| `test_wild.py::test_few_clusters` | passed | `normal=325, reference_runs=2000, wild=116, RUNS=2000` | 2000 | — | 0.4572 |  |
| `test_wild.py::test_joint` | passed | `covered=1909, RUNS=2000` | 2000 | — | 2.7241 |  |
