# Simulation results

2026-12-30 UTC · **Partial run** · PRODLIFT_RUNS=300 · Python 3.13.15, prodlift 0.1.0.dev0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, econml absent, causalml absent, stochtree absent, causalpy absent, pyfixest absent, causal-learn absent, linearmodels 7.1, statsmodels 0.15.0.

Refresh with `make coverage`, then run `make evidence` to render the saved results.
See `tools/evidence/coverage.json` for the recorded values and full test IDs.
Each status applies to the entire test. A dash means no numeric diagnostic was recorded.
Skipped checks provide no evidence.

The run setting is a default. Some checks use fixed sample counts or test identities.
For switchback randomization, rates give effect, carryover and anticipation null
rejections followed by carryover power. Single-market rates give size and power.

| Scenario | Outcome | Measurements |
| --- | --- | --- |
| `test_switchback_randomization.py::test_switchback_randomization[random]` | passed | `assignment=random, runs=300, rates=[0.0266666667, 0.0333333333, 0, 0.646666667]` |
| `test_switchback_randomization.py::test_switchback_randomization[balanced]` | passed | `assignment=balanced, runs=300, rates=[0.05, 0.0433333333, 0, 0.66]` |
| `test_switchback_randomization.py::test_single_market_size[random]` | passed | `assignment=random, single, runs=300, rates=[0.00333333333, 0.0766666667]` |
| `test_switchback_randomization.py::test_single_market_power[random]` | **FAIL (expected)** `T7.3: one market with 12 blocks cannot meet the 50% carryover power target` | `power=0.0766666667` |
| `test_switchback_randomization.py::test_single_market_size[balanced]` | passed | `assignment=balanced, single, runs=300, rates=[0, 0]` |
| `test_switchback_randomization.py::test_single_market_power[balanced]` | **FAIL (expected)** `T7.3: one market with 12 blocks cannot meet the 50% carryover power target` | `power=0` |
| `test_sim.py::test_replay[trial]` | passed | — |
| `test_sim.py::test_replay[panel]` | passed | — |
| `test_sim.py::test_replay[series]` | passed | — |
| `test_sim.py::test_replay[cross_section]` | passed | — |
| `test_sim.py::test_replay[threshold]` | passed | — |
| `test_sim.py::test_replay[market]` | passed | — |
| `test_sim.py::test_targets` | passed | — |
| `test_sim.py::test_gaussian_series` | passed | `runs=300, coverage=0.96, report.size=0.04, report.bias=0.00194485111` |
| `test_decide.py::test_net_interval` | passed | `runs=300, hits / runs=0.813333333` |
| `test_decide.py::test_boundary_actions` | passed | `code=ship, runs=300, actions.count(code) / runs=0.09` |
| `test_decide.py::test_boundary_actions` | passed | `code=stop, runs=300, actions.count(code) / runs=0.0833333333` |
| `test_other_bridges.py::test_shuffled` | **SKIP** `Skipped: could not import 'causallearn': No module named 'causallearn'` | — |
| `test_other_bridges.py::test_ols` | **SKIP** `Skipped: could not import 'pyfixest': No module named 'pyfixest'` | — |
| `test_match.py::test_three_features` | passed | `runs=300, bias=-0.00228225856, se=0.083183921, size=0.0566666667, 1 - size=0.943333333, raw_bias=0.213788352` |
| `test_mmm.py::test_transport` | passed | `hits=293, runs=300, hits / runs=0.976666667, size=0.0233333333, bias=0.0640313487` |
| `test_staggered_random.py::test_random_rollout` | passed | `runs=300, hit=0.93, size=0.07, bias=-0.00204017952, se=0.0594192652, other=0.069101577` |
| `test_did.py::test_did[single]` | passed | `did.att_gt · hit=0.956666667, reject=0.0433333333, error=0.00152797007, se=0.152561148, bias=0.01001546` |
| `test_did.py::test_did[single]` | passed | `did.continuous · hit=0.956666667, reject=0.0433333333, error=0.00525229546, se=0.192199133, bias=0.0273273629` |
| `test_did.py::test_did[single]` | passed | `did.etwfe · hit=0.933333333, reject=0.0666666667, error=-0.0039649159, se=0.118800437, bias=-0.0333745903` |
| `test_did.py::test_did[single]` | passed | `did.imputation · hit=0.933333333, reject=0.0666666667, error=-0.0039649159, se=0.118181361, bias=-0.0335494181` |
| `test_did.py::test_did[single]` | passed | `did.interaction_weighted · hit=0.956666667, reject=0.0433333333, error=0.00152797007, se=0.153413967, bias=0.00995978463` |
| `test_did.py::test_did[single]` | passed | `did.lp · hit=0.953333333, reject=0.0466666667, error=0.00222504376, se=0.167462196, bias=0.0132868421` |
| `test_did.py::test_did[single]` | passed | `did.stacked · hit=0.943333333, reject=0.0566666667, error=-0.00326784222, se=0.136477489, bias=-0.0239441848` |
| `test_did.py::test_did[single]` | passed | `did.switchers · hit=0.956666667, reject=0.0433333333, error=0.00525229546, se=0.192600803, bias=0.0272703715` |
| `test_did.py::test_did[single]` | passed | `did.triple · hit=0.923333333, reject=0.0766666667, error=-0.0453867951, se=0.386157336, bias=-0.117534463` |
| `test_did.py::test_did[single]` | passed | `did.twfe · hit=0.933333333, reject=0.0666666667, error=-0.0039649159, se=0.118676016, bias=-0.0334095803` |
| `test_did.py::test_did[single]` | passed | `did.two_by_two · hit=0.956666667, reject=0.0433333333, error=0.00525229546, se=0.192199133, bias=0.0273273629` |
| `test_uplift.py::test_interval[learner]` | passed | `runs=300, cov=0.96, 1 - cov=0.04, bias / se=0.0782241948` |
| `test_uplift.py::test_interval[forest]` | **SKIP** `Skipped: requires forest extra` | — |
| `test_uplift.py::test_interval[tree]` | **SKIP** `Skipped: requires causalml` | — |
| `test_uplift.py::test_interval[bcf]` | **SKIP** `Skipped: requires stochtree` | — |
