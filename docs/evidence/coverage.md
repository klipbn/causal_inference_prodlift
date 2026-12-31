# Simulation results

2026-12-30 UTC · Full suite · PRODLIFT_RUNS=2000 · Python 3.13.15, prodlift 0.1.0.dev0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, econml absent, causalml absent, stochtree absent, causalpy absent, pyfixest absent, causal-learn absent, linearmodels 7.1, statsmodels 0.15.0.

Refresh with `make coverage EVIDENCE_DIR=tools/evidence`, then run `make evidence` to render the saved results.
See `tools/evidence/coverage.json` for the recorded values and full test IDs.
Each status applies to the entire test. A dash means no numeric diagnostic was recorded.
Skipped checks provide no evidence.

The run setting is a default. Some checks use fixed sample counts or test identities.
For switchback randomization, rates give effect, carryover and anticipation null
rejections followed by carryover power. Single-market rates give size and power.

| Scenario | Outcome | Measurements |
| --- | --- | --- |
| `tests/sim/test_coverage.py::test_calibration` | passed | `n=2000, good=bias=-0.00211504419, rmse=0.0902745549, coverage=0.947, size=0.053, power=None, width=0.350445407, failures=0, mean_se=0.0893993384, runs=2000, bad=bias=-0.00211504419, rmse=0.0902745549, coverage=0.7995, size=0.2005, power=None, width=0.233630271, failures=0, mean_se=0.0595995589, runs=2000` |
| `tests/sim/test_coverage.py::test_parallel` | passed | — |
| `tests/sim/test_coverage.py::test_failures` | passed | — |
| `tests/sim/test_coverage.py::test_seed_streams` | passed | — |
| `test_aggregates.py::test_merged_mean` | passed | `runs=2000, coverage=0.9505, 1 - coverage=0.0495, bias=-0.0116967999` |
| `test_aipw.py::test_robustness[False-True-aipw]` | passed | `method=aipw, bad_y=False, bad_p=True, cov=0.947, 1 - cov=0.053, bias / se=-0.0552892328` |
| `test_aipw.py::test_robustness[False-True-tmle]` | passed | `method=tmle, bad_y=False, bad_p=True, cov=0.947, 1 - cov=0.053, bias / se=-0.0552901049` |
| `test_aipw.py::test_robustness[True-False-aipw]` | passed | `method=aipw, bad_y=True, bad_p=False, cov=0.9545, 1 - cov=0.0455, bias / se=-0.0587586796` |
| `test_aipw.py::test_robustness[True-False-tmle]` | passed | `method=tmle, bad_y=True, bad_p=False, cov=0.954, 1 - cov=0.046, bias / se=-0.0569392847` |
| `test_aipw.py::test_robustness[True-True-aipw]` | passed | `method=aipw, bad_y=True, bad_p=True, cov=0.6575, 1 - cov=0.3425, bias / se=1.56749642` |
| `test_aipw.py::test_robustness[True-True-tmle]` | passed | `method=tmle, bad_y=True, bad_p=True, cov=0.6575, 1 - cov=0.3425, bias / se=1.56749642` |
| `test_backtest.py::test_control_selection` | passed | `hits / 800=[0.515, 0.26, 0.0525]` |
| `test_backtest.py::test_sim_panel` | passed | `b.size=0.0495, b.power=0.0=0.0495, 0.05=0.17, 0.5=1, b.mde=0.5, b.coverage=0.9505` |
| `test_balance.py::test_balance_inference[ATT-entropy_balance]` | passed | `name=entropy_balance, target=ATT, runs=2000, coverage=0.9515, size=0.0485, bias / se=0.0379028636` |
| `test_balance.py::test_balance_inference[ATT-cbps]` | passed | `name=cbps, target=ATT, runs=2000, coverage=0.9515, size=0.0485, bias / se=0.0379028636` |
| `test_balance.py::test_balance_inference[ATE-entropy_balance]` | passed | `name=entropy_balance, target=ATE, runs=2000, coverage=0.9545, size=0.0455, bias / se=0.0175229201` |
| `test_balance.py::test_balance_inference[ATE-cbps]` | passed | `name=cbps, target=ATE, runs=2000, coverage=0.9555, size=0.0445, bias / se=0.0186139819` |
| `test_balance.py::test_balance_inference[ATO-entropy_balance]` | passed | `name=entropy_balance, target=ATO, runs=2000, coverage=0.9545, size=0.0455, bias / se=0.0164567737` |
| `test_balance.py::test_balance_inference[ATO-cbps]` | passed | `name=cbps, target=ATO, runs=2000, coverage=0.9545, size=0.0455, bias / se=0.0164567737` |
| `test_bridge.py::test_predictive` | **SKIP** `Skipped: requires bayes extra` | — |
| `test_budget.py::test_budget_inference[budget_split]` | passed | `method=budget_split, runs=2000, cov=0.9565, size=0.0435, bias / se=-0.0434978604` |
| `test_budget.py::test_budget_inference[holdout]` | passed | `method=holdout, runs=2000, cov=0.9495, size=0.0505, bias / se=0.0154630606` |
| `test_budget.py::test_budget_inference[cannibalization]` | passed | `method=cannibalization, runs=2000, cov=0.9555, size=0.0445, bias / se=0.0261723358` |
| `test_budget.py::test_market_lift` | passed | `market +10%, runs=2000, truth=0.0176589194, lift_mean=0.017607302, cov=0.9455, bias / se=-0.0322550597` |
| `test_contract_ratio.py::test_denominator_weighted_ratio` | passed | — |
| `test_dag.py::test_family_error` | passed | `runs=2000, errors / runs=0.054, hits / runs=1` |
| `test_decide.py::test_net_interval` | passed | `runs=2000, hits / runs=0.7885` |
| `test_decide.py::test_boundary_actions` | passed | `code=ship, runs=2000, actions.count(code) / runs=0.093` |
| `test_decide.py::test_boundary_actions` | passed | `code=stop, runs=2000, actions.count(code) / runs=0.114` |
| `test_delayed_panel.py::test_delayed_panel` | passed | `runs=2000, raw=2.9766375, est=3.97364258, se=0.612935187, coverage=0.956` |
| `test_density.py::test_density_size_power` | passed | `runs=2000, size=0.0505, power=1` |
| `test_density.py::test_placebo_size_power` | passed | `placebo, runs=2000, size=0.049, power=1` |
| `test_design.py::test_power` | passed | `distribution=normal, n=1570, len(hits)=20000, np.mean(hits)=0.80115` |
| `test_design.py::test_power` | passed | `distribution=t, n=1571, len(hits)=20000, np.mean(hits)=0.79635` |
| `test_design.py::test_diagnostics` | passed | `runs=2000, size=0.055, detection=0.9815, aa_size=0.0502966667` |
| `test_did.py::test_did[single]` | passed | `did.att_gt · hit=0.948, reject=0.052, error=-0.00118571438, se=0.152062413, bias=-0.00779755074` |
| `test_did.py::test_did[single]` | passed | `did.continuous · hit=0.9515, reject=0.0485, error=-0.00115166709, se=0.192245121, bias=-0.00599061801` |
| `test_did.py::test_did[single]` | passed | `did.etwfe · hit=0.949, reject=0.051, error=-0.000563151895, se=0.118395097, bias=-0.00475654744` |
| `test_did.py::test_did[single]` | passed | `did.imputation · hit=0.9475, reject=0.0525, error=-0.000563151895, se=0.117778134, bias=-0.0047814639` |
| `test_did.py::test_did[single]` | passed | `did.interaction_weighted · hit=0.948, reject=0.052, error=-0.00118571438, se=0.152912444, bias=-0.00775420461` |
| `test_did.py::test_did[single]` | passed | `did.lp · hit=0.9535, reject=0.0465, error=-0.00208572127, se=0.167125662, bias=-0.0124799582` |
| `test_did.py::test_did[single]` | passed | `did.stacked · hit=0.9485, reject=0.0515, error=-0.00146315879, se=0.136360061, bias=-0.0107301124` |
| `test_did.py::test_did[single]` | passed | `did.switchers · hit=0.9515, reject=0.0485, error=-0.00115166709, se=0.192646888, bias=-0.00597812453` |
| `test_did.py::test_did[single]` | passed | `did.triple · hit=0.9395, reject=0.0605, error=-0.00344509894, se=0.386414541, bias=-0.00891555201` |
| `test_did.py::test_did[single]` | passed | `did.twfe · hit=0.949, reject=0.051, error=-0.000563151895, se=0.118271101, bias=-0.00476153421` |
| `test_did.py::test_did[single]` | passed | `did.two_by_two · hit=0.9515, reject=0.0485, error=-0.00115166709, se=0.192245121, bias=-0.00599061801` |
| `test_did.py::test_did[staged]` | passed | `did.att_gt · hit=0.9465, reject=0.0535, error=-0.000322083255, se=0.12994681, bias=-0.00247857763` |
| `test_did.py::test_did[staged]` | passed | `did.continuous · hit=0.944, reject=0.056, error=-0.00246974509, se=0.192390118, bias=-0.0128371723` |
| `test_did.py::test_did[staged]` | passed | `did.etwfe · hit=0.9395, reject=0.0605, error=7.9437383e-05, se=0.104582391, bias=0.00075956748` |
| `test_did.py::test_did[staged]` | passed | `did.imputation · hit=0.938, reject=0.062, error=7.9437383e-05, se=0.103964628, bias=0.000764080869` |
| `test_did.py::test_did[staged]` | passed | `did.interaction_weighted · hit=0.9465, reject=0.0535, error=-0.000496638833, se=0.134475105, bias=-0.0036931656` |
| `test_did.py::test_did[staged]` | passed | `did.lp · hit=0.9475, reject=0.0525, error=9.35818127e-05, se=0.126645793, bias=0.000738925554` |
| `test_did.py::test_did[staged]` | passed | `did.stacked · hit=0.9465, reject=0.0535, error=0.000630817759, se=0.104498356, bias=0.00603662856` |
| `test_did.py::test_did[staged]` | passed | `did.switchers · hit=0.9445, reject=0.0555, error=-0.00105697744, se=0.147484397, bias=-0.00716670684` |
| `test_did.py::test_did[staged]` | passed | `did.triple · hit=0.9455, reject=0.0545, error=-0.000315125844, se=0.386750548, bias=-0.000814803873` |
| `test_did.py::test_did[staged]` | passed | `did.twfe · hit=0.949, reject=0.051, error=0.000354048901, se=0.0967914179, bias=0.00365785426` |
| `test_did.py::test_did[staged]` | passed | `did.two_by_two · hit=0.944, reject=0.056, error=-0.00246974509, se=0.192390118, bias=-0.0128371723` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.att_gt · hit=0.953, reject=0.047, error=0.00286124838, se=0.232867454, bias=0.0122870257` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.continuous · hit=0.954, reject=0.046, error=0.00418525709, se=0.221791643, bias=0.01887022` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.etwfe · hit=0.9475, reject=0.0525, error=0.00315405327, se=0.220342304, bias=0.0143143337` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.imputation · hit=0.9465, reject=0.0535, error=0.00315405327, se=0.219040752, bias=0.0143993903` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.interaction_weighted · hit=0.9505, reject=0.0495, error=0.00345227857, se=0.236377376, bias=0.014604945` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.lp · hit=0.951, reject=0.049, error=0.00107905927, se=0.174202293, bias=0.00619428853` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.stacked · hit=0.9505, reject=0.0495, error=0.00109847419, se=0.157938838, bias=0.00695506059` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.switchers · hit=0.944, reject=0.056, error=0.000437129033, se=0.167265056, bias=0.00261339124` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.triple · hit=0.9515, reject=0.0485, error=-0.00669008423, se=0.446068447, bias=-0.0149978871` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.twfe · hit=0.9535, reject=0.0465, error=0.00191709079, se=0.153072803, bias=0.0125240458` |
| `test_did.py::test_did[heterogeneous]` | passed | `did.two_by_two · hit=0.954, reject=0.046, error=0.00418525709, se=0.221791643, bias=0.01887022` |
| `test_did.py::test_did[ar]` | passed | `did.att_gt · hit=0.937, reject=0.063, error=-0.0011029577, se=0.137433711, bias=-0.00802537964` |
| `test_did.py::test_did[ar]` | passed | `did.continuous · hit=0.945, reject=0.055, error=-0.000728156683, se=0.144669682, bias=-0.00503323621` |
| `test_did.py::test_did[ar]` | passed | `did.etwfe · hit=0.944, reject=0.056, error=-0.000714443331, se=0.136455427, bias=-0.00523572675` |
| `test_did.py::test_did[ar]` | passed | `did.imputation · hit=0.9435, reject=0.0565, error=-0.000714443331, se=0.135649392, bias=-0.00526683772` |
| `test_did.py::test_did[ar]` | passed | `did.interaction_weighted · hit=0.9355, reject=0.0645, error=-0.00126200458, se=0.143252291, bias=-0.0088096642` |
| `test_did.py::test_did[ar]` | passed | `did.lp · hit=0.9455, reject=0.0545, error=0.000101148869, se=0.115158669, bias=0.0008783435` |
| `test_did.py::test_did[ar]` | passed | `did.stacked · hit=0.9455, reject=0.0545, error=0.000372927475, se=0.116645363, bias=0.00319710502` |
| `test_did.py::test_did[ar]` | passed | `did.switchers · hit=0.9415, reject=0.0585, error=-0.000959954172, se=0.111910663, bias=-0.00857786155` |
| `test_did.py::test_did[ar]` | passed | `did.triple · hit=0.943, reject=0.057, error=0.00519440767, se=0.290838987, bias=0.0178600803` |
| `test_did.py::test_did[ar]` | passed | `did.twfe · hit=0.9515, reject=0.0485, error=0.000141529509, se=0.117552903, bias=0.00120396438` |
| `test_did.py::test_did[ar]` | passed | `did.two_by_two · hit=0.945, reject=0.055, error=-0.000728156683, se=0.144669682, bias=-0.00503323621` |
| `test_did.py::test_did[small]` | passed | `did.att_gt · hit=0.948, reject=0.052, error=-0.000963525689, se=0.127793299, bias=-0.00753971996` |
| `test_did.py::test_did[small]` | passed | `did.continuous · hit=0.945, reject=0.055, error=-0.00328641397, se=0.189990831, bias=-0.0172977504` |
| `test_did.py::test_did[small]` | passed | `did.etwfe · hit=0.9475, reject=0.0525, error=-0.000346673694, se=0.106710864, bias=-0.00324871977` |
| `test_did.py::test_did[small]` | passed | `did.imputation · hit=0.9385, reject=0.0615, error=-0.000346673694, se=0.102697703, bias=-0.00337567134` |
| `test_did.py::test_did[small]` | passed | `did.interaction_weighted · hit=0.95, reject=0.05, error=-0.00110763668, se=0.136951204, bias=-0.00808781994` |
| `test_did.py::test_did[small]` | passed | `did.lp · hit=0.948, reject=0.052, error=-0.000188501741, se=0.128115123, bias=-0.00147134652` |
| `test_did.py::test_did[small]` | passed | `did.stacked · hit=0.9495, reject=0.0505, error=0.000524180021, se=0.105679966, bias=0.00496006995` |
| `test_did.py::test_did[small]` | passed | `did.switchers · hit=0.9405, reject=0.0595, error=-0.00170548518, se=0.14896166, bias=-0.0114491553` |
| `test_did.py::test_did[small]` | passed | `did.triple · hit=0.9445, reject=0.0555, error=0.00497026354, se=0.369844345, bias=0.0134387982` |
| `test_did.py::test_did[small]` | passed | `did.twfe · hit=0.949, reject=0.051, error=0.000359787625, se=0.0982892228, bias=0.00366049924` |
| `test_did.py::test_did[small]` | passed | `did.two_by_two · hit=0.945, reject=0.055, error=-0.00328641397, se=0.189990831, bias=-0.0172977504` |
| `test_did_cells_coverage.py::test_att_gt` | passed | `coverage=[0.9465, 0.946, 0.9465, 0.9455, 0.9465, 0.945], np.mean(errors, axis=0)=[-0.0245441908, -0.0246387648, -0.0245331476, -0.0238091536, -0.0264673575, -0.0259334683]` |
| `test_did_diagnostics_coverage.py::test_pretrend_power` | passed | `rate=0.500275` |
| `test_did_diagnostics_coverage.py::test_bacon` | passed | — |
| `test_did_simple_coverage.py::test_pair_coverage[dr]` | passed | `method=dr, coverage=0.9535, 1 - coverage=0.0465, bias / se=-0.0315332061` |
| `test_did_simple_coverage.py::test_pair_coverage[ipw]` | passed | `method=ipw, coverage=0.9525, 1 - coverage=0.0475, bias / se=-0.0209664033` |
| `test_did_simple_coverage.py::test_pair_coverage[reg]` | passed | `method=reg, coverage=0.952, 1 - coverage=0.048, bias / se=-0.035620347` |
| `test_did_simple_coverage.py::test_pair_coverage[triple]` | passed | `method=triple, coverage=0.943, 1 - coverage=0.057, bias / se=-0.0139249659` |
| `test_did_switchers.py::test_switchers_and_dose` | passed | `coverage=[0.952, 0.9515, 0.9465, 0.9445, 0.9465, 0.948], bias=[0.00786246613, -0.0488173929, -0.0187662933, -0.0110529237, -0.034482889, 0.00708287679]` |
| `test_dml.py::test_dml_coverage[dml_plr]` | passed | `name=dml_plr, coverage bias/se size, cov=0.9475, bias / se=0.00115048073, size=0.0525` |
| `test_dml.py::test_dml_coverage[dml_irm]` | passed | `name=dml_irm, coverage bias/se size, cov=0.9515, bias / se=0.0162192514, size=0.0485` |
| `test_experiment.py::test_unit_inference[mean]` | passed | `method=mean, runs=2000, coverage=0.9425, size=0.0575, bias / se=-0.0154409712, naive / runs=0` |
| `test_experiment.py::test_unit_inference[ratio]` | passed | `method=ratio, runs=2000, coverage=0.9475, size=0.0525, bias / se=-0.00748777165, naive / runs=0.3205` |
| `test_experiment.py::test_unit_inference[quantile]` | passed | `method=quantile, runs=2000, coverage=0.949, size=0.051, bias / se=-0.0285575259, naive / runs=0` |
| `test_explain.py::test_identity` | passed | `RUNS=2000, worst=7.10542736e-15` |
| `test_explain.py::test_detection` | passed | `100, hits=100, false=3` |
| `test_explain.py::test_detection` | passed | `RUNS=2000, hits=1997, false=46` |
| `test_factorial.py::test_randomized[cluster]` | passed | `name=cluster, runs=2000, cover=0.9495, size=0.0505, bias / se=0.0105302448` |
| `test_factorial.py::test_randomized[cace]` | passed | `name=cace, runs=2000, cover=0.9515, size=0.0485, bias / se=-0.0483685803` |
| `test_factorial.py::test_randomized[interaction]` | passed | `name=interaction, runs=2000, cover=0.943, size=0.057, bias / se=0.00393582172` |
| `test_factorial.py::test_cluster_ratio` | passed | `cluster_ratio, runs=2000, cover=0.949, size=0.051, bias / se=0.0348049286` |
| `test_forward.py::test_forward_null` | passed | `runs, placebo size, naive size, standardized bias, runs=2000, size=0.0405, naive=0.149, bias=0.0258460007` |
| `test_geo.py::test_geo_design` | passed | `held out, plan.mde=0.03, plan.size=0.0322580645, true, truth=0.0241795883, q25, np.quantile(random, 0.25)=0.0296122869` |
| `test_geo.py::test_geo_design` | passed | `size bias/se, size=0.0555, bias / se=-0.0266526158` |
| `test_geo.py::test_geo_lift` | passed | `iROAS coverage bias/se, cov=0.9455, bias / se=0.00871217927` |
| `test_geo_methods.py::test_geo_methods[tbr]` | passed | `scenario=tbr, coverage bias/se size, cov=0.9465, bias / se=-0.012176406, size=0.0535` |
| `test_geo_methods.py::test_geo_methods[pairs]` | passed | `scenario=pairs, coverage bias/se size, cov=0.9485, bias / se=0.00034239348, size=0.0515` |
| `test_geo_methods.py::test_geo_methods[outliers]` | passed | `scenario=outliers, coverage bias/se size, cov=0.9575, bias / se=-0.00426457546, size=0.0425` |
| `test_honest_coverage.py::test_honest_coverage` | passed | `kind=relative, hits=1910, n=2000` |
| `test_honest_coverage.py::test_honest_coverage` | passed | `kind=smoothness, hits=1896, n=2000` |
| `test_imputation_coverage.py::test_imputation` | passed | `coverage=[0.9495, 0.95], np.mean(errors, axis=0)=[-0.0317273773, -0.0317307181]` |
| `test_interference.py::test_exposure` | passed | `ordinary, np.mean(naive)=0.999211993` |
| `test_interference.py::test_exposure` | passed | `name=network, truth=3, bias, bias=-0.00186303864, SE, se=0.0815015825, coverage, coverage=0.95` |
| `test_interference.py::test_exposure` | passed | `ordinary, np.mean(naive)=1.00006896` |
| `test_interference.py::test_exposure` | passed | `name=network, truth=1, bias, bias=-0.00288941672, SE, se=0.0816788126, coverage, coverage=0.961` |
| `test_interference.py::test_exposure` | passed | `ordinary, np.mean(naive)=0.00154403456` |
| `test_interference.py::test_exposure` | passed | `name=network, truth=0, bias, bias=0.000824493345, SE, se=0.0815947707, coverage, coverage=0.952` |
| `test_interference.py::test_two_stage` | passed | `name=direct, truth=2, bias, bias=0.000432030447, SE, se=0.0814547768, coverage, coverage=0.9505` |
| `test_interference.py::test_two_stage` | passed | `name=indirect, truth=2, bias, bias=0.00275678134, SE, se=0.163245158, coverage, coverage=0.9475` |
| `test_interference.py::test_two_stage` | passed | `name=total, truth=4, bias, bias=0.00318881178, SE, se=0.152676606, coverage, coverage=0.9505` |
| `test_interference.py::test_two_stage` | passed | `name=overall, truth=3, bias, bias=0.00336318341, SE, se=0.149976567, coverage, coverage=0.9435` |
| `test_interference.py::test_two_stage` | passed | `name=direct, truth=0, bias, bias=-0.00108540761, SE, se=0.0814858112, coverage, coverage=0.9385` |
| `test_interference.py::test_two_stage` | passed | `name=indirect, truth=0, bias, bias=-0.000439766359, SE, se=0.163176042, coverage, coverage=0.9505` |
| `test_interference.py::test_two_stage` | passed | `name=total, truth=0, bias, bias=-0.00152517397, SE, se=0.152383137, coverage, coverage=0.954` |
| `test_interference.py::test_two_stage` | passed | `name=overall, truth=0, bias, bias=-0.00186297466, SE, se=0.149682806, coverage, coverage=0.953` |
| `test_iv.py::test_iv[True-tsls]` | passed | `method.__name__=tsls, weak=True, ar / runs=0.9495, wald / runs=0.6945, warnings / runs=1` |
| `test_iv.py::test_iv[True-liml]` | passed | `method.__name__=liml, weak=True, ar / runs=0.9495, wald / runs=0.6945, warnings / runs=1` |
| `test_iv.py::test_iv[False-tsls]` | passed | `method.__name__=tsls, weak=False, ar / runs=0.9495, wald / runs=0.953, warnings / runs=0` |
| `test_iv.py::test_iv[False-liml]` | passed | `method.__name__=liml, weak=False, ar / runs=0.9495, wald / runs=0.953, warnings / runs=0` |
| `test_iv.py::test_diagnostics` | passed | `joint AR, weak flag, Sargan, covered / runs=0.9425, weak / runs=1, rejected / runs=0.055` |
| `test_iv_dml.py::test_iv_dml[False]` | passed | `method.__name__=dml_pliv, runs=2000, coverage bias/SE size, cov=0.935, bias / se=0.00695459377, 1 - cov=0.065` |
| `test_iv_dml.py::test_iv_dml[True]` | passed | `method.__name__=dml_iivm, runs=2000, coverage bias/SE size, cov=0.95, bias / se=-0.0175440365, 1 - cov=0.05` |
| `test_kalman_forecast.py::test_walk_prediction` | passed | `runs=2000, coverage=0.949, bias=0.0152187243` |
| `test_linear_intervals.py::test_linear_intervals` | passed | `coverage=[0.9425, 0.947], np.mean(errors, axis=0)=[-0.0601915925, -0.0267187942]` |
| `test_logit_wald.py::test_logit_wald` | passed | `runs=2000, coverage=0.9525, np.mean(z)=0.0208276126` |
| `test_longterm.py::test_longterm` | passed | `index · bias=-0.00149367529, se=0.100242011, coverage=0.953, ratio=0.449200897` |
| `test_longterm.py::test_longterm` | passed | `s · bias=-0.00215280759, se=0.141229174, coverage=0.95, ratio=0.632715471` |
| `test_longterm.py::test_longterm` | passed | `z · bias=-0.00266656729, se=0.222945583, coverage=0.941, ratio=0.998073636` |
| `test_low_rank.py::test_low_rank[matrix_completion]` | passed | `name=matrix_completion, runs=2000, bias=0.0256193352, hits / runs if name == 'factor' else None=None` |
| `test_low_rank.py::test_low_rank[robust]` | passed | `name=robust, runs=2000, bias=0.0371751471, hits / runs if name == 'factor' else None=None` |
| `test_low_rank.py::test_low_rank[factor]` | passed | `name=factor, runs=2000, bias=0.035308821, hits / runs if name == 'factor' else None=0.951` |
| `test_low_rank.py::test_low_rank[trop]` | passed | `name=trop, runs=2000, bias=0.0115543107, hits / runs if name == 'factor' else None=None` |
| `test_many.py::test_many` | passed | `FWER, rejected=97, RUNS=2000, rejected / RUNS=0.0485` |
| `test_many.py::test_winners` | passed | `winner bias, np.mean(before)=1.211187, np.mean(after)=-0.0273627256, coverage, coverage=0.94093` |
| `test_many.py::test_pool` | passed | `method=fixed, covered / RUNS=0.952` |
| `test_many.py::test_pool` | passed | `method=random, covered / RUNS=0.95` |
| `test_match.py::test_three_features` | passed | `runs=2000, bias=0.000664864353, se=0.0834709524, size=0.05, 1 - size=0.95, raw_bias=0.219856833` |
| `test_maturity.py::test_immature_cohorts` | passed | `runs=2000, truth=0.0976482254, raw=0.0829225125, est=0.0976534639, se=0.00165233616, coverage=0.9485` |
| `test_mediation.py::test_interaction` | passed | `coverage, cov=[0.947, 0.945, 0.9455], size, 1 - cov[0]=0.053, bias/SE, bias / se=[-0.0230447488, 0.0182414508, 0.00375730902]` |
| `test_mmm.py::test_transport` | passed | `hits=1910, runs=2000, hits / runs=0.955, size=0.045, bias=-0.00442633161` |
| `test_multiplicity_delta.py::test_joint_null` | passed | `runs=2000, rejected=107, covered=[1905, 1906]` |
| `test_negative_control.py::test_negative_control_size` | passed | `runs=2000, size=0.055, 1 - size=0.945` |
| `test_neighbours.py::test_net_coverage` | passed | `coverage=0.9435, np.mean(rejected)=0.0505, bias / se=0.0419223953` |
| `test_obs.py::test_obs_null[ATE-ipw]` | passed | `name=ipw, target=ATE, runs=2000, coverage=0.95, size=0.05, bias=0.0409185885` |
| `test_obs.py::test_obs_null[ATE-regression]` | passed | `name=regression, target=ATE, runs=2000, coverage=0.9505, size=0.0495, bias=0.035558441` |
| `test_obs.py::test_obs_null[ATT-ipw]` | passed | `name=ipw, target=ATT, runs=2000, coverage=0.95, size=0.05, bias=0.0407433474` |
| `test_obs.py::test_obs_null[ATT-regression]` | passed | `name=regression, target=ATT, runs=2000, coverage=0.9515, size=0.0485, bias=0.0431793785` |
| `test_obs.py::test_obs_null[ATO-ipw]` | passed | `name=ipw, target=ATO, runs=2000, coverage=0.95, size=0.05, bias=0.0375705312` |
| `test_obs.py::test_obs_null[ATO-regression]` | passed | `name=regression, target=ATO, runs=2000, coverage=0.9505, size=0.0495, bias=0.0372665103` |
| `test_obs_overlap.py::test_normal_effect` | passed | `runs=2000, covered / runs=0.955, size / runs=0.045, bias=-0.0239961044` |
| `test_other_bridges.py::test_shuffled` | **SKIP** `Skipped: could not import 'causallearn': No module named 'causallearn'` | — |
| `test_other_bridges.py::test_ols` | **SKIP** `Skipped: could not import 'pyfixest': No module named 'pyfixest'` | — |
| `test_peeking.py::test_peeking` | passed | `hits=40, runs=2000` |
| `test_peeking.py::test_rare_bernoulli[0-1]` | passed | `hits=10, runs=2000` |
| `test_peeking.py::test_rare_bernoulli[2-1]` | passed | `hits=10, runs=2000` |
| `test_peeking.py::test_rare_bernoulli[2-3]` | passed | `hits=10, runs=2000` |
| `test_policy.py::test_policy_value[threshold]` | passed | `kind=threshold, runs=2000, cov=0.95, bias / se=0.0110291253` |
| `test_policy.py::test_policy_value[threshold]` | passed | `kind=threshold, runs=2000, cov=0.9415, bias / se=0.0146577093` |
| `test_policy.py::test_policy_value[tree]` | passed | `kind=tree, runs=2000, cov=0.9405, bias / se=0.0163963698` |
| `test_policy.py::test_policy_value[tree]` | passed | `kind=tree, runs=2000, cov=0.952, bias / se=-0.00846084872` |
| `test_qte.py::test_qte[False]` | passed | `cic=False, q=0.5, hit=0.9525, 1 - hit=0.0475, ratio=0.00937626856` |
| `test_qte.py::test_qte[False]` | passed | `cic=False, q=0.9, hit=0.952, 1 - hit=0.048, ratio=0.00331612568` |
| `test_qte.py::test_qte[False]` | passed | `band, band=0.9475` |
| `test_qte.py::test_qte[True]` | passed | `cic=True, q=0.5, hit=0.9465, 1 - hit=0.0535, ratio=0.030738304` |
| `test_qte.py::test_qte[True]` | passed | `cic=True, q=0.9, hit=0.944, 1 - hit=0.056, ratio=0.0368696068` |
| `test_qte.py::test_qte[True]` | passed | `band, band=0.9445` |
| `test_rate.py::test_constant` | passed | `Qini AUC bias, auc.mean()=0.000328540448` |
| `test_rate.py::test_constant` | passed | `coverage, bias, width, coverage=0.947, v.mean()=0.000333972722, np.mean(high - low)=0.15877471` |
| `test_rate.py::test_constant` | passed | `coverage, bias, width, coverage=0.9505, v.mean()=0.0001125786, np.mean(high - low)=0.0457011108` |
| `test_rdd.py::test_bandwidth_coverage[auto-linear]` | passed | `h=auto, shape=linear, runs=2000, coverage=0.9465, size=0.0535, bias=0.0115819156` |
| `test_rdd.py::test_bandwidth_coverage[auto-quadratic]` | passed | `h=auto, shape=quadratic, runs=2000, coverage=0.945, size=0.055, bias=0.0264848833` |
| `test_rdd.py::test_bandwidth_coverage[auto-sine]` | passed | `h=auto, shape=sine, runs=2000, coverage=0.946, size=0.054, bias=0.0665423638` |
| `test_rdd.py::test_bandwidth_coverage[cer-linear]` | passed | `h=cer, shape=linear, runs=2000, coverage=0.9485, size=0.0515, bias=0.00452736455` |
| `test_rdd.py::test_bandwidth_coverage[cer-quadratic]` | passed | `h=cer, shape=quadratic, runs=2000, coverage=0.944, size=0.056, bias=0.0070077907` |
| `test_rdd.py::test_bandwidth_coverage[cer-sine]` | passed | `h=cer, shape=sine, runs=2000, coverage=0.943, size=0.057, bias=0.0185580664` |
| `test_rdd_extensions.py::test_threshold_inference[weak]` | passed | `scenario=weak, runs=2000, coverage=0.951, size=0.049, unbounded=1521` |
| `test_rdd_extensions.py::test_threshold_inference[kink]` | passed | `scenario=kink, runs=2000, coverage=0.943, size=0.057, unbounded=0` |
| `test_rdd_extensions.py::test_threshold_inference[window]` | passed | `scenario=window, runs=2000, coverage=0.96, size=0.0385, unbounded=0` |
| `test_refute.py::test_false_alarm[60]` | passed | `failures=53, n=2000` |
| `test_refute.py::test_false_alarm[120]` | passed | `failures=44, n=2000` |
| `test_regression_coverage.py::test_regression_coverage` | passed | `c=[0.9485, 0.947, 0.9505, 0.9535, 0.9505], np.mean(errors, axis=0)=[-0.037495521, -0.0204068092, -0.0316083416, -0.0205099965, -0.0211916965]` |
| `test_sc_placebo.py::test_sc_null` | passed | `runs, size, standardized bias, runs=2000, rejected / runs=0.0395, bias=0.00357217008` |
| `test_sdid_null.py::test_sdid_null` | passed | `covered / runs=0.944, runs, size, standardized bias, runs=2000, rejected / runs=0.056, bias=0.00706107798` |
| `test_segments.py::test_homogeneous` | passed | `RUNS=2000, GATES size, coverage, segment FWER before and after Q, raw and shrunk MSE, gate / RUNS=0.0035, covered / RUNS=0.998, family / RUNS=0.052, special / RUNS=0.022, raw / (20 * RUNS)=0.0202631653, shrunk / (20 * RUNS)=0.00183483457` |
| `test_segments.py::test_rare_binary` | passed | `RUNS=2000, binary GATES size, FWER before and after Q, raw and shrunk MSE, gate / RUNS=0.0005, family / RUNS=0.0015, special / RUNS=0, raw / (20 * RUNS)=0.000388055, shrunk / (20 * RUNS)=4.14788099e-05` |
| `test_segments.py::test_small_groups` | passed | `RUNS=2000, small GATES, family, special, MSE, gate=0, family=99, special=42, raw / (20 * RUNS)=0.398718952, shrunk / (20 * RUNS)=0.0445284458` |
| `test_select.py::test_selection` | passed | `heterogeneous, heterogeneous=True, wins=99, n=100` |
| `test_select.py::test_selection` | passed | `heterogeneous, heterogeneous=False, wins=1896, n=2000` |
| `test_sens.py::test_hidden` | passed | `len(results)=2000, ordinary=0, bounded=0.974, bias=0.499915015` |
| `test_sens.py::test_null_diagnostics` | passed | `runs=2000, null rejection ovb evalue rosenbaum tipping, rates=[0.049, 0.0555, 0.0525, 0.045]` |
| `test_sequential.py::test_monitoring` | passed | `mean ratio cuped, hits=[30, 30, 39], runs=2000` |
| `test_series_coverage.py::test_series_null[its]` | passed | `name=its, runs=2000, coverage=0.9445, size=0.0555, bias=0.0258687704, warnings=0.048` |
| `test_series_coverage.py::test_series_null[structural]` | passed | `name=structural, runs=2000, coverage=0.953, size=0.047, bias=0.011868356, warnings=0.0485` |
| `test_series_coverage.py::test_series_null[counterfactual]` | passed | `name=counterfactual, runs=2000, coverage=0.955, size=0.045, bias=0.0077082935, warnings=0.0455` |
| `test_series_coverage.py::test_mixed_controls[its]` | passed | `name=its, runs=2000, detections=2000, false_alarms=103` |
| `test_series_coverage.py::test_mixed_controls[structural]` | passed | `name=structural, runs=2000, detections=2000, false_alarms=0` |
| `test_series_coverage.py::test_mixed_controls[counterfactual]` | passed | `name=counterfactual, runs=2000, detections=2000, false_alarms=115` |
| `test_series_coverage.py::test_short_its_control` | passed | `short ITS, runs=2000, warnings=94` |
| `test_series_coverage.py::test_short_structural_control` | passed | `short structural, runs=2000, warnings=96` |
| `test_series_coverage.py::test_short_prediction[fixed]` | passed | `level=fixed, runs=2000, warnings=101, rejections=108, misses=108` |
| `test_series_coverage.py::test_short_prediction[trend]` | passed | `level=trend, runs=2000, warnings=78, rejections=75, misses=75` |
| `test_series_coverage.py::test_short_prediction[local]` | passed | `level=local, runs=2000, warnings=96, rejections=97, misses=97` |
| `test_sharp.py::test_sharp_null` | passed | `runs=2000, coverage=0.952, size=0.048, bias=0.0138608934` |
| `test_shift_share.py::test_shift_share` | passed | `regional, shock SE, regional coverage, AR, Wald, bias, np.mean(regional)=0.0844653683, np.mean(shock)=0.267564484, naive=0.483, np.mean(covered)=0.95, np.mean(wald)=0.951, np.mean(estimates) - 2=0.00122045382` |
| `test_sim.py::test_replay[trial]` | passed | — |
| `test_sim.py::test_replay[panel]` | passed | — |
| `test_sim.py::test_replay[series]` | passed | — |
| `test_sim.py::test_replay[cross_section]` | passed | — |
| `test_sim.py::test_replay[threshold]` | passed | — |
| `test_sim.py::test_replay[market]` | passed | — |
| `test_sim.py::test_targets` | passed | — |
| `test_sim.py::test_gaussian_series` | passed | `runs=2000, coverage=0.955, report.size=0.045, report.bias=-0.00043775764` |
| `test_staggered_random.py::test_random_rollout` | passed | `runs=2000, hit=0.939, size=0.061, bias=-0.00103193363, se=0.0595173138, other=0.0692569331` |
| `test_switchback.py::test_switchback_effect[regression-20]` | passed | `blocks=20, method=regression, cov=0.9455, size=0.0525, bias=0.000990399226` |
| `test_switchback.py::test_switchback_effect[regression-200]` | passed | `blocks=200, method=regression, cov=0.956, size=0.044, bias=0.00618304583` |
| `test_switchback.py::test_switchback_effect[ht-20]` | passed | `blocks=20, method=ht, cov=0.9475, size=0.047, bias=0.0284501128` |
| `test_switchback.py::test_switchback_effect[ht-200]` | passed | `blocks=200, method=ht, cov=0.952, size=0.0445, bias=0.0169694197` |
| `test_switchback_design.py::test_switchback_power` | passed | `runs=2000, plan.mde=0.162025773, empirical=0.159860098, 1 - size=0.9485, size=0.0515, power=0.8035, errors.mean() / se=-0.00468550864` |
| `test_switchback_randomization.py::test_switchback_randomization[random]` | passed | `assignment=random, runs=2000, rates=[0.055, 0.046, 0, 0.6425]` |
| `test_switchback_randomization.py::test_switchback_randomization[balanced]` | passed | `assignment=balanced, runs=2000, rates=[0.052, 0.048, 0, 0.6765]` |
| `test_switchback_randomization.py::test_single_market_size[random]` | passed | `assignment=random, single, runs=2000, rates=[0.0255, 0.0865]` |
| `test_switchback_randomization.py::test_single_market_power[random]` | **FAIL (expected)** `T7.3: one market with 12 blocks cannot meet the 50% carryover power target` | `power=0.0865` |
| `test_switchback_randomization.py::test_single_market_size[balanced]` | passed | `assignment=balanced, single, runs=2000, rates=[0, 0]` |
| `test_switchback_randomization.py::test_single_market_power[balanced]` | **FAIL (expected)** `T7.3: one market with 12 blocks cannot meet the 50% carryover power target` | `power=0` |
| `test_synth.py::test_seasonal_placebo[1]` | passed | `treated=1, runs=2000, hits / runs=0.975, rejects / runs=0.025, bias=0.0247524781` |
| `test_synth.py::test_seasonal_placebo[5]` | passed | `treated=5, runs=2000, hits / runs=0.9615, rejects / runs=0.0385, bias=0.0196517464` |
| `test_synth.py::test_refits[augmented]` | passed | `name=augmented, runs=2000, hits.mean(0)=[0.94], rejects.mean(0)=[0.06], bias=[0.0326642934]` |
| `test_synth.py::test_refits[penalized]` | passed | `name=penalized, runs=2000, hits.mean(0)=[0.9425], rejects.mean(0)=[0.0575], bias=[0.0310175641]` |
| `test_synth.py::test_refits[multi_outcome]` | passed | `name=multi_outcome, runs=2000, hits.mean(0)=[0.948, 0.943], rejects.mean(0)=[0.052, 0.057], bias=[0.0080218867, 0.0578276258]` |
| `test_synth.py::test_refits[staggered]` | passed | `name=staggered, runs=2000, hits.mean(0)=[0.944], rejects.mean(0)=[0.056], bias=[0.0165919139]` |
| `test_synth.py::test_refits[matrix_completion]` | passed | `name=matrix_completion, runs=2000, hits.mean(0)=[0.9515], rejects.mean(0)=[0.0485], bias=[0.0174927846]` |
| `test_synth.py::test_refits[robust]` | passed | `name=robust, runs=2000, hits.mean(0)=[0.948], rejects.mean(0)=[0.052], bias=[0.00843598534]` |
| `test_synth.py::test_refits[trop]` | passed | `name=trop, runs=2000, hits.mean(0)=[0.95], rejects.mean(0)=[0.05], bias=[0.0105455039]` |
| `test_synth_factors.py::test_shared_factors` | passed | `x.mean(0)=[-0.00502420754, 0.00342711136, 0.00894805617, -0.00537704543, -0.00366208553, 0.00116238785, -0.00206502058, -0.00125886556, -0.00244430707], np.sqrt((x * x).mean(0))=[0.255549707, 0.248163669, 0.233397836, 0.204114659, 0.200338486, 0.20684185, 0.226361659, 0.226743792, 0.231551199]` |
| `test_synth_inference.py::test_split_ar` | passed | `runs=2000, coverage=1, np.mean(point) - 2=-0.0131887695, np.mean(hi - lo)=19.5651237` |
| `test_twfe_known_variance.py::test_known_variance_twfe` | passed | `runs=2000, coverage=0.95, errors.mean()=0.0433355933` |
| `test_uplift.py::test_accuracy[learner]` | passed | `wins, wins=100, MSE T R, fit.__name__=learner, np.mean(losses, axis=0)=[0.0594756395, 0.0152615161, 0.0171410137]` |
| `test_uplift.py::test_accuracy[forest]` | **SKIP** `Skipped: requires forest extra` | — |
| `test_uplift.py::test_interval[learner]` | passed | `runs=2000, cov=0.9535, 1 - cov=0.0465, bias / se=-0.0441762012` |
| `test_uplift.py::test_interval[forest]` | **SKIP** `Skipped: requires forest extra` | — |
| `test_uplift.py::test_interval[tree]` | **SKIP** `Skipped: requires causalml` | — |
| `test_uplift.py::test_interval[bcf]` | **SKIP** `Skipped: requires stochtree` | — |
| `test_variance.py::test_variance[cuped]` | passed | `method=cuped, runs=2000, coverage=0.946, size=0.054, bias / se=-0.00768658844, se=0.146711199, np.mean(baseline) if baseline else ''=` |
| `test_variance.py::test_variance[cupac]` | passed | `method=cupac, runs=2000, coverage=0.9535, size=0.0465, bias / se=-0.021489165, se=0.0916539556, np.mean(baseline) if baseline else ''=0.146711199` |
| `test_variance.py::test_variance[stratified]` | passed | `method=stratified, runs=2000, coverage=0.9495, size=0.0505, bias / se=0.0124249327, se=0.163510671, np.mean(baseline) if baseline else ''=` |
| `test_variance.py::test_variance[cuped_ratio]` | passed | `method=cuped_ratio, runs=2000, coverage=0.952, size=0.048, bias / se=0.0199432964, se=0.178016573, np.mean(baseline) if baseline else ''=` |
| `test_variance.py::test_variance[stratified_ratio]` | passed | `method=stratified_ratio, runs=2000, coverage=0.9625, size=0.0375, bias / se=0.0274583512, se=0.180582771, np.mean(baseline) if baseline else ''=` |
| `test_wild.py::test_few_clusters` | passed | `normal=325, reference_runs=2000, wild=116, RUNS=2000` |
| `test_wild.py::test_joint` | passed | `covered=1909, RUNS=2000` |
