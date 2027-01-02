# Changelog

## 0.11.0 (2027-01-02)

**All 123 methods described in English and Russian.** The README helps you pick a method by a picture of your data, shows 15 examples with their output and lists every method by the question it answers, with required arguments. The site has the same examples in both languages and the list of methods in Russian. Tests run every example and compare the output with the page.

```sh
python -m pip install --upgrade prodlift==0.11.0
```

[README](https://github.com/klipbn/causal_inference_prodlift/blob/v0.11.0/README.md) · [Описание на русском](https://github.com/klipbn/causal_inference_prodlift/blob/v0.11.0/README.ru.md) · [Examples on the site](https://klipbn.github.io/causal_inference_prodlift/guide.html) · [Примеры на сайте](https://klipbn.github.io/causal_inference_prodlift/ru/guide.html) · [API compatibility](https://klipbn.github.io/causal_inference_prodlift/api-stability.html)

Calls written for 0.10.0 still run, and saved JSON still loads. A comparison of 74 calls to DiD, synthetic control, time series, geo, experiment, threshold and observational methods found the same numbers, claims and warnings in both versions.

### Fixed

Writing the examples exposed these defects. Version 0.10.0 has all of them.

- **Switchbacks that begin switched on.** `Panel` refused them with "Include observations before the intervention", although `switchback.effect` needs no history. About half of the one-market schedules from `switchback.design` begin this way.
- **`rdd.density` can pass.** It warned about low power on any data, even with 50,000 rows, because it never computed the power. It now passes with at least 50% power against a jump of half the density at the cutoff.
- **`synth.sdid` and `geo.lift` no longer depend on the SciPy version.** With more past periods than donors, many sets of period weights fit equally well. SciPy 1.13 and 1.14 could leave the search at the wrong one. In a campaign with 18 donors and 60 days, a third of the placebo estimates moved, by up to a sixth of the standard error. Results on SciPy 1.15 and later stay the same.
- **Clearer notes.** Results of parametric tests no longer end with "Minimum p-value 0". Checks whose power cannot be computed say so, and their notes no longer contain a double full stop.
- **Numbers follow the language of the text.** One Russian sentence could contain both 4,65 and 705.00. Russian texts now write a decimal comma everywhere, with a semicolon between the limits of an interval. In both languages `summary()` rounds Anderson-Rubin sets, horizon estimates and targeting gains by the width of the interval.

The [known limitations of 0.10.0](https://github.com/klipbn/causal_inference_prodlift/releases/tag/v0.10.0) still apply.

## 0.10.0 (2027-01-02)

**Intervals you can trust on small and awkward data.** Methods with intervals were simulated on short histories, few clusters, many treated units, tied fits and partial launch weeks. Where a nominal 95% interval covered much less than promised, it is now wider, or the result or the method guide says so.

```sh
python -m pip install --upgrade prodlift==0.10.0
```

Calls written for 0.9.0 still run, with one exception in the table below, and saved JSON still loads. Some results change on the same data, so read the next section before you compare a new report with an old one. [API compatibility](https://klipbn.github.io/causal_inference_prodlift/api-stability.html) lists the changed defaults.

### Results that change

Percentages are simulated coverage of nominal 95% intervals.

| Method | Before | Now |
| --- | --- | --- |
| Seven DiD estimators with `cohort_meaning="includes_launch"` (`twfe`, `etwfe`, `interaction_weighted`, `stacked`, `lp`, `switchers`, `continuous`) | The partly exposed launch period was averaged into the effect. | The period stays out of the fit and appears in `tables["launch"]`. `switchers` starts from the first full period. |
| `did.staggered_random` | 18–86% with two to eight units per launch date. | 89–96%, with leverage-corrected errors and Student quantiles. |
| `did.triple` with weights | 81–92% with three to ten units per cell. A constant weight changed the error. | 91–95%. Equal weights reproduce the unweighted result. |
| `synth.forward` | A stepwise regression that interpolated short histories. | Forward DID as published by Li (2024). On five pre-launch periods the spread of estimates falls from 3.28 to 0.78. |
| `synth.sc`, `synth.staggered` and other donor weights | When several donor mixes fitted equally well, the order of units chose one. Relabeling units changed the p-value in 21% of simulated short panels. | The most even mix, whatever the order. Exact pre-launch fits tie in the placebo ranks. |
| `synth.sdid` with `inference="bootstrap"` | 74–85% with two to five donors. | 93–100%, with Welch degrees of freedom. Default placebo intervals are unchanged. |
| `series.its` | 80–88% with 60 periods, 76% with persistent errors over a year. | 93–97% from 36 periods, or 89–93% at autocorrelation 0.8. |
| `geo.tbr`, `synth.factor` | 75–85% at autocorrelation 0.5. | 91–94%. Independent errors give nearly the same interval as before. |
| `synth.factor` with many treated units | 46–82% with 20–40 treated units and a weak shock shared by everyone. Without factors the donors were ignored. | 92–97%. The donor mean path is removed as well, and the interval allows for errors that treated units share. |
| `rdd.sharp`, `rdd.fuzzy`, `rdd.kink` with clusters | 61–89% with 30–120 clusters when a rule applies to whole clusters, such as districts above a score. | 93–99%. Each cluster is scored by a fit without it. Designs where one cluster carries a side of the cutoff are refused. |
| `rdd.density` with clusters | 56% false alarms with ten rows per cluster. | 5%. Rows of one cluster with the same score count once. |
| `obs.ipw`, `obs.regression`, `obs.cbps`, `obs.entropy_balance` with clusters | 80–91% with 8–20 clusters. | 92–99%, with Student quantiles from the arm with fewer clusters. A single treated cluster gets an estimate without an interval. |
| `obs.aipw`, `obs.tmle`, `uplift.learner`, `mediation.natural` with clusters | 87–94% with 8–20 clusters. | 91–99%, by the same rule. |
| `experiment.cluster`, and `mean` or `ratio` on clustered trials, when one arm is small | 78–92% with three to ten treated clusters out of 100. | 93–95%, with the Bell-McCaffrey correction. Arms with enough clusters keep the same numbers. |
| `synth.staggered`, `synth.robust`, `synth.matrix_completion`, `synth.trop` with several treated units | 88–93% with 5–50 treated units beside 20–200 donors. Placebo groups shared almost all members. | 94–98%, with independent random groups. Estimates are unchanged. |

### Claims and warnings

- **A handful of treated clusters.** With one, two or three treated clusters beside 30 controls, DiD intervals covered about 27%, 68% and 80%. DiD estimators now predict the coverage from the design and add `did.few_clusters`. Below 70% the claim drops to an association. Use placebo inference with `synth.sdid`.
- **Skewed metrics in unequal arms.** With a 10/90 split, intervals for rare conversions and heavy-tailed revenue covered 67–89% at 200–1,000 units. Experiments on independent units now add `experiment.skew` and name the sample size this split needs. Equal arms were and remain accurate. Aggregated data carry no skewness, so the warning needs unit rows.
- **Small or skewed clusters.** Clustered trials add `experiment.few_clusters` when an arm averages noise like two or three equal clusters, and `experiment.skew_clusters` when rare or heavy-tailed totals need more clusters at this split.
- **Unused clusters.** Synthetic controls, geo methods and `interference.exposure` treat units as independent. They used to ignore a declared cluster in silence. The result now says so when a cluster joins several units.
- **Unused donors.** `synth.factor` reports an association when donors do not improve the forecast of treated units. In 0.9.0 it compared these units with their own history without saying so.
- **Weak exposure.** `experiment.cace` stops calling the effect causal when the first-stage F is below 10.
- **Hidden variance in SDID.** The result warns when bootstrap meets a launch date with one unit or when the jackknife reuses donors that fitted the time weights.
- **P-values.** `synth.sc` and `synth.forward` summaries state the p-value, not only the smallest one they could reach.

### Studies and refutations

- `Study.plan()` offers only methods that can run on the data. It used to recommend mediation without a mediator and AIPW for doses, and one missing row excluded every DiD estimator.
- A robustness method that fails no longer discards the declared result.
- `refute.run` and `bridge.dowhy.refute` accept `models`, so results fitted with your own models can be replayed. `Study.refute` accepts `placebo_outcome`.
- Reports print the warnings of alternative estimates next to their intervals.
- `Study.report("report.html")` writes HTML. The suffix selects the format unless you pass one.
- Skipped checks keep their reason in JSON. UUID, decimal, time and byte labels survive a round trip, and results print plain numbers instead of `np.float64(...)`.
- `obs.ipw` no longer refuses valid data on Macs with older NumPy builds, which warn about correct matrix products.
- NumPy 2.4 and 2.5 both pass the full type check and the independent audit.

### Known limitations

- **Persistent series.** `series.its` still covers 89–93% at autocorrelation 0.8 with up to 120 periods. Collect a longer history.
- **Few units.** `qte.changes_in_changes` covered 80–89% with four units in a group. `obs.ipw` covered 86–88% with 25–50 treated units. `did.staggered_random` covered 89–96% with two to four units per launch date.
- **Two or three treated clusters.** `experiment.cluster` covered 86–88% with two treated clusters and 90–93% with three. For orders with a 5% conversion rate it covered 70% with four treated clusters out of 40. The result warns. Randomize more clusters.
- **Jackknife in SDID.** It covered 72–93% when donors did not outnumber treated units. The result warns. Prefer placebo or bootstrap inference.
- **Fixed effects.** Very large shifts relative to within-group variation can change numerical rank. Center the data before aggregation and check the precision warnings.
- **Switchbacks.** With one market and 12 blocks, the carryover test had 8.65% power under random assignment and 0% under balanced assignment. A negative result cannot rule out carryover. Only `switchback.randomization_test` is experimental.
- **Entropy balancing.** On NSW data, the estimate differs by 0.000544 from a reference using a single-precision treated mean. An independent double-precision solution agrees within 0.00000001.
- **Large panels.** Peak memory can exceed five times the input size. At 20 million rows, panel construction and group-time DiD suggest aggregation before large allocations.
- **Optional dependencies.** The [security assessment](https://klipbn.github.io/causal_inference_prodlift/evidence/security.html) lists upstream advisories and precautions.

## 0.9.0 (2027-01-01)

**First public release.** Use prodlift to estimate the impact of a product change or an advertising campaign, check whether the comparison is credible and see what it would take to break even.

```sh
python -m pip install prodlift==0.9.0
```

[First report](https://klipbn.github.io/causal_inference_prodlift/install.html) · [Первый отчёт](https://klipbn.github.io/causal_inference_prodlift/ru/install.html) · [Examples](https://github.com/klipbn/causal_inference_prodlift/tree/v0.9.0/examples) · [API compatibility](https://klipbn.github.io/causal_inference_prodlift/api-stability.html)

### Try it on a rollout

In the offline delivery example, the estimated increase is **7.66 orders per city per week**. The 95% interval runs from 7.15 to 8.18. Expanding to 300 cities would take 9.62 extra orders per city per week to break even. The report shows why the recommendation is to stop, which assumptions matter and how the alternative estimates compare.

### What you can analyze

- **Product rollouts.** Estimate staggered adoption with difference-in-differences. Check cohort composition, pre-trend power and sensitivity to departures from parallel trends. Compare regions with synthetic controls or examine interrupted time series and forecasts.
- **Experiments.** Analyze means, ratios and quantiles from rows or supported summaries. Account for clustered assignment, sequential monitoring, multiple comparisons and covariates. Generate SQL for ClickHouse, DuckDB, PostgreSQL and YQL.
- **Advertising and marketplaces.** Plan switchbacks and geographic experiments. Examine spillovers, shared budgets and sales displaced from other channels.
- **Observational studies.** Assess overlap and sensitivity to hidden confounding. Check adjustment sets, discontinuities, instruments and weak identification. Explore heterogeneous effects with S, T, X, R and DR learners and evaluate targeting policies.
- **Longer horizons.** Account for delayed conversions and incomplete follow-up, study mediation and quantile effects, and decompose changes with LMDI, Kitagawa and Shapley methods.

### Reproduce a result

Python 3.11–3.15 passed the test matrix. The core uses NumPy, pandas and SciPy. Save a study protocol, inspect historical placebos and share an English or Russian HTML report or replayable JSON. The package includes loaders for 12 checksum-verified public datasets, six simulation designs, optional integrations and a local MCP server.

The [method directory](https://klipbn.github.io/causal_inference_prodlift/methods/index.html) lists evidence levels and assumptions. The [independent audit](https://klipbn.github.io/causal_inference_prodlift/evidence/audit.html) covers all 36 certified entries. See the [simulation results](https://klipbn.github.io/causal_inference_prodlift/evidence/coverage.html) for coverage and failure cases.

### Known limitations

- **Fixed effects (T2.1).** Very large shifts relative to within-group variation can change numerical rank. Center the data before aggregation and check the precision warnings.
- **Switchbacks (T7.3).** With one market and 12 blocks, the carryover test had 8.65% power under random assignment and 0% under balanced assignment. A negative result cannot rule out carryover. The method remains experimental.
- **Entropy balancing (T8.3).** On NSW data, the estimate differs by 0.000544 from a reference using a single-precision treated mean. An independent double-precision solution agrees within 0.00000001.
- **Small samples.** Exact inference for unequal clusters assumes complete randomization and a constant additive effect. Reports warn when calibration is uncertain. A depth-two targeting tree may miss narrow segments.
- **Large panels.** Peak memory can exceed five times the input size. At 20 million rows, panel construction and group-time DiD suggest aggregation before large allocations.
- **Optional dependencies.** Two upstream advisories affect Pillow and LightGBM. The reviewed code paths do not evaluate expressions on supplied images or import external models. See the [security assessment](https://klipbn.github.io/causal_inference_prodlift/evidence/security.html) for scope and precautions.
