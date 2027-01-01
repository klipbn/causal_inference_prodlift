# Changelog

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
