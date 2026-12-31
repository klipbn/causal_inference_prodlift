# Changelog

## 0.9.0 (2026-12-31)

- Added the Python package for Python 3.11 and later.
- Validate panels, trials, cross-sections and time series before estimation. Report results and checks in English or Russian, with JSON replay.
- Load 12 checksum-verified public datasets and run six seeded simulation designs with serial or parallel coverage checks.
- Added weighted regression, instrumental variables, fixed effects, logistic regression, simplex optimization, resampling, sequential inference and state-space forecasting.
- Known limitation (T2.1) — extremely different scales of absorbed effects and within-group variation can affect numerical rank. Regression diagnostics flag the risk.
- Estimate staggered changes with 11 difference-in-differences estimators. Inspect cohort composition, pre-trend power, comparison weights and Honest DiD sensitivity intervals.
- Added synthetic controls, synthetic difference-in-differences, low-rank panels, interrupted time series and forecast checks. Reports include the inference method and the smallest attainable p-value.
- Refit donor selection for placebo tests. Flag limited donor pools and treating an uncontrolled time series as a forecast.
- Added a study protocol with a tamper-evident journal, historical checks of the complete selection procedure, refutations, net impact on related outcomes, decision simulations and standalone bilingual reports.
- Analyze randomized experiments from rows or mergeable summaries, including ratio metrics, covariate adjustment, clustered assignment, exposure, sequential monitoring and multiple comparisons. Generate SQL for ClickHouse, DuckDB, PostgreSQL and YQL.
- Plan and analyze switchbacks, geographical experiments, network spillovers and shared-budget experiments. Measure net impact after substitution and estimate effects under random rollout order.
- Known limitation (T7.3) — with one market and 12 blocks, the carryover test has low power. Its experimental result cannot establish the absence of carryover.
- Assess overlap, adjust for self-selection, estimate effects with doubly robust methods and quantify sensitivity to unmeasured confounding. Observational estimates carry an association label until sensitivity checks support a conditional claim.
- Known limitation (T8.3) — the NSW entropy-balancing estimate differs by 0.000544 from the reference using a single-precision treated mean. An independent double-precision solution agrees within 0.00000001.
- Added local regression discontinuity estimates, density checks, instrumental-variable estimators and Anderson–Rubin confidence sets. Reports explain the affected population and flag weak instruments before any decision.
- Train S, T, X, R and DR learners. Evaluate uplift rankings and compare constrained targeting with contacting everyone or nobody. A depth-two policy tree may miss narrow segments. The optional forest bridge supports EconML.
- Estimate delayed outcomes, account for incomplete follow-up, study mediation and compare outcome quantiles. Break down changes into arithmetic contributions with LMDI, Kitagawa and Shapley decompositions.
- Check adjustment sets, graph implications and collider bias. Added optional integrations for model validation, causal forests, synthetic controls, graph discovery and marketing mix calibration. Independent comparisons cover five public datasets.
- Shipped a searchable bilingual guide, eight executable tutorials, method pages generated from the registry, reproducible evidence tables, a local analysis skill and a directory-scoped stdio MCP server.

- Rechecked all certified methods against independent calculations. See the audit and security notes in the documentation.
- The optional environment includes two upstream advisories in Pillow and LightGBM. The reviewed library paths do not import arbitrary models or evaluate expressions on supplied images. See SECURITY.md for the scope and precautions.
- For unequal clusters, the small-sample procedure now combines Webb and exact randomization inference when enumeration is feasible. The exact calculation assumes complete randomization and a constant additive effect. The report warns when calibration is uncertain.
- Large panels can exceed five times the input size in memory. Panel construction and group-time DiD warn about aggregation before allocating large intermediates at 20 million rows.
