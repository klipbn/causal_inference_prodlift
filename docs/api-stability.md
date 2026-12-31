# API compatibility for 0.9.0

Install this checkout from source until publication. The rules below apply
to 0.9.0 and subsequent 0.x releases. They make no commitment to a 1.0 date
or feature set.

## What callers can rely on

Use names in `prodlift.__all__`, follow exported modules through their
own `__all__` and use public constructors, fields, properties and methods.
This includes `options.lang` and the documented collection operations.
Use `prodlift.method(id).tier` to check an estimator before adopting it.

* Stable interfaces include the data contracts, results and non-experimental
  methods. The registry's validated and certified tiers describe evidence.
  Neither guarantees that assumptions hold on your data.
* Experimental methods and their dedicated outputs can change between minor
  releases. Review the release notes before upgrading. An experimental
  method appearing in the snapshot still has experimental status.
* Direct imports from implementation files, private names, incidental imports
  and the low-level `core` and `stats` namespaces are outside this guarantee.
  The snapshot also tracks low-level definitions for internal review.

Removing or renaming a stable name, rejecting a previously valid call,
changing a default, estimand, unit or result meaning, removing fields or
breaking existing JSON readers requires a migration. Warn with
`DeprecationWarning` at the caller, document the replacement and earliest
removal in the release notes and support both forms for two minor versions.
For example, a warning introduced in 0.9 stays through 0.10, with removal
possible in 0.11. Optional keywords preserving existing calls are additive.
Document numerical corrections and their impact even when signatures stay
unchanged. Keep reading the 0.1.0.dev0 Effect fixture.

Support at least the three latest stable Python minor versions. The 0.9.0
matrix covers CPython 3.11–3.15. Optional integrations can have narrower
dependency ranges. Announce retirement of older interpreters two minor
releases ahead.

## Review against design §9

Compare {download}`design §9 <../agent-plan/design.md>` with the
{download}`0.9.0 signatures <../tests/api.txt>`. The ranges below refer to
the source lines of these two files. All listed entry points exist.
Use keyword arguments after the input for portability. Several functions
also accept positional arguments, marked `POSITIONAL_OR_KEYWORD`.
Only pass `seed` and `level` when listed. Some diagnostics inherit the input
interval or have no sampling step. The usual defaults are 0 and 0.95.
Defaults use JSON scalars, parentheses denote tuples and `<factory>`
creates a fresh default.

| Design lines | Snapshot lines | Call and result differences |
| --- | --- | --- |
| 286–297 | 587–604 | All 15 DiD functions retain the named inputs. Imputation also accepts bands and balance horizon. Bacon, honest and pretrend power omit the common inference arguments. |
| 298–303 | 899–909 | All 11 synthetic methods retain their tuning parameters. Multi-outcome returns EffectTable. SC adds an AR bound, SDID adds weight switches and draws, factor adds draws. |
| 304–306 | 743–745 | ITS and counterfactual follow the outline. Structural uses level for the model and confidence for interval coverage. |
| 307–312 | 606–620 | Analyze accepts positional adjustment and sequential flags plus primary outcomes. Per-metric estimators add variant selection where applicable, cluster and quantile add draws, sequential adds monitoring controls and budget split accepts spend. Shrinkage takes effects alone. |
| 313–317 | 581–585 | Power functions expose history and distribution settings. SRM adds alpha, AA accepts positional draws and backtest adds parameters, jobs, history and unit controls. |
| 318–325 | 895–897, 641–648 | Switchback adds assignment and schedule controls. Geo design adds search limits, lift accepts method parameters, trimmed match accepts trim. Exposure adds contrast and draws. Two-stage returns EffectTable. |
| 326–332 | 681–690, 737–741 | Entropy balance defaults to ATT. Match can return a design DataFrame. AIPW preserves five folds and repeats. DML uses clip where applicable. Negative control adds estimator and reference. OVB and E-value keep their named results. DML OVB, Rosenbaum and tipping point return DmlBound, Rosenbaum and TippingPoint. |
| 333–338 | 698–703, 653–659 | Sharp and fuzzy default to order one, kink to two. Local randomization allows automatic window choice and uses reps. Density and placebo cutoffs accept h and donut respectively. IV adds robustness, exclusion and model controls where applicable. |
| 339–344 | 936–942 | Learner and select expose repeats and trim. Gates adds repeats and rate adds draws. Qini, policy and segments retain the named inputs. Learner uses propensity, observational estimators use propensity_model. |
| 345–353 | 670–677, 695–696, 629–632 | Both maturity forms, PPI and surrogate index keep the stated names. Mediation adds fitting and resampling controls. QTE returns EffectTable for multiple quantiles. All four explanations return Contributions, with permutations and alpha for segments. Pool takes effects and method. |
| 354–358 | 518–531 | Graph supports latent and isolated nodes, all six listed methods, check_adjustment and a module-level test. |

For the small results in design lines 360–374, use `summary(lang)` on
Policy, Maturity and Contributions. HonestResult, OvbResult, EValue,
IntervalSet, Curve, UpliftModel, SwitchbackDesign and GeoDesign expose data
directly without that common method. Curve exposes `n`, `qini`, `uplift`,
`qini_auc`, `uplift_auc` and `auuc` in place of generic x, y and area
(snapshot lines 45–51). The other listed fields and predict/assign methods
are present.

## Reviewing a change

Run `python -m pytest -q tests/test_api.py` in the synced environment.
A mismatch reports the qualified name and both contracts. Inspect
`python -m tools.api_snapshot` and review the diff before replacing
`tests/api.txt`. Updating the baseline requires an explicit compatibility
decision. A passing snapshot cannot detect a change in statistical meaning.
