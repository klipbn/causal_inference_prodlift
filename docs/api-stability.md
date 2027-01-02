# API compatibility for 0.11.0

These rules apply to 0.11.0 and subsequent 0.x releases. For installation
and a working example, see [First report](install.md).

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
For example, a warning introduced in 0.10 stays through 0.11, with removal
possible in 0.12. Optional keywords preserving existing calls are additive.
Document numerical corrections and their impact even when signatures stay
unchanged. Keep reading the 0.1.0.dev0 Effect fixture.

Support at least the three latest stable Python minor versions. The 0.11.0
matrix covers CPython 3.11–3.15. Optional integrations can have narrower
dependency ranges. Announce retirement of older interpreters two minor
releases ahead.

## Changes since 0.10.0

Calls written for 0.10.0 still run, and no signature changed. JSON saved by
0.10.0 still loads.

| Call | What changed |
| --- | --- |
| `Panel` | Accepts exposure that begins switched on and later switches off, as in a switchback. In 0.10.0 this raised `NotIdentified`. |
| `rdd.density` | The status can be `pass`. `params["power"]` is a number, and `params["density"]` is new. |
| `synth.sdid`, `geo.lift` | SciPy 1.13 and 1.14 give the same results as later releases. On these two versions, estimates can move when past periods outnumber donors. |
| Texts in Russian | Numbers have a decimal comma. Read `absolute`, `se` and `params` instead of parsing the text. |

## Changes from 0.9.0 to 0.10.0

Calls written for 0.9.0 still run, except the threshold designs in the last
row. JSON saved by 0.9.0 still loads.

| Call | What changed |
| --- | --- |
| `did.switchers` | `horizon` defaults to the first full period. On panels without a partial launch period this is still 0. |
| `Study.report` | The suffix of `path` selects the format. In 0.9.0, `report("report.html")` saved Markdown. Pass `format="md"` to keep that. |
| `Study.refute`, `refute.run`, `bridge.dowhy.refute` | New optional keywords. `placebo_outcome` now works from a study, and `models` supplies client models for a replay. |
| `Effect.summary` | States the p-value when a method has no standard error. |
| `rdd.sharp`, `rdd.fuzzy`, `rdd.kink` | Refuse clustered data when the fit on one side cannot do without one of its clusters. In 0.9.0 the interval left out the noise of that cluster. |

Several methods return different estimates, intervals or claims for the same
data. The [release notes](https://github.com/klipbn/causal_inference_prodlift/blob/main/CHANGELOG.md)
list each numerical correction and who is affected.

## Review against design §9

Compare {download}`design §9 <../agent-plan/design.md>` with the
{download}`0.11.0 signatures <../tests/api.txt>`. The ranges below refer to
the source lines of these two files. All listed entry points exist.
Use keyword arguments after the input for portability. Several functions
also accept positional arguments, marked `POSITIONAL_OR_KEYWORD`.
Only pass `seed` and `level` when listed. Some diagnostics inherit the input
interval or have no sampling step. The usual defaults are 0 and 0.95.
Defaults use JSON scalars, parentheses denote tuples and `<factory>`
creates a fresh default.

| Design lines | Snapshot lines | Call and result differences |
| --- | --- | --- |
| 286–297 | 593–611 | All 15 DiD functions retain the named inputs. Switchers picks its horizon from the panel. Imputation also accepts bands and balance horizon. Bacon, honest and pretrend power omit the common inference arguments. |
| 298–303 | 911–921 | All 11 synthetic methods retain their tuning parameters. Multi-outcome returns EffectTable. SC adds an AR bound, SDID adds weight switches and draws, factor adds draws. |
| 304–306 | 754–756 | ITS and counterfactual follow the outline. Structural uses level for the model and confidence for interval coverage. |
| 307–312 | 613–627 | Analyze accepts positional adjustment and sequential flags plus primary outcomes. Per-metric estimators add variant selection where applicable, cluster and quantile add draws, sequential adds monitoring controls and budget split accepts spend. Shrinkage takes effects alone. |
| 313–317 | 587–591 | Power functions expose history and distribution settings. SRM adds alpha, AA accepts positional draws and backtest adds parameters, jobs, history and unit controls. |
| 318–325 | 907–909, 649–656 | Switchback adds assignment and schedule controls. Geo design adds search limits, lift accepts method parameters, trimmed match accepts trim. Exposure adds contrast and draws. Two-stage returns EffectTable. |
| 326–332 | 690–699, 748–752 | Entropy balance defaults to ATT. Match can return a design DataFrame. AIPW preserves five folds and repeats. DML uses clip where applicable. Negative control adds estimator and reference. OVB and E-value keep their named results. DML OVB, Rosenbaum and tipping point return DmlBound, Rosenbaum and TippingPoint. |
| 333–338 | 707–712, 662–668 | Sharp and fuzzy default to order one, kink to two. Local randomization allows automatic window choice and uses reps. Density and placebo cutoffs accept h and donut respectively. IV adds robustness, exclusion and model controls where applicable. |
| 339–344 | 953–959 | Learner and select expose repeats and trim. Gates adds repeats and rate adds draws. Qini, policy and segments retain the named inputs. Learner uses propensity, observational estimators use propensity_model. |
| 345–353 | 679–686, 704–705, 636–639 | Both maturity forms, PPI and surrogate index keep the stated names. Mediation adds fitting and resampling controls. QTE returns EffectTable for multiple quantiles. All four explanations return Contributions, with permutations and alpha for segments. Pool takes effects and method. |
| 354–358 | 524–537 | Graph supports latent and isolated nodes, all six listed methods, check_adjustment and a module-level test. |

All eleven small results in design lines 360–374 support
`summary(lang=None)`. See snapshot lines 28, 51, 111, 190, 252, 286,
595, 647, 661, 731 and 740. The listed fields and prediction and assignment
methods are present. For Curve (lines 45–55), `x` is the prefix count
(`n`) and `y` is incremental responses (`qini`). Both the observed
and perfect curves use counts on the horizontal axis. The dimensionless
`area` (`qini_auc`) divides their areas above random ranking, observed
over perfect. Use `uplift` and `uplift_auc` (also `auuc`) for the
separate uplift curve.

## Reviewing a change

Run `python -m pytest -q tests/test_api.py` in the synced environment.
A mismatch reports the qualified name and both contracts. Inspect
`python -m tools.api_snapshot` and review the diff before replacing
`tests/api.txt`. Updating the baseline requires an explicit compatibility
decision. A passing snapshot cannot detect a change in statistical meaning.
