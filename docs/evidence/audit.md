# Blind recalculation

On 2026-12-31 all 36 certified methods passed the comparisons below.
Seventeen also passed on five generated tables outside the golden suite.
These checks cover specified statistics on fixed inputs. They cannot verify
identification assumptions or establish repeated-sample coverage.

## Reproduce the audit

From the repository root, run the following commands.

```sh
uv sync --locked --group reference
make audit
```

The CI data job runs this command separately. A missing dataset fails the run.
The first run needs access to ten public datasets unless the verified cache
is populated. The ordinary fast suite checks the method list offline.

Ten groups of calculations were completed in separate working directories.
Each final session received study definitions and input tables without the
library, production source, reference answers or scoring code. Four groups
were run again in fresh sessions. One search had exposed a published example,
one group needed accessible sources, and two analyses required more precise
specifications of the density variance and the CR1 degrees of freedom.
The replacement sessions received no previous answers. Only the final
calculations enter the counts.

Each directory under `tests/audit/blind/` contains the question in `study.txt`,
source notes in `references.json` and `formulas.md`, a standalone calculation in
`reference.py` and the original numeric vector per method in `results.json`.
The scripts retain the independent mathematics with formatting, type annotations
and a common callable entry point. Only the input preparation uses the prodlift
data loader. It writes temporary CSVs and generates the additional trial,
panel, instrument, observational and donor tables with seed 20261231.
The tests replay each transcript and compare the public calls in
`tests/audit/calls.py` with both the replay and the frozen output.

Source access varied. Some sessions consulted preprints, working papers or
official documentation in place of the journal text. The trial group could
not directly verify several original articles or the ranking documentation
and used the specified definitions. See each group's source notes for the
scope of direct verification and [security and provenance](security.md)
for the separate license review.

## Results

The value shown is the first independent statistic, rounded for display.
Each error column gives the largest absolute difference over the full vector,
including any standard errors or interval endpoints. A dash means no second
study. The test applies the tolerance to each unrounded element separately.

| Method | Input and statistics | First value | Max error | New data error |
|---|---|---:|---:|---:|
| `design.srm` | 50,000 vs 50,700, Pearson p | 0.027391897 | 1.39e-17 | — |
| `did.att_gt` | mpdta, exposed-cell ATT | -0.039763626 | 0 | 0 |
| `did.bacon` | castle, 3 weights, 3 contrasts and total | 0.89880884 | 8.33e-17 | — |
| `did.etwfe` | mpdta, Gaussian ATT | -0.047709918 | 3.92e-15 | — |
| `did.honest` | ehec, 4 bounds, 7 slopes and SEs | 0.025971429 | 0.000135 | — |
| `did.imputation` | mpdta, imputed ATT | -0.047709918 | 8.24e-15 | 8.88e-16 |
| `did.interaction_weighted` | mpdta, 7 slopes and post mean | 0.0033063567 | 2.3e-15 | — |
| `did.stacked` | mpdta, 2 slopes and pooled post | -0.0095205259 | 9.44e-16 | — |
| `did.twfe` | mpdta, slope and CR1 SE | -0.036548937 | 2.29e-16 | 1.78e-15 |
| `did.two_by_two` | mpdta, 2006 cohort vs never | -0.004594607 | 6.94e-18 | — |
| `experiment.cace` | NSW, Wald contrast | 1794.3424 | 0 | 0 |
| `experiment.cluster` | NSW, difference and CR1 SE | 1794.3424 | 4.55e-13 | 1.47e-15 |
| `experiment.cuped` | NSW, pooled baseline adjustment | 1747.134 | 4.55e-13 | 6.66e-15 |
| `experiment.mean` | NSW, difference and Welch SE | 1794.3424 | 1.14e-13 | 0 |
| `experiment.ratio` | NSW, difference of ratios of sums | 162.198 | 5.68e-14 | 0 |
| `explain.kitagawa` | Two groups, mix and rate | 0.038 | 0 | — |
| `explain.lmdi` | Three product contributions | 19.896796 | 1.42e-14 | — |
| `explain.shapley` | Three product contributions | 19.933333 | 1.78e-15 | — |
| `iv.anderson_rubin` | Card, both HC1 endpoints | 0.03109829 | 8.88e-16 | 1.33e-15 |
| `iv.effective_f` | Card, HC1 F | 16.515286 | 1.03e-13 | 5.68e-13 |
| `iv.liml` | Card, slope and HC0 SE | 0.12416424 | 4.84e-11 | 4.44e-16 |
| `iv.tsls` | Card, slope and HC0 SE | 0.12416424 | 4.84e-11 | 4.44e-16 |
| `obs.aipw` | NHEFS, ATE and SE | 3.3732646 | 7.38e-08 | 7.85e-13 |
| `obs.dml_irm` | SIPP, ATE and SE | 1734.5464 | 4.55e-13 | — |
| `obs.dml_plr` | SIPP, slope and SE | 5923.358 | 9.09e-13 | — |
| `obs.ipw` | NHEFS, Hájek ATE | 3.4405354 | 4.44e-16 | 2.22e-16 |
| `obs.regression` | NHEFS, standardized ATE | 3.435799 | 4.44e-15 | 3.55e-15 |
| `rdd.density` | Senate, standardized density jump | -1.2544286 | 9.55e-15 | — |
| `rdd.sharp` | Senate, conventional and corrected jumps | 7.4141307 | 7.82e-14 | — |
| `sens.evalue` | Risk ratio 3.9 and nearest limit 1.8 | 7.2630343 | 0 | — |
| `sens.ovb` | Darfur, slope, SE, robustness and partial R² | 0.097315819 | 2.78e-17 | — |
| `series.its` | Prop 99, 4 coefficients and HAC(2) SEs | 132.22579 | 1.07e-14 | — |
| `series.structural` | Prop 99, ATT, last forecast SE and log likelihood | -20.855724 | 3.55e-15 | — |
| `synth.sc` | Prop 99, post ATT | -19.51363 | 3.55e-15 | 4.44e-16 |
| `synth.sdid` | Prop 99, post ATT | -15.605398 | 1.95e-14 | 4e-15 |
| `uplift.qini` | NSW, normalized Qini and AUUC | -0.025297325 | 1.25e-16 | — |

The exact class uses relative error at most 1e-6. Absolute limits are
0.001 for SC and SDID effects and Honest DiD bounds, 0.0001 for fixed-bandwidth
sharp RD, 0.01 for structural ATT and forecast SE, and 0.001 for log likelihood.
The extra Honest DiD slopes and SEs use the exact class.

## Differences in definitions

- **Honest DiD.** The first independent fit used seven time contrasts
  after demeaning, with seven event coefficients. The library counts
  all eight time effects in CR1. A new independent calculation used
  that same specification (K = 15, N = 344) and the contrast of changes
  since 2013. The test passes the original event covariance to the
  public estimator. At horizon zero and curvature bounds of 0 and 0.01,
  the maximum endpoint difference was 0.000135.
- **AIPW.** The default ridge outcome learner gave 3.395786 on NHEFS.
  The study requires separate OLS fits and an unpenalized logistic propensity,
  one full sample and no trimming. With these explicit learners the public
  ATE is 3.373265. The default estimate is outside this comparison.
- **Event averages.** The interaction-weighted study gives each post
  horizon equal weight after combining cohorts within a horizon. The stacked
  study checks the separately fitted pooled coefficient in a balanced
  three-period window. Unequal exposure counts can change the former average.
- **Density and IV.** The density statistic uses a joint empirical CDF
  influence variance over all margins. A conditional or jackknife statistic
  answers a different question. Both IV designs are exactly identified,
  so agreement between LIML and 2SLS says nothing about overidentification.
- **Ordering and sign.** Kitagawa returns rate before mix. The adapter
  selects by label in study order. Reversing the mix subtraction in the
  library changed +0.038 to −0.038 and failed the comparison by 0.076.
  The original subtraction was restored.

No estimator or tier changed. Large shifts near floating-point resolution
can still remove a regressor with multiple fixed effects (T2.1).
The [one-market carryover power limit](switchback-power.md) (T7.3) and
[entropy balance precision discrepancy](entropy-precision.md) (T8.3)
remain outside these certified comparisons.
