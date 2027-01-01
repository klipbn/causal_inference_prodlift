# prodlift

[Русский](README.ru.md) · [Documentation](https://klipbn.github.io/causal_inference_prodlift/) · [PyPI](https://pypi.org/project/prodlift/) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)

**Causal inference for product and advertising decisions in Python.** How many orders did a rollout add? Did they cover its cost? With prodlift you can choose a comparison, test it on pre-launch data and report the estimated effect, its uncertainty and the assumptions behind it.

In a [simulated delivery rollout](examples/geo_launch.py), the estimate is **7.66 extra orders per city per week**. Breaking even takes **9.62**. Even the upper end of the 95% interval (8.18) falls short. [Try the example](https://klipbn.github.io/causal_inference_prodlift/install.html) with your own costs and margins.

## Install

The core package requires Python 3.11 or later, NumPy, pandas and SciPy.

```sh
python -m pip install prodlift
```

## First report on public data

**Did California's Proposition 99 reduce cigarette sales?** This [example](examples/quickstart.py) uses synthetic difference-in-differences to compare California with a weighted combination of other states. The first run downloads a public CSV and verifies its SHA-256 checksum. In `start`, 1989 marks the first year of the policy and zero marks states without it.

```python
import prodlift as lift

df = lift.data.load("prop99")
df["start"] = (df.State == "California").astype(int) * 1989
panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="start")
study = lift.Study(panel, question="California Proposition 99", assignment="single_event")
study.plan()
study.declare("synth.sdid")
result = study.run()
study.refute()
study.report("report.html", format="html")
```

Open `report.html`. The estimate is **15.6 fewer packs per person per year**, with a **95% interval from −47.4 to +16.2**. The interval includes zero, so the data are consistent with a decrease, no change or an increase.

The comparison assumes that without the policy, sales in California and the weighted control would have followed parallel trends. A shock unique to California could break that assumption. Ten historical runs give only a rough check of false positives.

## Choose a method

| Study design | Starting point | What to check |
| --- | --- | --- |
| Randomized A/B test | `experiment.mean` | Were users assigned independently? |
| Staggered rollout | `did.att_gt` | Would trends have been parallel without the rollout? |
| One treated region | `synth.sdid` | How well did the control match before launch? |
| A market switching between conditions | `switchback.effect` | Does the previous condition still affect the next block? |

See the [selection guide](docs/choose.md) and [recipes](docs/recipes.md) for shared budgets, displaced sales and delayed conversions.

### How methods are tested

`validated` methods have passed simulation checks. For `certified` methods we also compare results with reference values. Use `experimental` results for exploration. These checks cannot establish that the assumptions hold for your data. See the [audit](docs/evidence/audit.md) and [coverage results](docs/evidence/coverage.md).

<details>
<summary>Browse the full registry by method, input and evidence tier</summary>

<!-- methods -->
| Method | Input | Tier |
| --- | --- | --- |
| `bridge.causal_learn.pc` | DataFrame | experimental |
| `bridge.causalml.tree` | CrossSection | validated |
| `bridge.causalpy.synthetic_control` | Panel | validated |
| `bridge.crosscheck` | Effect | experimental |
| `bridge.dowhy.attribute` | DataFrame | experimental |
| `bridge.dowhy.refute` | Effect | experimental |
| `bridge.mmm.lift_tests` | Effect | validated |
| `bridge.mmm.roi_prior` | Effect | validated |
| `bridge.pyfixest.feols` | DataFrame | validated |
| `bridge.stochtree.bcf` | CrossSection | validated |
| `dag.test` | Graph | validated |
| `decide.money` | Effect | validated |
| `decide.verdict` | Effect | validated |
| `design.aa` | Trial | validated |
| `design.backtest` | Panel | validated |
| `design.mde` | Trial | validated |
| `design.sample_size` | Trial | validated |
| `design.srm` | Trial | certified |
| `did.att_gt` | Panel | certified |
| `did.bacon` | Panel | certified |
| `did.continuous` | Panel | experimental |
| `did.etwfe` | Panel | certified |
| `did.honest` | Effect | certified |
| `did.imputation` | Panel | certified |
| `did.interaction_weighted` | Panel | certified |
| `did.lp` | Panel | validated |
| `did.pretrend_power` | Effect | validated |
| `did.stacked` | Panel | certified |
| `did.staggered_random` | Panel | validated |
| `did.switchers` | Panel | validated |
| `did.triple` | Panel | validated |
| `did.twfe` | Panel | certified |
| `did.two_by_two` | Panel | certified |
| `experiment.budget_split` | Trial | validated |
| `experiment.cace` | Trial | certified |
| `experiment.cannibalization` | Trial | validated |
| `experiment.cluster` | Trial | certified |
| `experiment.cupac` | Trial | validated |
| `experiment.cuped` | Trial | certified |
| `experiment.holdout` | Trial | validated |
| `experiment.interaction` | Trial | validated |
| `experiment.mean` | Trial | certified |
| `experiment.quantile` | Trial | validated |
| `experiment.ratio` | Trial | certified |
| `experiment.sequential` | Trial | validated |
| `experiment.shrinkage` | EffectTable | validated |
| `experiment.stratified` | Trial | validated |
| `explain.kitagawa` | DataFrame | certified |
| `explain.lmdi` | DataFrame | certified |
| `explain.segments` | DataFrame | validated |
| `explain.shapley` | dict | certified |
| `geo.design` | Panel | validated |
| `geo.lift` | Panel | validated |
| `geo.tbr` | Panel | validated |
| `geo.trimmed_match` | Trial | validated |
| `interference.exposure` | CrossSection | validated |
| `interference.two_stage` | CrossSection | validated |
| `iv.anderson_rubin` | CrossSection | certified |
| `iv.dml_iivm` | CrossSection | validated |
| `iv.dml_pliv` | CrossSection | validated |
| `iv.effective_f` | CrossSection | certified |
| `iv.liml` | CrossSection | certified |
| `iv.shift_share` | CrossSection | experimental |
| `iv.tsls` | CrossSection | certified |
| `longterm.maturity` | DataFrame | validated |
| `longterm.ppi` | Trial | validated |
| `longterm.surrogate_index` | Trial | experimental |
| `mediation.natural` | CrossSection | validated |
| `meta.pool` | EffectTable | validated |
| `obs.aipw` | CrossSection | certified |
| `obs.cbps` | CrossSection | experimental |
| `obs.dml_irm` | CrossSection | certified |
| `obs.dml_plr` | CrossSection | certified |
| `obs.entropy_balance` | CrossSection | validated |
| `obs.ipw` | CrossSection | certified |
| `obs.match` | CrossSection | validated |
| `obs.negative_control` | CrossSection | validated |
| `obs.regression` | CrossSection | certified |
| `obs.tmle` | CrossSection | validated |
| `qte.changes_in_changes` | Panel | validated |
| `qte.effect` | CrossSection | validated |
| `rdd.density` | CrossSection | certified |
| `rdd.fuzzy` | CrossSection | validated |
| `rdd.kink` | CrossSection | experimental |
| `rdd.local_randomization` | CrossSection | validated |
| `rdd.placebo_cutoffs` | CrossSection | validated |
| `rdd.sharp` | CrossSection | certified |
| `refute.run` | Effect | validated |
| `sens.dml_ovb` | Effect | validated |
| `sens.evalue` | Effect | certified |
| `sens.ovb` | LinearFit | certified |
| `sens.rosenbaum` | Effect | validated |
| `sens.tipping_point` | Effect | validated |
| `series.counterfactual` | Series | validated |
| `series.its` | Series | certified |
| `series.structural` | Series | certified |
| `sim.coverage` | Simulated | validated |
| `sim.cross_section` | CrossSection | experimental |
| `sim.market` | Trial | experimental |
| `sim.panel` | Panel | experimental |
| `sim.series` | Series | experimental |
| `sim.threshold` | CrossSection | experimental |
| `sim.trial` | Trial | experimental |
| `switchback.design` | Panel | validated |
| `switchback.effect` | Panel | validated |
| `switchback.randomization_test` | Panel | experimental |
| `synth.augmented` | Panel | validated |
| `synth.factor` | Panel | validated |
| `synth.forward` | Panel | validated |
| `synth.matrix_completion` | Panel | validated |
| `synth.multi_outcome` | Panel | validated |
| `synth.penalized` | Panel | validated |
| `synth.robust` | Panel | validated |
| `synth.sc` | Panel | certified |
| `synth.sdid` | Panel | certified |
| `synth.staggered` | Panel | validated |
| `synth.trop` | Panel | experimental |
| `uplift.gates` | CrossSection | validated |
| `uplift.learner` | CrossSection | validated |
| `uplift.policy` | CrossSection | validated |
| `uplift.qini` | CrossSection | certified |
| `uplift.rate` | CrossSection | validated |
| `uplift.segments` | CrossSection | validated |
<!-- /methods -->

</details>

## Contributing

Read the [project plan](agent-plan/README.md) and [API compatibility policy](docs/api-stability.md). The API can change before 1.0. To run both examples from a checkout with uv, start in the repository root.

```sh
uv sync --locked --no-default-groups
uv run --no-sync python examples/quickstart.py
uv run --no-sync python examples/geo_launch.py
```

After changing the registry, refresh both translations with `uv run --no-sync python tools/update_readme.py`.
