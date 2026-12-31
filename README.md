# prodlift

[Русский](README.ru.md) · [Project plan](agent-plan/README.md)

Did a rollout change sales enough to cover its cost? prodlift helps you choose a comparison, test it on pre-launch history and report the effect, uncertainty and assumptions behind a decision.

## Run from a checkout

Until 0.9.0 is published, install prodlift from source. See the [API compatibility policy](docs/api-stability.md).

From the repository root with uv and Python 3.11–3.15, install the locked dependencies and local package. The first example downloads a checksum-verified public CSV.

```sh
uv sync --locked --no-default-groups
uv run --no-sync python examples/quickstart.py
uv run --no-sync python examples/geo_launch.py
```

## Did cigarette sales change after California's Proposition 99?

The [quickstart](examples/quickstart.py) compares annual packs per capita in California with a weighted combination of other states. The first affected year is 1989. Zero marks untreated states.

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

Open `report.html`. The interval includes zero. The comparison assumes weighted trends would have remained parallel without the policy. A California-specific shock could invalidate it. Ten historical runs give only a rough check of false positives.

[Geo launch](examples/geo_launch.py) writes a Russian report to `geo_launch.html`. In this simulated staged rollout the extra orders do not cover the assumed cost of 9 million RUB over 26 weeks. Changing the margin or horizon can change that decision.

## Registered methods

Tiers describe test evidence. Coverage simulations support validated methods. Certified methods also have reference comparisons. Treat experimental results as exploratory. Even a certified method needs a credible comparison group where required.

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

Refresh both tables after registry changes with `uv run --no-sync python tools/update_readme.py`.
