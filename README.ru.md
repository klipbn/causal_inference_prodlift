# prodlift

[English](README.md) · [План проекта](agent-plan/README.md)

Выросли ли продажи после запуска настолько, чтобы окупить расходы? prodlift помогает выбрать группу сравнения, проверить метод на истории до запуска и показать в отчёте эффект, неопределённость и допущения для решения.

## Запуск из рабочей копии

До публикации 0.9.0 установите prodlift из исходников. См. [правила совместимости API](docs/api-stability.md).

Из корня репозитория установите локальный пакет и зависимости из lock-файла. Нужны uv и Python 3.11–3.15. Первый пример скачивает открытый CSV и проверяет контрольную сумму.

```sh
uv sync --locked --no-default-groups
uv run --no-sync python examples/quickstart.py
uv run --no-sync python examples/geo_launch.py
```

## Как изменились продажи сигарет после принятия Proposition 99 в Калифорнии?

[Первый пример](examples/quickstart.py) сравнивает годовые продажи в пачках на человека в Калифорнии со взвешенным средним по другим штатам. Первый год действия меры — 1989. У штатов без вмешательства стоит ноль.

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

Откройте `report.html`. Интервал включает ноль. Метод предполагает, что без этой меры взвешенные тренды остались бы параллельными. Событие, затронувшее только Калифорнию, могло нарушить это условие. Десять прогонов на истории дают лишь грубую оценку частоты ложных срабатываний.

[Пример поэтапного запуска](examples/geo_launch.py) создаёт отчёт `geo_launch.html` на русском. В симуляции дополнительные заказы за 26 недель не покрывают условные расходы в 9 млн рублей. При другой марже или сроке решение может измениться.

## Методы в реестре

Уровень отражает объём проверок. Для validated проверено покрытие интервалов в симуляциях, для certified есть ещё и сверка с эталонами. Результаты experimental используйте для разведочного анализа. Даже для certified нужно обосновать выбор контрольной группы, если метод её требует.

<!-- methods -->
| Метод | Вход | Уровень |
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

После изменения реестра обновите обе таблицы командой `uv run --no-sync python tools/update_readme.py`.
