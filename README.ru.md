# prodlift

[English](README.md) · [Документация](https://klipbn.github.io/causal_inference_prodlift/ru/index.html) · [PyPI](https://pypi.org/project/prodlift/) · [Изменения](CHANGELOG.md) · [Лицензия MIT](LICENSE)

**Библиотека причинного анализа на Python для продуктовой и рекламной аналитики.** Сколько заказов принёс запуск? Окупились ли расходы? С prodlift можно выбрать группу сравнения, проверить метод на данных до запуска и показать в отчёте оценку эффекта, её неопределённость и допущения.

В [симуляции запуска доставки](examples/geo_launch.py) прирост составил **7,66 заказа в неделю на город**. Для окупаемости нужно **9,62**. Даже верхняя граница 95%-го интервала (8,18) ниже этого порога. [Повторите расчёт](https://klipbn.github.io/causal_inference_prodlift/ru/install.html) со своими расходами и маржой.

## Установка

Для базовой версии нужны Python 3.11 или новее, NumPy, pandas и SciPy.

```sh
python -m pip install prodlift
```

## Первый отчёт на открытых данных

**Снизились ли продажи сигарет в Калифорнии из-за Proposition 99?** В [примере](examples/quickstart.py) метод синтетической разности разностей сравнивает Калифорнию со взвешенным средним по другим штатам. При первом запуске библиотека скачивает открытый CSV и проверяет контрольную сумму SHA-256. В столбце `start` указан первый год действия меры (1989), у остальных штатов стоит ноль.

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

Откройте `report.html`. По оценке метода продажи снизились **на 15,6 пачки на человека в год**. **95%-й интервал от −47,4 до +16,2** включает ноль. С данными совместимы и снижение, и отсутствие изменений, и рост.

Метод предполагает, что без этой меры продажи в Калифорнии и во взвешенной контрольной группе следовали бы параллельным трендам. Событие, затронувшее только Калифорнию, могло нарушить это условие. Десять прогонов на истории дают лишь грубую оценку частоты ложных срабатываний.

## Как выбрать метод

| Условия исследования | С чего начать | Что проверить |
| --- | --- | --- |
| Рандомизированный A/B-тест | `experiment.mean` | Участников распределяли независимо друг от друга? |
| Поэтапный запуск | `did.att_gt` | Без запуска тренды были бы параллельными? |
| Запуск в одном регионе | `synth.sdid` | Насколько близки траектории до запуска? |
| Чередование условий на одном рынке | `switchback.effect` | Сохраняется ли влияние предыдущего условия в следующем периоде? |

В [руководстве по выбору метода](docs/ru/choose.md) и [примерах](docs/ru/recipes.md) разобраны общий бюджет, переток продаж и задержка конверсий.

### Как проверяли методы

Методы уровня `validated` прошли проверки на симуляциях. Для `certified` мы дополнительно сверили результаты с эталонами. Результаты `experimental` используйте для разведочного анализа. Выполнение допущений на ваших данных нужно обосновать отдельно. См. [аудит](docs/evidence/audit.md) и [покрытие интервалов](docs/evidence/coverage.md).

<details>
<summary>Открыть полный реестр методов с типами данных и уровнями проверки</summary>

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

</details>

## Для участников проекта

Прочитайте [план проекта](agent-plan/README.md) и [правила совместимости API](docs/api-stability.md). До версии 1.0 интерфейс может меняться. Чтобы запустить оба примера из исходников, выполните команды с uv в корне репозитория.

```sh
uv sync --locked --no-default-groups
uv run --no-sync python examples/quickstart.py
uv run --no-sync python examples/geo_launch.py
```

После изменения реестра обновите обе таблицы командой `uv run --no-sync python tools/update_readme.py`.
