# When to use another package

Choose by the step that could change your decision. For example, if a survey
samples schools and then pupils, treating each pupil as an independent rollout
unit can make the interval too narrow.

The first link in each row gives the latest stable PyPI version on the check
date (UTC). The second gives the authors’ release notes. These are documented
capabilities, with no head-to-head accuracy or speed measurements.

| Python package | Checked | Change in this release | When to go beyond prodlift |
| --- | --- | --- | --- |
| [StatsPAI 1.69.0](https://pypi.org/project/StatsPAI/1.69.0/) | 2026-12-31 | The [1.69.0 changelog](https://github.com/brycewang-stanford/StatsPAI/blob/a30769d78d0d9ea23f267732a897221995560296/CHANGELOG.md) describes corrected fits for constrained GLMs with large offsets. | Use StatsPAI when an analysis calls for constraints on regression coefficients. The prodlift regression interface focuses on estimating treatment contrasts. |
| [diff-diff 4.5.0](https://pypi.org/project/diff-diff/4.5.0/) | 2026-12-31 | [Release notes](https://github.com/igerber/diff-diff/releases/tag/v4.5.0) describe when WooldridgeDiD withholds standard errors for a single cluster on one side and an exception for certainty survey units. | For survey DiD, check how the sampling design treats those units. The prodlift DiD interface has no certainty-unit setting. |
| [CausalPy 0.9.0](https://pypi.org/project/CausalPy/0.9.0/) | 2026-12-31 | [Release notes](https://github.com/pymc-labs/CausalPy/releases/tag/0.9.0) introduce the `PanelRegression` experiment for fixed effects estimation. | For panel regressions with fixed effects in CausalPy, use `PanelRegression` directly. The prodlift CausalPy bridge covers synthetic control. |
| [DoWhy 0.14](https://pypi.org/project/DoWhy/0.14/) | 2026-12-31 | [Release notes](https://github.com/py-why/dowhy/releases/tag/v0.14) add a decision tree option to the GOOD set of graphical causal model classifiers. | Use DoWhy directly to tune classifier selection. The prodlift bridge exposes refutation and shift attribution with a narrower set of controls. |
| [GeoLift 1.0.1](https://pypi.org/project/GeoLift/1.0.1/) | 2026-12-31 | The [first Python release](https://github.com/facebookincubator/GeoLift/releases/tag/v1.0.1) supports declaring a geographic holdout through Meta’s Study Declaration API and analysing daily geographic outcomes. | Use GeoLift to register the holdout on Meta. The prodlift geo tools design and analyse experiments locally. |

## Сравнение по задачам

Дата проверки и ссылки на версии и изменения приведены в соответствующих строках таблицы.

- **StatsPAI** поддерживает ограничения на коэффициенты регрессии. В версии 1.69.0 исправлены ошибки при больших смещениях в обобщённых линейных моделях.
- **diff-diff** стоит проверить для DiD на данных опросов, если часть единиц попадает в выборку с вероятностью один. В prodlift это условие не задаётся.
- **CausalPy** предлагает `PanelRegression` для панельной регрессии с фиксированными эффектами. Мост prodlift работает с синтетическим контролем.
- **DoWhy** даёт больше контроля над выбором классификатора при анализе причин сдвига распределения.
- **GeoLift** нужен для регистрации географической контрольной группы в Meta. В prodlift планирование и анализ выполняются локально.
