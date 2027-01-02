# Ход работы над 0.9.0, 0.10.0 и 0.11.0

## Фаза 1. Каркас

✅ T1.1 — uv sync --locked на 3.11 и 3.15, make check build, twine и тест содержимого архивов прошли.
✅ T1.2 — actionlint и zizmor чисты, проверка публичности прошла 12 тестов. Локально Python 3.11–3.15 и минимальные зависимости на 3.11. Эталоны и покрытие проверяются в конце фазы.
✅ T1.4 — uv run pytest tests/core проверяет JSON, все пять Claim, оба языка и порог мощности. Мутация округления нарушила 5 тестов.
✅ T1.3 — Контракты данных. uv run --locked --group reference --with pyarrow pytest -q tests/core/test_contracts.py tests/coverage/test_contract_ratio.py tests/properties/test_contracts.py — 30 passed, make check.
✅ T1.5 — Реестр. uv run --locked --group reference pytest -q tests/test_layers.py tests/test_registry.py — 10 passed, make check.
✅ T1.7 — PRODLIFT_REQUIRE_DATA=1 uv run pytest tests/data tests/golden — 23 passed. Проверены 12 наборов и подмена данных в кеше.
✅ T1.6 — Симуляторы и лаборатория покрытия. uv run --locked --group reference pytest -q tests/coverage/test_sim.py tests/golden/test_sim_market.py tests/properties/test_sim_truth.py — 29 passed, make check.
✅ T1.8 — make check — 112, golden — 16, coverage-quick и coverage — по 13, build и public прошли. Эталоны пересчитаны отдельно на 3.12, совпали все 12 разделов. progress.py указал конец фазы.

## Итог фазы 1

- Реализованы контракты, Effect, реестр, 12 наборов данных, 6 генераторов и sim.coverage. Из 83 прикладных методов в этой фазе нет ни одного.
- Независимая приёмка f086773 прошла после исправления сортировки периодов и сохранения numpy.datetime64. Повторные строки Trial суммируются по unit, вопрос открыт в QUESTIONS.md.
- Чистый клон, PRODLIFT_REQUIRE_DATA=1, make check golden coverage-quick build public. Быстрые тесты — 128 за 33 с с проверкой типов. Эталоны — 16, покрытие — 13. Проверены Python 3.11–3.15 и нижние версии пакетов на 3.11.
- На 2 000 симуляций покрытие 94,7%, при заниженной SE — 79,95%. Для общего бюджета правда +1,77%, обычное сравнение +9,76%.
- Для проверки выполнить uv sync и make check. Пример с prop99 даёт 1 209 строк, дубликат показывает ключ и рекомендацию агрегировать.
- CI на Windows выявил системную кодировку при чтении golden.json. В bcc2ccb включено явное чтение UTF-8, 25 тестов с EncodingWarning как ошибкой и все проверки чистого клона прошли.

## Фаза 2. Движок

✅ T2.2 — Фиксированные эффекты. uv run --locked --group reference pytest -q tests/coverage/test_twfe_known_variance.py tests/golden/test_mpdta_absorb.py tests/properties/test_absorb_invariance.py — 19 passed, make check.
✅ T2.3 — Логит. uv run --locked --group reference pytest -q tests/coverage/test_logit_wald.py tests/golden/test_logit_reference.py tests/properties/test_logit_weights.py — 21 passed, make check.
✅ T2.4 — Веса на симплексе. uv run --locked --group reference pytest -q tests/golden/test_simplex_prop99.py tests/properties/test_simplex.py tests/stats/test_simplex.py — 9 passed, make check.
✅ T2.6 — Отношения и множественность. uv run --locked --group reference pytest -q tests/coverage/test_multiplicity_delta.py tests/golden/test_fieller.py tests/properties/test_ratios.py — 35 passed, make check.
✅ T2.7 — Кросс-фиттинг и последовательный вывод. uv run --locked --group reference pytest -q tests/coverage/test_peeking.py tests/golden/test_cs_width.py tests/properties/test_memory_model.py — 34 passed, make check.
✅ T2.8 — Фильтр Калмана. uv run --locked --group reference pytest -q tests/coverage/test_kalman_forecast.py tests/golden/test_kalman_reference.py tests/properties/test_kalman_walk.py — 9 passed, make check.
⚠ T2.1 — Все контрольные OLS, 2SLS, HC0–3, HAC и CR1 в допуске. Экстремальная разница масштабов при нескольких FE может менять ранг или коэффициент. Воспроизведение в DECISIONS.md.
✅ T2.5 — Перевыборка. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_wild.py tests/golden/test_resample_reference.py tests/properties/test_resample.py — 11 passed, make check.

Сверка фазы 2, максимальные абсолютные расхождения с эталонами

| Функция | Эталон | Расхождение |
|---|---|---|
| ols | TWFE CR1 / Card / HAC | 2,15e−16 / 5,69e−16 / 2,84e−14 |
| tsls | Card | 6,19e−11 |
| logit.fit | NHEFS / SIPP | 1,42e−14 / 0 |
| simplex.solve / confidence_sequence | prop99 / формула статьи | 4,17e−7 / 5,55e−17 |
| kalman.fit | loglike / ATT / SE на prop99 | 9,41e−10 / 6,20e−5 / 1,95e−5 |

## Итог фазы 2

- Проверено статистическое ядро. Прикладных методов каталога в этой фазе нет. Реестр содержит шесть генераторов experimental и sim.coverage уровня validated.
- Приёмка 13e3aa6 в чистом клоне — make check (264, 36 с), golden (31), coverage-quick (24), build и public прошли. Тесты чувствительны к мутациям всех 17 функций §8 и forecast.
- На 2 000 повторах с 8 кластерами частота ложного срабатывания составила 5,8% для wild bootstrap и 16,25% для нормального квантиля CR1. Совместное покрытие — 95,45%.
- ⚠ Ограничение T2.1 отражается в Check. Другие решения, включая сигнатуры и точность NSW, описаны в DECISIONS.md. Проверить через make check golden coverage.
- [CI фазы 1](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52350299476) прошёл на всех платформах.

## Фаза 3. Разность разностей

✅ T3.1 — Ячейки «когорта × период». uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_did_cells_coverage.py tests/golden/test_did_cells.py tests/properties/test_did.py — 18 passed, make check.
✅ T3.2 — Сводки. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_did_cells_coverage.py tests/golden/test_did_aggregate.py tests/properties/test_did_aggregate.py — 6 passed, make check.
✅ T3.3 — Два периода и тройная разность. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_did_simple_coverage.py tests/golden/test_did_simple_reference.py tests/properties/test_did_simple.py — 6 passed, make check.
✅ T3.4 — BJS и GMM. Точные сверки на mpdta и castle и проверки вкладов — tests/golden/test_did_imputation.py, tests/properties/test_imputation.py и tests/coverage/test_imputation_coverage.py.
✅ T3.6 — uv run pytest tests/coverage/test_did_switchers.py tests/golden/test_did_launch.py tests/properties/test_reversals.py — шесть проверок запусков, отключений и дозы.
✅ T3.7 — Диагностика. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_did_diagnostics_coverage.py tests/golden/test_did_diagnostics.py tests/properties/test_did_diagnostics.py — 7 passed, make check.
✅ T3.5 — Регрессионные формы. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_regression_coverage.py tests/golden/test_did_regression.py tests/properties/test_did_regression.py — 8 passed, make check.
✅ T3.8 — Honest DiD. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_honest_coverage.py tests/golden/test_honest.py tests/properties/test_honest_properties.py — 5 passed, make check.
✅ T3.9 — Покрытие, скорость, тексты. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_did.py tests/coverage/test_did_simple_coverage.py tests/coverage/test_did_switchers.py — 31 passed, make check.

## Итог фазы 3

- 11 оценщиков DiD — 7 certified, 3 validated, continuous experimental. Отдельно доступны bacon, honest и pretrend_power.
- Чистый клон ae7f300. make check (304, 47 с), golden (55), coverage-quick (40), build, public и независимая приёмка прошли. В R did совпали 48 ячеек и 60 сводок. Для 10 интервалов HonestDiD максимальное расхождение 0,000357.
- uv run python tools/compare_castle.py показывает, как при смене даты ATT меняется с 0,01940 до 0,11038. Предупреждение о составе когорт выводится в краткой сводке.
- uv run python tools/bench_honest.py — пять M за 0,158 с и 0,032 с. att_gt на 2 млн строк — 1,295 с. Открытых вопросов по фазе нет.
- [CI фазы 2](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52373917992) прошёл на Linux 3.11–3.15, macOS и Windows.

## Фаза 4. Синтетический контроль и ряды

✅ T4.1 — Синтетический контроль. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_sc_placebo.py tests/golden/test_sc.py tests/properties/test_sc_fit.py — 6 passed, make check.
✅ T4.7 — Один ряд. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_series_coverage.py tests/golden/test_series.py tests/properties/test_series_properties.py — 30 passed, make check.
✅ T4.2 — Вывод для семейства. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_synth_inference.py tests/golden/test_synth_inference.py tests/properties/test_synth_inference.py — 12 passed, make check.
✅ T4.3 — Synthetic DiD. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_sdid_null.py tests/golden/test_sdid.py tests/properties/test_sdid.py — 7 passed, make check.
✅ T4.4 — Поправки к синтетическому контролю. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_synth_factors.py tests/golden/test_synth_adjustments.py tests/properties/test_synth.py — 5 passed, make check.
✅ T4.5 — Низкий ранг. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_low_rank.py tests/golden/test_low_rank.py tests/properties/test_low_rank.py — 13 passed, make check.
✅ T4.6 — Прямой отбор доноров. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_forward.py tests/golden/test_forward_ols.py tests/properties/test_forward.py — 3 passed, make check.
✅ T4.8 — Покрытие и тексты. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_synth.py tests/properties/test_synth_reporting.py tests/test_budgets.py — 22 passed, make check.

## Итог фазы 4

- Синтетический контроль и временные ряды — 14 методов. Четыре certified, девять validated и экспериментальный TROP.
- Чистый клон c562d99. make check (467, 43 с), golden (65), coverage-quick (69), build, public и повторная независимая приёмка прошли.
- uv run python tools/compare_prop99.py — DiD −27,349, SC −19,514, SDID −15,605, MC −19,991. Плацебо SC 3/39, перебор за 0,0042 с.
- Исправлены ложные отклонения на константах и одинаковой сезонности. Повторная подгонка семи методов и параметр confidence описаны в DECISIONS.md.
- [CI фазы 3](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52391843403) прошёл после исправления размерности индексов NumPy 2.0.0 для ETWFE.

## Фаза 5. Исследование, деньги, отчёт

✅ T5.1 — Проверка процедуры на истории. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_backtest.py tests/design/test_backtest.py tests/golden/test_backtest.py — 20 passed, make check.
✅ T5.2 — Журнал. uv run --locked --group reference pytest --import-mode=importlib -q tests/core/test_journal.py — 65 passed, make check.
✅ T5.4 — Опровержения. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_refute.py tests/golden/test_refute.py tests/properties/test_refute.py — 13 passed, make check.
✅ T5.5 — Деньги и вердикт. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_decide.py tests/decide/test_money.py tests/decide/test_verdict.py — 17 passed, make check.
✅ T5.3 — Study. uv run --locked --group reference pytest --import-mode=importlib -q tests/study/test_plan.py tests/study/test_study.py — 92 passed, make check.
✅ T5.6 — Отчёт. uv run --locked --group reference pytest --import-mode=importlib -q tests/report/test_report.py — 13 passed, make check.
✅ T5.7 — Соседи и каннибализация в отчёте. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_neighbours.py tests/golden/test_neighbours.py tests/properties/test_neighbours.py — 9 passed, make check.
✅ T5.8 — README EN/RU сверены с 39 записями реестра. Проверены обе команды примеров из wheel на 3.11 и 3.15, actionlint, zizmor, make coverage — 76 passed. Публикации не было.

## Итог фазы 5

- Приняты Study, протокол, проверка истории, опровержения, решение в деньгах и отчёт на двух языках. Прикладных методов каталога 25. README EN/RU совпадают со всеми 39 записями реестра.
- Чистый клон 6911eb1 — make check (696 за 91 с, 21 ожидаемое предупреждение о разделимости), golden (72), coverage-quick (76), build и public прошли. Полное покрытие T5.8 — 76 тестов на 2 000 повторах.
- uv run python examples/quickstart.py — 11,92 с до HTML, включая refute. Подбор контроля и обычный тест дали 51,5% ложных срабатываний, калибровка по истории — 5,25%.
- uv run python examples/geo_launch.py — решение «Остановить». Пять спецификаций видны в отчёте, параметры истории совпадают с объявленными. Совместимость T14.4 проверяется по tests/report/effect-0.1.0.dev0.json.
- Контрольный список выпуска на этом этапе — примеры из wheel на 3.11 и 3.15, Twine, размер 182 КБ, история и состав архивов проверены. PyPI вернул 404. Версия разработки сохранена до фазы 14, имя подтвердит человек. Публикаций нет.
- [CI фазы 4](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52455006850) зелёный. Суммирование однофакторной проекции стабилизировано на macOS Intel.

## Человеку

- M1. Сравнить отчёт примера geo_launch с привычным форматом решения и проверить Study на собственном завершённом запуске.

## Фаза 6. Эксперименты

✅ T6.1 — Агрегаты. uv run --locked --group reference pytest --import-mode=importlib -q tests/core/test_aggregates.py tests/coverage/test_aggregates.py tests/golden/test_aggregates.py — 33 passed, make check.
✅ T6.2 — Средние, отношения, квантили. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_experiment.py tests/golden/test_experiment.py tests/golden/test_fieller.py — 11 passed, make check.
✅ T6.3 — Снижение дисперсии. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_variance.py tests/golden/test_cuped.py tests/properties/test_variance.py — 14 passed, make check.
✅ T6.4 — Кластеры, контакт, взаимодействия. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_factorial.py tests/golden/test_factorial.py tests/properties/test_experiment.py — 15 passed, make check.
✅ T6.6 — Проверены tests/{properties,golden,coverage}/test_design.py и баланс CUPED. Для выборки по группам 50 000 и 50 700 p SRM = 0,027392, claim снижен.
✅ T6.8 — SQL. uv run --locked --group reference --group sql pytest --import-mode=importlib -q tests/sql/test_sql.py — 17 passed, make check.
✅ T6.5 — Непрерывный мониторинг. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_sequential.py tests/golden/test_monitoring.py tests/properties/test_monitoring.py — 8 passed, make check.
✅ T6.7 — Много метрик, много запусков. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_many.py tests/golden/test_many.py tests/properties/test_many.py — 22 passed, make check.

## Итог фазы 6

- 11 методов экспериментов, из них 5 certified и 6 validated. Добавлены расчёт мощности, проверки разбиения, агрегаты, SQL и meta.pool. В каталоге реализованы 37 методов из 83.
- Чистый клон ee189fd. make check — 862 за 86 с, golden — 89, coverage-quick — 95. Build, public, отдельные SQL-тесты и независимый аудит прошли.
- uv run --group sql pytest tests/sql — chDB и DuckDB выполнены, PostgreSQL и YQL проверены снимками. uv run python examples/duckdb_ab.py — 10 млн строк сведены к двум в SQL.
- На 40 кластерах по 100 наблюдений кластерный расчёт для Mean и Ratio дал SE 1,846919 и p 0,591283. Доверять ошибке по 4 000 отдельным наблюдениям в этом случае нельзя.
- Человеку остаётся сопоставить расчёт на собственном завершённом A/B. [CI фазы 5](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52551898910) прошёл.

## Фаза 7. Switchback, гео, общий бюджет

✅ T7.1 — План switchback. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_switchback_design.py tests/golden/test_switchback_design.py tests/properties/test_switchback_design.py — 18 passed, make check.
✅ T7.4 — Гео-эксперимент. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_geo.py tests/geo/test_geo.py tests/golden/test_geo.py — 11 passed, make check.
✅ T7.6 — uv run pytest tests/{coverage,golden,properties}/test_interference.py — проверены граф контактов и двухступенчатое назначение, обе локали и уровни.
✅ T7.7 — Общий бюджет, каннибализация, удержанная группа. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_budget.py tests/golden/test_budget_numbers.py tests/properties/test_budget.py — 115 passed, make check.
✅ T7.8 — Случайный порядок запуска. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_staggered_random.py tests/golden/test_staggered_random.py tests/properties/test_did_api.py — 12 passed, make check.
✅ T7.2 — Эффект switchback. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_switchback.py tests/golden/test_switchback.py tests/properties/test_switchback.py — 10 passed, make check.
✅ T7.5 — Много мелких гео. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_geo_methods.py tests/golden/test_geo_methods_numbers.py tests/properties/test_geo_pairs.py — 9 passed, make check.
⚠ T7.3 — Один рынок и 12 блоков — мощность переноса 8,65% / 0% вместо >50%. На шести рынках 64,25% / 67,65%. Оба ограничения видны в tests/coverage/test_switchback_randomization.py.

## Итог фазы 7

- В каталоге 48 из 83. Десять новых методов validated, проверка переноса switchback.randomization_test временно experimental из-за мощности на одном рынке (T7.3).
- Чистый клон 6ac8fe1. make check — 911 за 96 с, golden — 108, coverage-quick — 116 и два ожидаемых отказа T7.3. Build, public и независимая приёмка остальных пунктов прошли.
- docs/recipes/shared_budget.md — обычный A/B дал +9,81%, разделение бюджета +1,76%, правда +1,73%. Study допускает разделение бюджета или геодизайн, обычное сравнение получает критичный отказ.
- uv run python examples/geo_experiment.py — план на 8 дней, iROAS 3,243, медиана чистого дохода 717,79. Человеку на M2 стоит проверить реалистичность плана на собственной истории.
- [CI фазы 6](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52611958844) прошёл. Повторное суммирование в SDID стабилизировано на macOS.

## Фаза 8. Наблюдательные данные и чувствительность

✅ T8.1 — Сравнимость групп. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_obs_overlap.py tests/golden/test_overlap.py tests/obs/test_overlap.py — 23 passed, make check.
✅ T8.2 — Регрессия и взвешивание. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_obs.py tests/golden/test_obs.py tests/properties/test_obs.py — 17 passed, make check.
⚠ T8.3 — Энтропийные веса — validated. Разница ATT с float32-эталоном 0,000544. С независимым решением float64 менее 0,00000001. tests/golden/test_balance.py, один строгий xfail.
✅ T8.4 — Мэтчинг. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_match.py tests/golden/test_match.py tests/properties/test_match.py — 10 passed, make check.
✅ T8.5 — AIPW и TMLE. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_aipw.py tests/golden/test_aipw.py tests/properties/test_aipw.py — 12 passed, make check.
✅ T8.6 — Double ML. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_dml.py tests/golden/test_dml.py tests/properties/test_dml.py — 7 passed, make check.
✅ T8.7 — Чувствительность. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_sens.py tests/golden/test_sens.py tests/properties/test_sens.py — 9 passed, make check.
✅ T8.8 — Отрицательный контроль и правило вывода. uv run --locked --group reference pytest --import-mode=importlib -q tests/core/test_effect.py tests/coverage/test_negative_control.py tests/golden/test_nsw_report.py — 44 passed, make check.

## Итог фазы 8

- Реализовано 58 методов каталога. Из 10 obs пять certified, четыре validated и один experimental. В sens пять диагностик. Все obs работают без scikit-learn, безусловная причинность исключена.
- Чистый клон 742020f. make check — 982 за 95 с, golden — 122 и один ожидаемый отказ, coverage-quick — 141 и два ожидаемых отказа. Build и public прошли.
- Независимый аудит T8.3 подтвердил расхождение float32 и float64. На 2 000 симуляций покрытие балансировки 95,15–95,55%. Запуск прямого сравнения — uv run pytest --runxfail tests/golden/test_balance.py.
- uv run python examples/nsw.py — наивные −8 498, после балансировки +1 340, эксперимент +1 794. Отрицательный контроль отменяет условный причинный вывод. Мэтчинг 100 тыс. наблюдений за 0,25 с.
- [CI фазы 7](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52640045059) прошёл.

## Фаза 9. Порог и инструмент

✅ T9.1 — Разрыв при заданной полосе. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_sharp.py tests/golden/test_rdd.py tests/properties/test_sharp.py — 24 passed, make check.
✅ T9.5 — Инструменты. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_iv.py tests/golden/test_iv.py tests/properties/test_iv.py — 19 passed, make check.
✅ T9.2 — Выбор полосы. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_rdd.py tests/golden/test_bandwidth.py tests/properties/test_bandwidth.py — 10 passed, make check.
✅ T9.6 — Инструменты с признаками. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_iv_dml.py tests/golden/test_iv_dml.py tests/properties/test_iv_dml.py — 9 passed, make check.
✅ T9.3 — Проверки порога. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_density.py tests/golden/test_density.py tests/properties/test_density.py — 5 passed, make check.
✅ T9.4 — Нечёткий порог, излом, случайное окно. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_rdd_extensions.py tests/golden/test_fuzzy.py tests/properties/test_rdd.py — 11 passed, make check.
✅ T9.7 — Доли и сдвиги, тексты. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_shift_share.py tests/golden/test_shift_share.py tests/properties/test_shift_share.py — 17 passed, make check.

## Итог фазы 9

- В каталоге 67 методов. Добавлено 9 оценщиков RDD и IV, из них 3 certified, 4 validated и 2 experimental. Сверены также 4 диагностики.
- Чистый клон b13b45f. make check — 1 060 за 99 с, golden — 135 и один ожидаемый отказ, coverage-quick — 161 и два ожидаемых отказа. Сборка и public чистые.
- На Senate оценка 7,414131 после поправки равна 7,506502, интервал [4,0937, 10,9193]. Ширина полосы 17,708 против 17,754. На Card относительное расхождение менее 5e−10.
- uv run python examples/threshold.py и uv run python examples/encouragement.py. При слабом инструменте покрытие Андерсона–Рубина 95,33% против 69,33% у обычного интервала 2SLS. Нулевая первая стадия даёт множество без точечной и денежной оценок.
- Отдельные параметры исключающего ограничения и f_df описаны в DECISIONS.md. [CI фазы 8](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52659517844) прошёл.

## Фаза 10. Uplift и политика

✅ T10.1 — Модели эффекта. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_uplift.py tests/golden/test_uplift.py tests/properties/test_uplift.py — 34 passed, make check.
✅ T10.2 — Качество ранжирования. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_rate.py tests/golden/test_qini.py tests/properties/test_ranking.py — 4 passed, make check.
✅ T10.3 — Группы и сегменты. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_segments.py tests/golden/test_segments.py tests/properties/test_segments.py — 11 passed, make check.
✅ T10.4 — Кому показывать. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_policy.py tests/golden/test_policy.py tests/properties/test_policy.py — 22 passed, make check.
✅ T10.5 — Выбор модели. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_select.py tests/golden/test_select.py tests/properties/test_select.py — 8 passed, make check.
✅ T10.6 — Каузальный лес через мост. uv run --locked --group reference --python 3.13 --extra forest pytest --import-mode=importlib -q tests/bridge/test_econml.py tests/coverage/test_uplift.py tests/golden/test_uplift.py — 18 passed, make check.

## Итог фазы 10

- В каталоге 73 метода. В uplift — Qini уровня certified и пять validated. Модель выбирается на отдельной части данных. Поля scores и oof_scores различаются по назначению, см. DECISIONS.md.
- Чистый клон e174e83 — make check 1 136 за 105 с, golden 146, coverage-quick 170. Три известных ожидаемых отказа. Пропуски EconML проверены отдельно с forest, включая 300 повторов. Build и public прошли.
- Независимые проверки — пять моделей на 100 тыс. строк за 12,52 с. При постоянном эффекте select предпочёл константу 284/300 раз. Выборка для оценки политики не использовалась при обучении.
- uv run python examples/targeting.py — +8 399 ₽ к варианту «никому», +6 691 ₽ ко «всем». На M3 человеку стоит проверить пригодность правила для кампании.
- Дерево глубины 2 ограничено формой границ. В штатных сценариях достигнут оптимум. В дополнительном тесте с узкой группой у границы получено 18/20, точный порог предпочтителен при известном прогнозе.
- [CI фазы 9](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52693443431) зелёный.

## Фаза 11. Долгий срок, механизм, объяснение

✅ T11.1 — Зрелость когорт. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_maturity.py tests/golden/test_maturity.py tests/longterm/test_maturity.py — 64 passed, make check.
✅ T11.4 — Через что подействовало. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_mediation.py tests/golden/test_mediation.py tests/properties/test_mediation.py — 11 passed, make check.
✅ T11.5 — Эффект на распределение. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_qte.py tests/golden/test_qte.py tests/properties/test_qte.py — 10 passed, make check.
✅ T11.6 — Почему изменилась метрика. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_explain.py tests/golden/test_explain.py tests/properties/test_explain.py — 6 passed, make check.
✅ T11.2 — Незрелые периоды в остальных методах. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_delayed_panel.py tests/golden/test_delayed_panel.py tests/properties/test_delayed_panel.py — 17 passed, make check.
✅ T11.3 — uv run pytest tests/{golden,properties,coverage}/test_longterm.py — проверены PPI++, чувствительность индекса и сценарий с пропущенным механизмом.
✅ T11.7 — Тексты и примеры. uv run --locked --group reference pytest --import-mode=importlib -q tests/test_registry.py — 9 passed, make check.

## Итог фазы 11

- Все 83 метода каталога зарегистрированы. Из 10 новых методов 3 certified, 6 validated, surrogate_index experimental.
- Чистый клон 34f2f09. make check — 1 277 за 63 с, golden — 155, coverage-quick — 178, build и public прошли. В базовой среде 6 пропусков опционального леса и 3 ожидаемых отказа T7.3 и T8.3.
- uv run python examples/attribution_lag.py — 4% → 10%. В 2 000 симуляций покрытия для зрелости 94,85%. uv run python examples/why_ctr_dropped.py — состав −1,20 п.п., уровень +0,10 п.п., итог −1,10 п.п.
- Вклад факторов проверен на нулевых значениях, компенсации и перестановках. На данных с известным сегментом 100/100 обнаружений, на шуме 3/100 ложных находок. Проверить на собственном завершённом месяце остаётся человеку.
- [CI фазы 10](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52734965962) зелёный.

## Фаза 12. Граф и мосты

✅ T12.1 — Граф. uv run --locked --group reference pytest --import-mode=importlib -q tests/coverage/test_dag.py tests/dag/test_graph.py tests/dag/test_identify.py — 17 passed, make check.
✅ T12.5 — Калибровка MMM. uv run --locked --group reference pytest --import-mode=importlib -q tests/bridge/test_mmm.py tests/coverage/test_mmm.py tests/golden/test_mmm.py — 13 passed, make check.
✅ T12.2 — Граф в исследовании. uv run --locked --group reference pytest --import-mode=importlib -q tests/study/test_dag.py — 4 passed, make check.
✅ T12.3 — Четыре отдельных окружения с PRODLIFT_BRIDGE и tests/bridge/test_models.py, реальные расчёты, refute и тесты покрытия. Ядро не расширено.
✅ T12.4 — Регрессии и гипотезы о графе. uv run --locked --group reference --python 3.13 --with pyfixest --with causal-learn pytest --import-mode=importlib -q tests/bridge/test_other.py tests/coverage/test_other_bridges.py tests/golden/test_pyfixest.py — 8 passed, make check.
✅ T12.6 — tools/crosscheck_report.py и tests/golden/crosscheck.py. Пять независимых пакетов на пяти наборах, все расхождения меньше 0,1 SE.

## Итог фазы 12

- Граф и его интеграция в Study, мосты, калибровка MMM и перекрёстная проверка готовы. В ядре остаются NumPy, pandas и SciPy.
- Чистый клон 73ca893. make check — 1 325 за 66 с, golden — 161, coverage-quick — 180. Известны три ожидаемых отказа. Проверки опциональных пакетов отдельно в своих средах, build и public прошли.
- docs/evidence/crosscheck.md — пересчёты на пяти наборах разошлись менее чем на 0,000002 SE. Внешние версии и способы повторить приведены в отчёте. Форматы калибровки проверены с PyMC-Marketing и Meridian.
- DAG сверены с перебором путей на 500 графах, плотный граф на 30 вершинах проверен за 0,00065 с. Гипотезу PC нужно подтвердить до использования.
- Человеку — проверить доступность переменных из adjustment_sets для своего графа. [CI фазы 11](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52782527229) прошёл.

## Фаза 13. Документация и агенты

✅ T13.1 — Сайт. uv run --locked --group reference pytest --import-mode=importlib -q tests/test_docs_site.py — 2 passed, make check.
✅ T13.5 — Навык и руководство для агента. uv run --locked --group reference pytest --import-mode=importlib -q tests/agent/test_guide.py tests/test_package.py — 5 passed, make check.
✅ T13.2 — Страница метода. uv run --locked --group reference --python 3.14 --group docs pytest --import-mode=importlib -q tests/test_method_pages.py — 10 passed, make check.
✅ T13.3 — Учебные тетради. uv run --locked --group reference --python 3.14 --group docs pytest --import-mode=importlib -q tests/test_tutorials.py — 1 passed, make check.
✅ T13.4 — make golden coverage evidence — 161 и 180 прошли, 10 и 7 необязательных пропусков, 1 и 2 ожидаемых отказа. Все таблицы совпали при повторной генерации.
✅ T13.6 — Сервер MCP. uv run --locked --group reference --python 3.13 --extra mcp pytest --import-mode=importlib -q tests/agent/test_server.py — 2 passed, make check.
✅ T13.7 — 10 из 10 первых ответов, все четыре ловушки распознаны. Генератор tools/agent_scenarios.py, замороженный ключ и рубрика tests/agent/scenarios, результаты docs/evidence/agents.md.

## Итог фазы 13

- Билингвальный сайт, 123 страницы реестра, восемь выполняемых тетрадей, протоколы сверки и покрытия, навык и восемь инструментов локального MCP.
- Чистый клон 48153aa — make check 1 354 за 59 с, 13 пропусков. Golden 161, coverage-quick 180, с 10 и 7 опциональными пропусками и тремя известными ожидаемыми отказами. Архивы и public проверены.
- make docs, Sphinx -W и linkcheck прошли. Все тетради быстрее 60 с. MCP и первая тетрадь дали одинаковый ATT 7,664802 [7,148091, 8,181512], решение stop, совпали и деньги.
- Полный make coverage на 2 000 повторах прошёл с 180 тестами, 7 пропусками и двумя ожидаемыми отказами. make evidence дважды воспроизвёл файлы побайтово.
- Десять изолированных агентов с установленным wheel — 10/10 первых ответов, включая 4/4 случая, в которых причинный вывод недопустим. См. docs/evidence/agents.md.
- Человеку — пройти первую тетрадь на своём примере. Pages остаётся выключенным до ручной настройки. [CI фазы 12](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52831773531) прошёл.

## Повторная проверка ограничений перед аудитом

- T2.1. Оба исходных примера теперь дают коэффициенты [1, 1], K=6 и 8. При различии в один шаг округления на фоне большого сдвига признак всё ещё может быть сочтён поглощённым. Оставлено предупреждение.
- T7.3. Полный перебор 4 096 случайных и 924 сбалансированных назначений подтвердил проблему. Для одного рынка и данного сценария верхняя граница мощности меньше 50%. Остался experimental. См. docs/evidence/switchback-power.md.
- T8.3. Повторный расчёт исходного эталона и независимое решение подтвердили разницу в усреднении. Сохранены validated и исходный допуск. См. docs/evidence/entropy-precision.md.

## Фаза 14. Аудит 0.9.0

✅ T14.2 — make audit — 36 независимых сверок плюс 17 на новых данных. Исходные таблицы воспроизводятся генератором tests/audit/blind/input_data.py. Ограничения источников указаны в docs/evidence/audit.md.
✅ T14.3 — Попытки обмануть. uv run --locked --group reference pytest --import-mode=importlib -q tests/audit/test_misuse.py — 20 passed, make check.
✅ T14.6 — Безопасность и лицензии. uv run --locked --group reference --python 3.13 --extra mcp --group sql pytest --import-mode=importlib -q tests/audit/test_security_boundaries.py — 9 passed, make check.
✅ T14.7 — Аналоги и список на потом. uv run --locked --group reference pytest --import-mode=importlib -q tests/test_comparison.py — 2 passed, make check.
✅ T14.1 — Версия 0.9.0, 106 проверяемых методов. Полные make golden coverage evidence с дополнительными пакетами — 172 и 196 прошли, без пропусков, три известных ожидаемых отказа.
✅ T14.4 — Интерфейс. uv run --locked --group reference pytest --import-mode=importlib -q tests/test_api.py tests/test_result_summary.py — 8 passed, make check.
✅ T14.5 — Скорость и память. uv run --locked --group reference pytest --import-mode=importlib -q tests/test_budgets.py — 8 passed, make check.

## Итог фазы 14

- Код c93f862, измерения de0dca7, последние уточнения документации a28988b. Из 83 методов каталога 28 certified, 48 validated и 7 experimental. Всего 123 записи реестра, из них 36, 70 и 17 соответственно.
- Сверка после последних изменений методов с дополнительными пакетами — make golden coverage evidence EVIDENCE_DIR=tools/evidence. 172 и 196 прошли без пропусков. Ожидаемые отказы — T8.3 и два сценария T7.3. 106 методов с подтверждённым уровнем, 153 проверяемые связи, 0 пробелов. Изменились только длительности прогонов.
- Для 8 неравных кластеров wild давал размер 7,5%. Комбинация с перебором 70 назначений дала 1,3%, покрытие 98,7%. Это консервативная процедура для полной рандомизации и постоянного сдвига.
- make audit — 21 тест, 36 независимых пересчётов и 17 дополнительных сверок на новых данных. В tests/audit/test_misuse.py проверены 20 способов ошибиться. Снимок tests/api.txt — 959 записей на Python 3.11–3.15, проверено чтение JSON фазы 5.
- Выполнена приёмка скорости. 2 млн строк DiD — 0,44 с, 20 млн — 4,41 с и 5,16 ГБ пикового RSS. На больших панелях выводится рекомендация агрегации. SC — 0,005 с, 200 запусков SDID — 3,65 с.
- Проверка истории и make public пройдены. Ядро без известных уязвимостей. pip-audit всех групп вернул 1 из-за двух уведомлений для опциональных библиотек, проверенные операции не затронуты. Подробности в docs/evidence/security.md.
- В чистом клоне a28988b — make check 1 408, 14 пропусков для платформы и дополнительных пакетов, 21 предупреждение о разделимости. Golden, audit, build, public, evidence, docs, linkcheck прошли. Отдельный запуск SQL, MCP и защиты файлов — 39 прошли и один тест Windows пропущен на macOS.
- Чек-лист release §4 — 0.9.0 в пакете и CHANGELOG, wheel 438 894 байта, оба архива прошли Twine и проверку состава. На 3.11 и 3.15 из wheel выполнены оба примера. Таблицы README совпадают с реестром. PyPI вернул 404. Имя подтверждает человек перед первым выпуском.
- [CI фазы 13](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52878198569) прошёл. Настройки GitHub и публикация остаются человеку.

## Готово к релизу

Состояние на 31 декабря 2026 года. [Результаты выпуска](#выпуск-090) приведены ниже.

**prodlift 0.9.0** в ветке `autopilot`. [PR № 1](https://github.com/klipbn/causal_inference_prodlift/pull/1) открыт для ревью. [CI коммита cd14f9c](https://github.com/klipbn/causal_inference_prodlift/actions/runs/52992888616) прошёл на Linux с Python 3.11–3.15, macOS и Windows. Слияния, тега и публикации не было.

Закрыты 105 задач в 14 фазах, три с оговорками. В каталоге 83 метода. Из них 28 certified, 48 validated, 7 experimental при плане 29, 48 и 6. Во всём реестре с диагностикой и мостами — 123 записи, соответственно 36, 70 и 17.
В чистом клоне прошли 1 409 быстрых тестов, 14 пропущены по платформе или зависимостям. Полный прогон с дополнительными пакетами — 172 эталонные проверки и 196 проверок покрытия прошли без пропусков. Три ожидаемых отказа перечислены ниже.
[Аудит](../docs/evidence/audit.md) подтвердил все 36 certified и 17 дополнительных сверок на новых данных. Сценарии для 106 проверяемых методов и результаты прогонов на 2 000 повторах приведены в [таблице покрытия](../docs/evidence/coverage.md). Навык прошёл 10/10 заданий, включая 4/4 ловушки.
Wheel 438 894 байта и sdist прошли Twine и проверку состава. Примеры из wheel выполнены на 3.11 и 3.15. PyPI вернул 404. Проверены история Git, локальный фильтр публичности, обе таблицы README и сборка сайта.

### Ограничения

- **T2.1 ⚠** При нескольких фиксированных эффектах сдвиг на много порядков больше полезного сигнала может изменить численный ранг. Центрируйте данные до агрегации и проверяйте предупреждение о точности.
- **T7.3 ⚠** При одном рынке и 12 блоках мощность теста переноса составила 8,65% и 0% при цели выше 50%. Оба случая остаются строгими ожидаемыми отказами. Метод experimental.
- **T8.3 ⚠** Энтропийная балансировка осталась validated. Среднее в эталоне NSW вычислено в float32. Разница 0,000544 при допуске 0,0001, независимое решение float64 совпало в пределах 0,00000001. Прямое сравнение — строгий ожидаемый отказ.
- На 20 млн строк DiD занял 4,41 с с пиком 5,16 ГБ. До выделения больших массивов библиотека предлагает агрегацию. Дерево глубины 2 может пропустить узкий сегмент.
- Полный pip-audit сообщил о двух уязвимостях в опциональных Pillow и LightGBM. Проверенные операции их не затрагивают. [Границы проверки](../docs/evidence/security.md). GitGuardian пропустил слишком большой PR, локальная проверка всей истории прошла.

### Человеку

До первого выпуска подтвердите имя `prodlift`, прочитайте аудит и сопоставьте выводы с двумя своими исследованиями. Проверьте на своих данных задержку конверсий и применимость геоплана.
В [QUESTIONS.md](QUESTIONS.md) оставлены предлагаемые решения. Повторы в Trial суммировать по unit, сохранить df и binary_bounds, у structural задавать доверительную вероятность через confidence. Для нескольких затронутых единиц SDID перебирать до max(999, draws) назначений.
Для IV сохранить подтверждение и текст обоснования. В uplift разделять scores для воспроизведения AIPW и oof_scores для обучения. В 1.1 первым рассмотреть DiD для опросных выборок.

Четыре разовые настройки из [release.md §2](release.md#2-один-раз-руками-человека)

1. В PyPI добавить pending publisher для `prodlift`, владельца `klipbn`, репозитория `causal_inference_prodlift`, файла `release.yml` и окружения `pypi`.
2. В GitHub создать окружение `pypi`, назначить себя обязательным проверяющим и разрешить теги `v*`.
3. Защитить `main` обязательным PR и зелёным CI, запретить force push.
4. В GitHub Pages выбрать источник GitHub Actions.

Команда для отдельной сессии после подтверждения имени и настройки

```text
Выпусти prodlift 0.9.0 по agent-plan/release.md §4 и §6. Ветка autopilot.
Разрешаю для этой версии: push ветки и тега v0.9.0, PR в main и его слияние после зелёного CI, GitHub Release v0.9.0, публикацию 0.9.0 на PyPI через release.yml. Окружение pypi подтвержу сам.
```

## Выпуск 0.9.0

1. ✅ В PyPI зарегистрирован ожидающий издатель для `release.yml`. Проверены правила GitHub для `pypi` (теги `v*`, подтверждение владельца), main (PR, 12 проверок, запрет force push) и Pages (Actions, теги `v*`).
2. ✅ Обновлены страницы GitHub, PyPI и руководства на двух языках. Проверены 13 тестов описания, примеров, выпуска и упаковки. Twine принял оба архива. В wheel 438 323 байт.
3. ✅ В чистых клонах e0ff335 прошли make check (1 410 тестов, 14 пропусков), audit (21), build, public, docs, evidence. С дополнительными зависимостями PRODLIFT_REQUIRE_DATA=1 make golden (172) и make coverage (196, 2 000 повторов) прошли без пропусков. Ожидаемые отказы T7.3 и T8.3 совпали с описанием. В wheel воспроизведены примеры README и PyPI на 3.11 и 3.15.
4. ✅ [PR № 1](https://github.com/klipbn/causal_inference_prodlift/pull/1) слит в main на f507f8a после [28 успешных проверок](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53143662251). [CI в main](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53150358325) прошёл. На коммит слияния отправлен аннотированный тег v0.9.0. [Сайт](https://klipbn.github.io/causal_inference_prodlift/) доступен, 15 ссылок проверены. Опубликован [GitHub Release](https://github.com/klipbn/causal_inference_prodlift/releases/tag/v0.9.0).
5. ✅ [Сборка выпуска](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53154888949) и обе проверки установки прошли. Архивы GitHub побайтно совпали с локальными. Владелец подтвердил развёртывание. На [PyPI](https://pypi.org/project/prodlift/0.9.0/) проверены описание, ссылки, SHA-256 и обе подписи издателя. На Python 3.11 и 3.15 в чистых окружениях из PyPI выполнены quickstart и пример со страницы пакета. Оба дали HTML-отчёты.
6. ✅ Журнал обновлён, версия для разработки 0.10.0.dev0 отправлена в [PR № 3](https://github.com/klipbn/causal_inference_prodlift/pull/3). Проверены восемь снимков отчётов, совместимость JSON, make check, build и public. Выпуск 0.9.0 остаётся доступен по тегу v0.9.0.

## Выпуск 0.10.0

1. ✅ Ревизия 0.9.0 на коротких историях, малом числе кластеров, многих затронутых единицах, равнозначных подгонках и неполных периодах запуска. Исправлены интервалы `series.its`, `geo.tbr`, `synth.factor`, `synth.sdid`, `did.staggered_random` и `did.triple`, плацебо-ранги `synth.staggered`, `synth.robust`, `synth.matrix_completion` и `synth.trop`, неполный период в семи оценках DiD, `synth.forward`, зависимость весов от порядка доноров, отбор методов в Study. Для данных с кластерами исправлены `experiment.cluster` при маленькой группе, `rdd.*`, `rdd.density`, наблюдательные методы и медиация. Добавлены предупреждения о малом числе кластеров, о кластерах, которые метод не использует, о скошенной метрике в неравных группах и о донорах, которые не участвуют в прогнозе. Покрытие до и после приведено в [CHANGELOG.md](../CHANGELOG.md), решения — в [DECISIONS.md](DECISIONS.md).
2. ✅ С дополнительными пакетами прошли golden (172) и покрытие (214 сценариев, 2 000 повторов) без пропусков. Прогон сделан на коде выпуска. После него изменился только быстрый режим `test_small_arm`, при 2 000 повторов его строки совпали. Ожидаемые отказы T7.3 и T8.3 прежние, пробелов в 106 проверяемых методах нет.
3. ✅ На 74 одинаковых вызовах 44 результата совпали с 0.9.0, 30 изменились по причинам из CHANGELOG. 74 файла JSON от 0.9.0 читаются. Быстрые тесты прошли на Python 3.13 и на 3.11 с нижними версиями пакетов. Сборка и сайт с проверкой ссылок проверены в чистом клоне, 11 офлайн-примеров и восемь уроков выполнены.
4. ✅ CI на Linux нашёл вырожденную систему при выборе самых ровных весов доноров. macOS её решает, OpenBLAS отказывается. Регуляризация ограничена снизу, новый тест ловит ошибку на любой платформе.
5. ✅ На Intel Mac последний знак матричных произведений меняется от вызова к вызову. Из-за точных сравнений обязательная проверка падала случайно в 5 из 34 прогонов. Повторные расчёты сравнивает `tests/compare.py`: структура и текст точно, числа с допуском 1e-9. Хрупкие места найдены прогоном с искусственным шумом в последнем знаке. Выводы, ранги и p-значения библиотеки от шума не меняются. Исключение — ручной пример `interference.exposure` с нулевой дисперсией, там возможен отказ.
6. ✅ [PR № 4](https://github.com/klipbn/causal_inference_prodlift/pull/4) и [PR № 5](https://github.com/klipbn/causal_inference_prodlift/pull/5) слиты в main на f279368. [CI](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53227329410) и [проверка мостов](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53227329409) прошли. На коммит слияния отправлен аннотированный тег v0.10.0, [сайт](https://klipbn.github.io/causal_inference_prodlift/) обновлён, опубликован [GitHub Release](https://github.com/klipbn/causal_inference_prodlift/releases/tag/v0.10.0).
7. ✅ [Сборка выпуска](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53230491426) и обе проверки установки прошли. Архивы GitHub побайтно совпали с локальными. Владелец подтвердил развёртывание. На [PyPI](https://pypi.org/project/prodlift/0.10.0/) проверены SHA-256, обе подписи издателя и 11 ссылок из описания. На Python 3.11 и 3.15 в чистых окружениях из PyPI выполнены quickstart и пример со страницы пакета. Оба дали HTML-отчёты.
8. ✅ Журнал обновлён, версия для разработки 0.11.0.dev0 слита в main в [PR № 6](https://github.com/klipbn/causal_inference_prodlift/pull/6).

## Выпуск 0.11.0

1. ✅ Исправлено то, что нашлось при подготовке примеров. `Panel` принимает расписания, которые начинаются с включения. `rdd.density` считает мощность и может пройти. Веса периодов в `synth.sdid` не зависят от версии SciPy. Из пояснений убраны «Минимальное p-значение 0» и двойные точки. В русских текстах все числа пишутся через запятую, пределы интервала разделяет точка с запятой.
2. ✅ README на двух языках, страница PyPI и сайт описывают все 123 метода и показывают 15 примеров. Примеры печатают одно и то же на NumPy 2.0.0, pandas 2.2.2, SciPy 1.13.0 (Python 3.11) и на NumPy 2.6.0, pandas 3.1.2, SciPy 1.18.1 (Python 3.14). На тех же версиях совпали 260 вызовов 56 методов на смоделированных данных.
3. ✅ На коде выпуска с дополнительными пакетами прошли golden (172) и покрытие (215 сценариев, 2 000 повторов) без пропусков. Ожидаемые отказы T7.3 и T8.3 прежние, пробелов в 106 проверяемых методах нет. Из 216 прежних сценариев 215 дали те же числа, в одном для `synth.sdid` смещение сдвинулось на 0,0000025 стандартной ошибки из-за весов периодов. Golden и сверка с пятью библиотеками совпали с 0.10.0.
4. ✅ 74 вызова дали в 0.10.0 и 0.11.0 одинаковые числа, выводы и предупреждения, 74 файла JSON от 0.10.0 читаются. Сигнатуры не менялись. Быстрые тесты вместе с симуляциями на 300 повторов прошли (2 112, пропущено 33).
5. ✅ Из wheel 0.11.0 (459 986 байт) выполнены все примеры обоих README на самых старых и самых новых версиях пакетов, вывод совпал со страницами. На Python 3.11 и 3.15 в чистых окружениях выполнены quickstart, geo_launch и пример со страницы PyPI.
6. ✅ [PR № 7](https://github.com/klipbn/causal_inference_prodlift/pull/7) слит в main на 3855c7d. [CI](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53302306132) и [проверка мостов](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53302306077) прошли. На коммит слияния отправлен аннотированный тег v0.11.0, [сайт](https://klipbn.github.io/causal_inference_prodlift/) обновлён, опубликован [GitHub Release](https://github.com/klipbn/causal_inference_prodlift/releases/tag/v0.11.0).
7. ✅ [Сборка выпуска](https://github.com/klipbn/causal_inference_prodlift/actions/runs/53305994185) и обе проверки установки прошли. Архивы GitHub побайтно совпали с локальными. Развёртывание подтвердил агент по прямому «да» владельца. На [PyPI](https://pypi.org/project/prodlift/0.11.0/) проверены SHA-256, обе подписи издателя, текст страницы, обложка и 17 ссылок из описания. На Python 3.11 и 3.15 в чистых окружениях из PyPI выполнены quickstart и пример со страницы пакета. Оба дали HTML-отчёты.
8. ✅ Журнал обновлён, версия для разработки 0.12.0.dev0 слита в main в [PR № 8](https://github.com/klipbn/causal_inference_prodlift/pull/8).
