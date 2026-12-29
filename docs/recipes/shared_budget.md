# Когда общий бюджет завышает эффект

Спрос в тестовой группе растёт на 10%. У 70% рекламодателей спрос обычно
выше лимита. Если обе группы расходуют одни деньги, тест забирает часть
бюджета контроля. Разность расходов включает этот перенос.

Запустите из корня проекта после установки зависимостей одной командой.

```sh
sed -n '/^```python$/,/^```$/p' docs/recipes/shared_budget.md | sed '1d;$d' | .venv/bin/python
```

```python
import prodlift as lift

sample = lift.sim.market(n=3000, lift=0.10, seed=0)
trial = sample.data
study = lift.Study(trial, question="Как изменится расход?", assignment="random", shared_budget=True)
plan = study.plan()
assert plan.recommended == "experiment.budget_split" and plan.executable
study.declare(plan.recommended, metric="split")
effect = study.run().effect
naive = study.explore("experiment.mean", metric="y")
assert any(c.critical and c.status == "fail" for c in naive.checks)
assert naive.claim == "association" and effect.claim == "causal"
ci = effect.relative
truth = sample.truth["relative"]
assert ci.low <= truth <= ci.high
print(f"Общий бюджет {naive.relative.value:+.2%}")
print(f"Раздельные лимиты {ci.value:+.2%}  95% ДИ [{ci.low:+.2%}, {ci.high:+.2%}]")
print(f"Истина симуляции {truth:+.2%}")
```

Получится +9,81% против +1,76% при истине +1,73%. Генератор моделирует
два разных способа расходования денег на одном спросе. Из одного журнала
общего расхода восстановить результат разделения нельзя.

До запуска заведите независимые лимиты без переносов. Каждому рекламодателю
(`advertiser`) нужны две строки, по одной на вариант. Укажите одинаковый полный
`budget`, долю трафика `traffic` и фактически выделенный `allocation`.
Лимит равен произведению бюджета и доли. В `split` запишите расход из отдельного
счёта. Совпадение чисел само по себе не доказывает изоляцию счетов.
Доля меньше 10% вызывает предупреждение. Это практический порог для проверки
темпа расхода, универсальной безопасной доли нет.

Для ценности добавьте метрику Mean из тех же отдельных счетов и вызовите
`lift.experiment.budget_split(trial, metric="value", spend="split")`.
Метод приводит каждую строку к половине трафика и учитывает зависимость
двух наблюдений рекламодателя. Абсолютный эффект дан на половину рынка
в среднем на рекламодателя. Интервал предполагает независимость рекламодателей.

[Разделение бюджета](https://arxiv.org/abs/2012.08724) ·
[Искажение при общем лимите](https://arxiv.org/abs/1605.09171) ·
[Влияние темпа расхода](https://arxiv.org/abs/2402.07322)
