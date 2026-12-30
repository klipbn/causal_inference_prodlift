# Первый отчёт

В корне репозитория установите библиотеку через uv с Python 3.14.
Сохраните код на Python в `study.py` и выполните `uv run --no-sync python study.py`.

```sh
uv sync --locked --python 3.14 --no-default-groups
```

## Расширять ли доставку?

Допустим, с заказа остаётся 120 рублей. На запуск в 300 городах потребуется
9 млн рублей. Горизонт решения — 26 недель.

```python
import prodlift as lift

panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
study = lift.Study(
    panel,
    question="Стало ли больше заказов после запуска доставки?",
    assignment="staged",
    decision=lift.Decision(unit_value=120, scale=300, cost=9_000_000, horizon=26, min_effect=5),
    lang="ru",
)
print(study.plan())
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
result = study.run()
study.refute()
study.report("report.html", format="html")
```

Откройте `report.html`. Прирост в примере ниже порога окупаемости
(около 9,62 заказа на город в неделю). Изучите интервал и ложные запуски
на истории. Если оценки расходятся, покажите обе и разберите причину.

## Свои города

Замените строку симуляции кодом ниже. В CSV нужна строка на город и неделю.
Нумеруйте недели целыми числами по общему календарю. Повторите номер первой
недели запуска во всех строках города, для контроля укажите ноль.
Сохраните контрольные города и историю до запуска.

```python
import pandas as pd

df = pd.read_csv("orders.csv", encoding="utf-8")
panel = lift.Panel(df, "city", "week", "orders", cohort="launch_week")
```

Замените вопрос и затраты. Если план невыполним, остановитесь после `plan()`
и [пересмотрите выбор метода](choose.md).
