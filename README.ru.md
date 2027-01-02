<div align="center">

<img src="docs/_static/mark.svg" width="64" alt="">

# prodlift

**Сработал ли запуск и стоил ли он своих денег?**

Причинный анализ на Python для продуктовых и рекламных команд

[English](README.md) · [Документация](https://klipbn.github.io/causal_inference_prodlift/ru/index.html) · [История изменений](CHANGELOG.md)

[![PyPI](https://img.shields.io/pypi/v/prodlift?color=006876)](https://pypi.org/project/prodlift/)
[![Версии Python](https://img.shields.io/pypi/pyversions/prodlift?color=006876)](https://pypi.org/project/prodlift/)
[![Тесты](https://github.com/klipbn/causal_inference_prodlift/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/klipbn/causal_inference_prodlift/actions/workflows/ci.yml)
[![Лицензия MIT](https://img.shields.io/badge/license-MIT-006876)](LICENSE)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/readme/cover-ru-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/_static/readme/cover-ru-light.svg">
  <img src="docs/_static/readme/cover-ru-light.svg" width="100%" alt="После запуска доставки число заказов на город в неделю выросло примерно с 12 до 20, а оценка без доставки осталась около 12. Эффект 7,66 заказа, 95%-й интервал от 7,15 до 8,18. Для окупаемости нужно 9,62, поэтому вердикт «остановить».">
</picture>

Вы сообщаете prodlift, кто и когда получил изменение. Библиотека находит сравнения, которые допускают ваши данные, оценивает эффект с интервалом, пытается опровергнуть результат и считает, окупается ли изменение. Она подходит для A/B-тестов и для случаев, когда никто ничего не рандомизировал: поэтапных запусков, региональных кампаний, ценовых порогов, функций, которые люди включают сами.

- 123 метода в одном реестре, 106 из них проверены на эталонных результатах или на симуляциях с известным эффектом.
- В каждом результате сказано, что можно утверждать: причину, причину при оговорённых допущениях или только разницу.
- Результаты, предупреждения и отчёты выводятся на русском и английском.
- Для работы достаточно NumPy, pandas и SciPy, а данные остаются на вашем компьютере.

[Быстрый старт](#quick-start) · [Выбор метода](#choose) · [Примеры](#examples) · [Ваши данные](#data) · [Как читать результат](#result) · [Все методы](#methods) · [Дополнения](#extras)

## Установка

```sh
python -m pip install prodlift
```

Нужен Python 3.11 или новее.

<a id="quick-start"></a>

## Быстрый старт

Доставку запустили в 20 городах из 40, в разные недели. Достаточно ли выросли заказы, чтобы запускать её ещё в 300 городах? В таблице одна строка на город и неделю. `launch` — первая неделя с доставкой. У городов без неё там `inf`, но подойдёт и пустая ячейка, и 0. `size` измерили до запуска.

| city | week | orders | launch | size |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 9.6 | inf | -1.04 |
| 2 | 12 | 12.6 | 13 | 0.75 |
| 2 | 13 | 19.8 | 13 | 0.75 |

Данные смоделированы, истинный эффект равен восьми заказам. Пример работает без интернета, и видно, насколько близка оценка.

```python
import prodlift as lift

df = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data.data
df = df[["unit", "t", "y", "g", "x"]]
df.columns = ["city", "week", "orders", "launch", "size"]

panel = lift.Panel(df, "city", "week", "orders", cohort="launch", covariates=("size",))
study = lift.Study(
    panel,
    question="Запускать ли доставку ещё в 300 городах?",
    assignment="staged",
    decision=lift.Decision(unit_value=120, scale=300, horizon=26, cost=9_000_000),
    lang="ru",
)
study.plan()
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
study.run()
study.refute()
study.report("report.html")

effect = study.result.effect.absolute
print(f"{effect.value:.2f} [{effect.low:.2f}, {effect.high:.2f}]", study.result.verdict.code)
```

```text
7.66 [7.15, 8.18] stop
```

Доставка добавила **7,66 заказа на город в неделю**, 95%-й интервал от 7,15 до 8,18. Один заказ приносит 120 рублей, запуск стоит 9 миллионов, поэтому для окупаемости за 26 недель нужно 9,62 заказа. Весь интервал ниже, и вердикт — `stop`, то есть «остановить». Полный отчёт сохранён в `report.html`.

| Шаг | Что происходит |
| --- | --- |
| `Panel` | Вы называете столбцы, библиотека проверяет таблицу: дубли, пропуски, даты запуска |
| `Study` | Фиксирует вопрос, способ запуска по городам и ценность заказа |
| `plan()` | Показывает, какие методы подходят к данным и чем не подходят остальные |
| `declare()` | Закрепляет основной метод и два запасных до того, как вы увидите результат |
| `run()` | Оценивает эффект, выполняет проверки и переводит эффект в деньги |
| `refute()` | Ищет эффект там, где его быть не может: на более ранней дате, со случайным признаком, без одного из городов |
| `report()` | Сохраняет HTML, Markdown или JSON, формат выбирает по имени файла |

Любой метод можно вызвать и напрямую, без исследования. Так устроены примеры ниже.

<a id="choose"></a>

## Выбор метода

Найдите картинку, похожую на ваши данные. Каждая ведёт к примеру.

<table>
<tr>
<td width="33%" valign="top"><a href="#ab"><img src="docs/_static/readme/ab.svg" alt="Две пересекающиеся кривые распределения, одна сдвинута вправо"></a><br><b>A/B-тест</b><br>Участников разделили случайно<br><a href="#ab"><code>experiment.mean</code></a> <a href="#ab"><code>experiment.cuped</code></a></td>
<td width="33%" valign="top"><a href="#staged"><img src="docs/_static/readme/staged.svg" alt="Строки меняют цвет одна за другой, две не меняют"></a><br><b>Поэтапный запуск</b><br>Города или магазины запускали в разные даты<br><a href="#staged"><code>did.att_gt</code></a> <a href="#staged"><code>did.honest</code></a></td>
<td width="33%" valign="top"><a href="#region"><img src="docs/_static/readme/region.svg" alt="Одна линия отрывается от нескольких похожих"></a><br><b>Один регион</b><br>Изменение было в одном месте, в похожих его не было<br><a href="#region"><code>synth.sdid</code></a> <a href="#region"><code>synth.sc</code></a></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="#geo"><img src="docs/_static/readme/geo.svg" alt="Карта из плиток, шесть из них выделены"></a><br><b>Региональная кампания</b><br>Вы сами решаете, где пойдёт реклама<br><a href="#geo"><code>geo.design</code></a> <a href="#geo"><code>geo.lift</code></a></td>
<td width="33%" valign="top"><a href="#switchback"><img src="docs/_static/readme/switchback.svg" alt="Линия растёт в выделенных блоках и падает между ними"></a><br><b>Включаем и выключаем</b><br>Рынок один, изменение включают по расписанию<br><a href="#switchback"><code>switchback.design</code></a> <a href="#switchback"><code>switchback.effect</code></a></td>
<td width="33%" valign="top"><a href="#series"><img src="docs/_static/readme/series.svg" alt="Линия поднимается выше собственного пунктирного прогноза"></a><br><b>Один временной ряд</b><br>Изменение получили все в один день<br><a href="#series"><code>series.its</code></a> <a href="#series"><code>series.structural</code></a></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="#cutoff"><img src="docs/_static/readme/cutoff.svg" alt="Точки справа от пунктирного порога лежат заметно выше"></a><br><b>Порог</b><br>Бесплатная доставка от 50, кредит от 600 баллов<br><a href="#cutoff"><code>rdd.sharp</code></a> <a href="#cutoff"><code>rdd.density</code></a></td>
<td width="33%" valign="top"><a href="#invitation"><img src="docs/_static/readme/invitation.svg" alt="В ряду, получившем письмо, участвует больше людей"></a><br><b>Случайное приглашение</b><br>Приглашали случайно, участвовать решали сами<br><a href="#invitation"><code>iv.tsls</code></a> <a href="#invitation"><code>iv.effective_f</code></a></td>
<td width="33%" valign="top"><a href="#choice"><img src="docs/_static/readme/choice.svg" alt="Два облака точек, которые пересекаются лишь частично"></a><br><b>Люди выбрали сами</b><br>Пользователи сами включили функцию<br><a href="#choice"><code>obs.aipw</code></a> <a href="#choice"><code>sens.tipping_point</code></a></td>
</tr>
</table>

Есть и другие примеры: [размер выборки](#sample-size), [переток продаж между продуктами](#cannibalization), [поздние конверсии](#late), [таргетинг](#targeting), [падение метрики](#mix) и [таблицы, которые не помещаются в память](#sql). Как выбрать метод, словами рассказано в [руководстве](docs/ru/choose.md).

<a id="examples"></a>

## Примеры

Любой пример можно скопировать и запустить. Данные смоделированы, поэтому результат легко сравнить с истинным эффектом. Пример о Калифорнии использует открытые данные. После знака ± стоит стандартная ошибка, 95%-й интервал — примерно две таких в каждую сторону.

<a id="ab"></a>
<details open>
<summary><b>A/B-тест.</b> Принёс ли новый экран оплаты больше заказов?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(1)
n = 6000
df = pd.DataFrame({"variant": rng.choice(["old", "new"], n), "orders_before": rng.gamma(2, 2, n)})
df["orders"] = df.orders_before + rng.normal(0, 2, n) + 0.3 * (df.variant == "new")

orders = lift.Mean("orders", column="orders", covariates=("orders_before",))
trial = lift.Trial(df, variant="variant", control="old", metrics=(orders,))
print("Доли групп:", lift.design.srm(trial).status)
print(lift.experiment.mean(trial, metric="orders").summary("ru"))
print(lift.experiment.cuped(trial, metric="orders").summary("ru"))
```

```text
Доли групп: pass
orders. Запуск изменил показатель на 0,237 ± 0,090
orders. Запуск изменил показатель на 0,269 ± 0,051
```

Истинный эффект равен 0,3. `cuped` учитывает ещё и заказы до теста, поэтому ошибка почти вдвое меньше. Если на пользователя приходится несколько строк, передайте `unit="user_id"`. Для CTR и среднего чека возьмите `lift.Ratio` и `experiment.ratio`.

</details>

<a id="staged"></a>
<details>
<summary><b>Поэтапный запуск.</b> Как эффект доставки менялся по неделям?</summary>

```python
import prodlift as lift

df = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data.data
df = df[["unit", "t", "y", "g", "x"]]
df.columns = ["city", "week", "orders", "launch", "size"]
panel = lift.Panel(df, "city", "week", "orders", cohort="launch", covariates=("size",))

effect = lift.did.att_gt(panel, aggregate="event", base="universal", balance_horizon=4)
print(effect.summary("ru"))
weeks = effect.tables["event"].query("-3 <= event <= 4")
print(weeks[["event", "att", "low", "high"]].round(1).to_string(index=False))
print(lift.did.honest(effect).summary("ru"))
```

```text
orders. При выполнении допущений запуск изменил показатель на 7,61 ± 0,26
 event  att  low  high
    -3 -0.5 -1.2   0.1
    -2  0.1 -0.7   0.8
    -1  0.0  0.0   0.0
     0  7.8  7.2   8.3
     1  7.6  6.8   8.4
     2  7.8  7.1   8.5
     3  7.6  7.0   8.3
     4  7.3  6.5   8.1
Ни один интервал на проверенной сетке не включает ноль.
```

`event` — номер недели от запуска. До запуска разница держится около нуля, как и должно быть. Затем `did.honest` проверяет, насколько могут разойтись тренды, прежде чем вывод изменится.

</details>

<a id="region"></a>
<details>
<summary><b>Один регион.</b> Снизил ли табачный налог в Калифорнии продажи сигарет?</summary>

В данных Калифорния и ещё 38 штатов с 1970 по 2000 год. При первом запуске скачивается открытый файл, его SHA-256 проверяется. Proposition 99 приняли в конце 1988 года, поэтому 1989 — первый полный год.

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

По оценке, продажи снизились **на 15,6 пачки на человека в год**, 95%-й интервал от −47,4 до +16,2. Он включает ноль, так что одних этих данных для вывода мало. Синтетическая разность разностей сравнивает Калифорнию со взвешенной смесью других штатов и предполагает, что без налога их тренды остались бы параллельными.

</details>

<a id="geo"></a>
<details>
<summary><b>Региональная кампания.</b> Где показывать рекламу и окупилась ли она?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(1)


def sales(days, test=(), campaign=0):
    """Дневные продажи в 30 регионах. Кампания добавляет 12 в день в каждом тестовом."""
    region, day = np.indices((30, days))
    ads = np.isin(region, test) & (day >= days - campaign)
    amount = np.linspace(50, 200, 30)[region] + rng.normal(0, 10, region.shape) + 12 * ads
    table = {"region": region, "day": day, "sales": amount, "ads": ads.astype(int)}
    return pd.DataFrame({name: values.ravel() for name, values in table.items()})


history = lift.Panel(sales(60), "region", "day", "sales", treated="ads")
plan = lift.geo.design(history, n_test=6, horizon=14, candidates=20)
print("Тестовые регионы:", *plan.test)
print(f"Заметим прирост от {plan.mde:.0%}")

campaign = lift.Panel(sales(74, plan.test, 14), "region", "day", "sales", treated="ads")
effect = lift.geo.lift(campaign, spend=500)
print(effect.summary("ru"))
value, low, high = effect.iroas
print(f"Доход на рубль расходов: {value:.1f} [{low:.1f}, {high:.1f}]")
```

```text
Тестовые регионы: 13 16 18 21 22 27
Заметим прирост от 3%
sales. При выполнении допущений запуск изменил показатель на 10,5 ± 1,8
Плацебо по единицам. Минимальное p-значение 0.0049751
Доход на рубль расходов: 1.8 [1.2, 2.4]
```

`geo.design` прогоняет прошлые недели и находит регионы, продажи которых хорошо предсказываются по остальным. Истинный доход на рубль здесь равен 2.

</details>

<a id="switchback"></a>
<details>
<summary><b>Включаем и выключаем.</b> Приносит ли скидка на доставку заказы, если рынок у всех общий?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

# Четыре города, четыре недели по часам. Скидка может действовать ещё час после отключения.
plan = lift.switchback.design(periods=28 * 24, clusters=4, carryover=1)

rng = np.random.default_rng(1)
city, hour = np.indices(plan.schedule.shape)
on = plan.schedule.astype(int)
orders = 100 + 20 * np.sin(hour * np.pi / 12) + 6 * on + rng.normal(0, 5, on.shape)
table = {"city": city, "hour": hour, "discount": on, "orders": orders}
df = pd.DataFrame({name: values.ravel() for name, values in table.items()})

panel = lift.Panel(df, "city", "hour", "orders", treated="discount")
effect = lift.switchback.effect(panel, carryover=1, starts=plan.starts, assignment=plan.assignment)
print(effect.summary("ru"))
```

```text
orders. Запуск изменил показатель на 6,85 ± 0,56
```

Делить пользователей здесь нельзя: если половина заказывает чаще, курьеры опаздывают и ко второй половине. `plan.schedule` показывает, когда включать скидку в каждом городе. Истинный эффект равен 6.

</details>

<a id="series"></a>
<details>
<summary><b>Один временной ряд.</b> После редизайна заказов стало больше. Это сильнее обычного тренда?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(4)
week = np.arange(104)
orders = 500 + 2 * week + 40 * (week >= 78) + rng.normal(0, 15, 104)
df = pd.DataFrame({"week": week, "orders": orders})

series = lift.Series(df, time="week", outcome="orders", start=78)
print(lift.series.its(series).summary("ru"))
```

```text
orders. Отклонение от прогноза 35,7 ± 5,2
Тест Стьюдента, ошибка — большая из HAC с лагом 4 и ошибки при автокорреляции первого порядка.
```

Истинный сдвиг равен 40. Сравнивать не с кем, поэтому библиотека говорит об отклонении от прогноза и не называет причину. Любое другое событие той же недели выглядело бы так же.

</details>

<a id="cutoff"></a>
<details>
<summary><b>Порог.</b> Чаще ли оплачивают корзину, если доставка от 50 бесплатна?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(1)
basket = rng.uniform(20, 80, 20_000)
paid = rng.random(20_000) < 0.4 + 0.004 * (basket - 50) + 0.12 * (basket >= 50)
df = pd.DataFrame({"basket": basket, "paid": paid.astype(int)})

data = lift.CrossSection(df, "paid", running="basket", cutoff=50)
print("Нет скопления у порога:", lift.rdd.density(data).status)
print(lift.rdd.sharp(data).summary("ru"))
```

```text
Нет скопления у порога: pass
paid. При выполнении допущений запуск изменил показатель на 0,140 ± 0,036
```

Корзины на 49 и 51 похожи во всём, кроме доставки, поэтому скачок у 50 и есть её эффект. Истинный скачок равен 0,12. Если покупатели докладывают товары, чтобы дотянуть до 50, `rdd.density` предупредит об этом.

</details>

<a id="invitation"></a>
<details>
<summary><b>Случайное приглашение.</b> Помогает курс или на него идут самые мотивированные?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(9)
invited = rng.integers(0, 2, 4000)
motivation = rng.random(4000)
joined = (motivation + 0.4 * invited > 0.7).astype(int)
score = 50 + 10 * motivation + 5 * joined + rng.normal(0, 3, 4000)
df = pd.DataFrame({"invited": invited, "joined": joined, "score": score})
print("Участники минус остальные:", round(df.groupby("joined").score.mean().diff()[1], 1))

data = lift.CrossSection(df, "score", "joined", instruments=("invited",))
reason = "В письме есть только ссылка на запись"
print(lift.iv.tsls(data, assume_exclusion=True, exclusion=reason).summary("ru"))
```

```text
Участники минус остальные: 9.1
score. При выполнении допущений запуск изменил показатель на 4,65 ± 0,34 · Anderson-Rubin HC1 95% [3,94741; 5,28911]
Эффективная F = 705.00 ≥ 23.109.
По допущению пользователя инструмент не влияет на исход напрямую. Проверить это допущение по этим данным нельзя. В письме есть только ссылка на запись
```

Истинный эффект равен 5. Простое сравнение почти удваивает его, потому что мотивированные люди и записываются чаще, и набирают больше баллов. Случайное приглашение это исправляет. Вам нужно объяснить, почему письмо не могло повлиять на балл иначе, и объяснение попадёт в результат.

</details>

<a id="choice"></a>
<details>
<summary><b>Люди выбрали сами.</b> Тратят ли пользователи больше именно из-за функции?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(5)
n = 5000
activity = rng.gamma(2, 2, n)
feature = (rng.random(n) < 1 / (1 + np.exp(2 - 0.5 * activity))).astype(int)
spend = 100 + 20 * activity + 15 * feature + rng.normal(0, 30, n)
df = pd.DataFrame({"activity": activity, "feature": feature, "spend": spend})
print("С функцией минус без неё:", round(df.groupby("feature").spend.mean().diff()[1], 1))

data = lift.CrossSection(df, "spend", "feature", covariates=("activity",))
effect = lift.obs.aipw(data)
print(effect.summary("ru"))
print("Смещение, при котором эффект исчезнет:", round(lift.sens.tipping_point(effect).shift, 1))
```

```text
С функцией минус без неё: 70.0
spend. Причина не доказана. Разница между группами 15,6 ± 1,3
Смещение, при котором эффект исчезнет: 15.6
```

Активные пользователи и функцию включают чаще, и сами по себе тратят больше. С поправкой на активность оценка близка к истинным 15. Но разницу может объяснять и то, чего вы не измерили, поэтому в результате остаются слова «Причина не доказана».

</details>

<a id="sample-size"></a>
<details>
<summary><b>Размер выборки.</b> Сколько пользователей нужно для теста?</summary>

```python
import prodlift as lift

# Конверсия 5%. Важно заметить изменение на полпроцентного пункта.
sd = (0.05 * 0.95) ** 0.5
print("Пользователей в группе:", round(lift.design.sample_size(sd, effect=0.005)))
print("С CUPED:", round(lift.design.sample_size(sd, effect=0.005, r2=0.3)))
print(f"Минимальный заметный эффект при 50 000 в группе: {lift.design.mde(sd, n=50_000):.4f}")
```

```text
Пользователей в группе: 29826
С CUPED: 20878
Минимальный заметный эффект при 50 000 в группе: 0.0039
```

По умолчанию мощность 80%, доля ложных срабатываний 5%. `r2` — доля разброса, которую объясняют данные до теста.

</details>

<a id="cannibalization"></a>
<details>
<summary><b>Переток продаж.</b> Не выросла ли доставка за счёт самовывоза?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(6)
variant = np.arange(8000) % 2
delivery = rng.poisson(1 + 0.25 * variant)
pickup = rng.poisson(2 - 0.18 * variant)
df = pd.DataFrame({"variant": variant, "delivery": delivery, "pickup": pickup})

metrics = (lift.Mean("delivery", "delivery"), lift.Mean("pickup", "pickup"))
trial = lift.Trial(df, "variant", 0, metrics)
print(lift.experiment.cannibalization(trial, own="delivery", siblings=["pickup"]).summary("ru"))
```

```text
delivery. Запуск изменил показатель на 0,242 ± 0,023
pickup. Запуск изменил показатель на -0,161 ± 0,031
total. Запуск изменил показатель на 0,081 ± 0,039
```

Доставка прибавила 0,24 заказа на пользователя, но две трети из них пришли из самовывоза. Последняя строка — чистое изменение.

</details>

<a id="late"></a>
<details>
<summary><b>Поздние конверсии.</b> Конверсия упала или заказы ещё не дошли?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

# 1000 кликов в день. 100 из них станут заказами, поровну в каждый из десяти дней.
click_day = np.repeat(np.arange(35), 1000)
user = np.arange(35_000) % 1000
order_day = np.where(user < 100, click_day + user % 10, np.nan)
order_day[order_day >= 35] = np.nan
df = pd.DataFrame({"click_day": click_day, "order_day": order_day})

result = lift.longterm.maturity(
    df, exposed_at="click_day", converted_at="order_day", as_of=35, horizon=10
)
print(result.table[["raw", "share"]].tail(4))
print(result.summary("ru"))
```

```text
         raw  share
cohort             
31      0.04    0.4
32      0.03    0.3
33      0.02    0.2
34      0.01    0.1
Оценка за горизонт 0.1 (95% ДИ от 0.096608 до 0.10339)
```

`raw` — конверсия, которая видна сегодня, и кажется, что она падает. `share` — часть итогового результата, которая уже пришла: через день это только 10%. Когда у заказов есть полные десять дней, конверсия по-прежнему 10%.

</details>

<a id="targeting"></a>
<details>
<summary><b>Таргетинг.</b> Кому делать предложение?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(0)
visits = rng.integers(0, 11, 6000)
offer = rng.integers(0, 2, 6000)
margin = 50 + visits + offer * 6 * (visits - 4) + rng.normal(0, 10, 6000)
df = pd.DataFrame({"visits": visits, "offer": offer, "margin": margin})

train, test = (
    lift.CrossSection(half.reset_index(drop=True), "margin", "offer", covariates=("visits",))
    for half in (df[:3000], df[3000:])
)
model = lift.uplift.learner(train)
print(lift.uplift.policy(test, model, cost=5).summary("ru"))
```

```text
Таргетинг выгоднее показа всем.
Показать, если эффект × 1.0 превышает 5.
Доля 52.9%, общие затраты 7930.
Прирост на человека к «никому» 8.64 (95% ДИ [7.983, 9.296]).
Прирост на человека к «всем» 8.023 (95% ДИ [7.411, 8.635]).
```

Предложение помогает частым посетителям и раздражает остальных. Модель узнаёт это на одной половине пользователей, а выигрыш измеряется на другой.

</details>

<a id="mix"></a>
<details>
<summary><b>Метрика упала.</b> Реклама стала хуже или изменилась аудитория?</summary>

```python
import pandas as pd
import prodlift as lift

before = pd.DataFrame({"device": ["mobile", "desktop"], "ctr": [2.0, 6.0], "views": [400, 600]})
after = pd.DataFrame({"device": ["mobile", "desktop"], "ctr": [2.1, 6.1], "views": [700, 300]})
parts = lift.explain.kitagawa(before, after, by="device", rate="ctr", weight="views")
print(parts.summary("ru"))
```

```text
Изменение метрики -1.1
Уровень +0.1
Состав -1.2
```

CTR снизился на 1,1 пункта, хотя на обоих устройствах вырос. Показы переместились в мобильную версию, где CTR ниже.

</details>

<a id="sql"></a>
<details>
<summary><b>Большие таблицы.</b> Как посчитать тест, не загружая строки?</summary>

Для примера нужен DuckDB: `python -m pip install duckdb`.

```python
import duckdb
import prodlift as lift

db = duckdb.connect()
db.execute("""
    CREATE VIEW events AS
    SELECT i // 2 AS user_id, user_id % 2 AS variant, i % 10 + variant AS revenue
    FROM range(2000000) AS t(i)
""")
query = lift.sql.moments(
    "events", unit="user_id", variant="variant", metrics=["revenue"], dialect="duckdb"
)
moments = db.sql(query).df()
print(len(moments), "строки вместо 2 000 000")

data = lift.Aggregates.from_table(moments, "variant", ["revenue"])
trial = lift.Trial(data, "variant", 0, (lift.Mean("revenue", "revenue"),))
print(lift.experiment.mean(trial, metric="revenue").summary("ru"))
```

```text
2 строки вместо 2 000 000
revenue. Запуск изменил показатель на 2,000 ± 0,011
```

Суммы считает база и возвращает по строке на группу. Этого хватает для средних, отношений и CUPED. Библиотека только пишет запрос, выполняете вы его своим клиентом.

</details>

<a id="data"></a>

## Ваши данные

Выберите контейнер по тому, что означает одна строка, и назовите столбцы.

| Одна строка — это | Контейнер | Пример |
| --- | --- | --- |
| участник теста | `Trial` | `lift.Trial(df, "variant", "old", (lift.Mean("orders", "orders"),))` |
| город за неделю | `Panel` | `lift.Panel(df, "city", "week", "orders", cohort="launch")` |
| пользователь, измеренный один раз | `CrossSection` | `lift.CrossSection(df, "spend", "feature", covariates=("activity",))` |
| неделя | `Series` | `lift.Series(df, "week", "orders", start=78)` |

- Подходят таблицы pandas, Polars, PyArrow и DuckDB.
- Повторы ключей, пропуски и невозможные даты вызывают ошибку с названием столбца.
- В `Panel` столбец `cohort` — первый полный период с изменением. Если запуск пришёлся на середину недели, добавьте `cohort_meaning="includes_launch"`. Если изменение включают и выключают, передайте столбец из 0 и 1 в `treated`.

<a id="result"></a>

## Как читать результат

Каждая оценка возвращает `Effect`.

| Поле | В быстром старте |
| --- | --- |
| `effect.absolute` | 7,66 [7,15; 8,18] заказа на город в неделю |
| `effect.relative` | 0,63 [0,56; 0,72], то есть прирост 63% |
| `effect.observed`, `effect.counterfactual` | 19,7 заказа с доставкой, без неё ожидалось 12,1 |
| `effect.claim` | `causal_if`, см. ниже |
| `effect.checks` | Все проверки со статусом и пояснением |
| `effect.tables` | Подробности: эффект по неделям, веса доноров и другое |
| `effect.summary("ru")` | Одно предложение на выбранном языке |

`claim` подсказывает, какие слова допускает дизайн исследования.

| `claim` | Когда | Что можно сказать |
| --- | --- | --- |
| `causal` | Изменение назначали случайно | «Новый экран оплаты добавил 0,27 заказа» |
| `causal_if` | Сравнение опирается на допущение | «Если бы тренды городов совпадали, доставка добавила 7,7 заказа» |
| `association` | Люди выбирали сами | «При той же активности пользователи с функцией тратят на 16 больше» |
| `forecast` | Сравнивать не с кем | «Заказов на 36 больше прогноза» |
| `accounting` | Метрику разложили на части | «1,2 пункта падения объясняет состав аудитории» |

Если передать `Decision`, исследование вынесет вердикт.

| `verdict.code` | Когда |
| --- | --- |
| `ship` | Вероятность прибыли не меньше 90%, и эффект скорее всего достигает `min_effect`. Если задан `max_loss`, убыток при плохом исходе его не превышает |
| `stop` | Вероятность прибыли не больше 10% |
| `more_data` | Всё, что между ними. Если возможно, библиотека подскажет, сколько данных нужно |
| `no_claim` | Дизайн не позволяет говорить о причине |

<a id="methods"></a>

## Все методы

Откройте группу, чтобы узнать, для чего нужен каждый метод. Название ведёт на страницу с допущениями, формулами, примером и источниками (на английском).

Метод — это функция: `did.att_gt` вызывается как `lift.did.att_gt(panel)`. В таблицах указаны обязательные аргументы. `trial`, `panel`, `cs` и `series` — контейнеры из раздела [«Ваши данные»](#data), `effect` — результат другого метода. `lift.methods()` возвращает весь реестр таблицей.

<!-- methods -->

<details>
<summary><b>Спланировать и проверить эксперимент</b><br>design: sample_size, mde, srm, aa, backtest</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`design.sample_size`](https://klipbn.github.io/causal_inference_prodlift/methods/design.sample_size.html) | Сколько участников нужно в контроле, чтобы заметить эффект заданного размера | `metric, effect` | validated |
| [`design.mde`](https://klipbn.github.io/causal_inference_prodlift/methods/design.mde.html) | Какой наименьший эффект можно заметить на имеющемся трафике | `metric, n` | validated |
| [`design.srm`](https://klipbn.github.io/causal_inference_prodlift/methods/design.srm.html) | Совпали ли доли групп с планом. Расхождение обычно означает сбой назначения или потерянные строки | `trial` | certified |
| [`design.aa`](https://klipbn.github.io/causal_inference_prodlift/methods/design.aa.html) | Верны ли стандартные ошибки. Много раз случайно делит историю, где эффекта нет | `trial` | validated |
| [`design.backtest`](https://klipbn.github.io/causal_inference_prodlift/methods/design.backtest.html) | Как метод ведёт себя на вашей истории до запуска: ложные срабатывания, смещение и мощность | `panel, method, horizon` | validated |

</details>

<details>
<summary><b>A/B-тесты</b><br>experiment: mean, ratio, quantile, cuped, cupac, stratified, cluster, sequential, cace, interaction, holdout, cannibalization, budget_split, shrinkage</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`experiment.mean`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.mean.html) | Разница средних: заказы, выручка, конверсия | `trial, metric` | certified |
| [`experiment.ratio`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.ratio.html) | Разница отношений сумм, например CTR или среднего чека, когда у пользователя много показов или заказов | `trial, metric` | certified |
| [`experiment.quantile`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.quantile.html) | Разница медиан или других квантилей, например 95-го перцентиля времени загрузки | `trial, metric` | validated |
| [`experiment.cuped`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cuped.html) | Та же разница с более узким интервалом за счёт метрики до эксперимента | `trial, metric` | certified |
| [`experiment.cupac`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cupac.html) | Как CUPED, но с прогнозом по нескольким признакам, известным до эксперимента | `trial, metric, features` | validated |
| [`experiment.stratified`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.stratified.html) | Сравнивает участников внутри стран, платформ и других страт и объединяет результаты с общими весами | `trial, metric` | validated |
| [`experiment.cluster`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cluster.html) | Случайно назначали целые города, магазины или команды | `trial, metric` | certified |
| [`experiment.sequential`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.sequential.html) | Вы смотрите на тест каждый день и хотите остановить его, как только результат ясен | `trial, metric` | validated |
| [`experiment.cace`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cace.html) | Изменение увидела только часть группы. Даёт эффект для тех, кто увидел его благодаря назначению | `trial, metric` | certified |
| [`experiment.interaction`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.interaction.html) | Два теста шли одновременно. Меняет ли один из них эффект другого | `trial, metric, other` | validated |
| [`experiment.holdout`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.holdout.html) | Что дали все запуски за период вместе, в сравнении с группой, которая их не видела | `trial, metric` | validated |
| [`experiment.cannibalization`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cannibalization.html) | Вырос ли продукт за счёт соседних. Даёт интервал для суммарного изменения | `trial, own, siblings` | validated |
| [`experiment.budget_split`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.budget_split.html) | У групп общий рекламный бюджет, поэтому лимит каждого рекламодателя делят между ними | `trial, metric` | validated |
| [`experiment.shrinkage`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.shrinkage.html) | Много запусков сразу. Подтягивает шумные оценки к среднему, чтобы лучшая была меньше завышена | `effects` | validated |

</details>

<details>
<summary><b>Поэтапный запуск: разность разностей</b><br>did: att_gt, imputation, etwfe, interaction_weighted, stacked, lp, switchers, staggered_random, triple, continuous, twfe, two_by_two, bacon, honest, pretrend_power</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`did.att_gt`](https://klipbn.github.io/causal_inference_prodlift/methods/did.att_gt.html) | Даты запуска разные, у части объектов запуска ещё не было. Начните с него | `panel` | certified |
| [`did.imputation`](https://klipbn.github.io/causal_inference_prodlift/methods/did.imputation.html) | Восстанавливает исход без запуска по незатронутым строкам и усредняет разницу. Хорошая вторая оценка | `panel` | certified |
| [`did.etwfe`](https://klipbn.github.io/causal_inference_prodlift/methods/did.etwfe.html) | Одна регрессия с отдельным эффектом для каждой когорты и даты. Подходит и для счётчиков, и для бинарных исходов | `panel` | certified |
| [`did.interaction_weighted`](https://klipbn.github.io/causal_inference_prodlift/methods/did.interaction_weighted.html) | Эффект по неделям после запуска, верный и при разной реакции когорт. Нужны объекты без запуска | `panel` | certified |
| [`did.stacked`](https://klipbn.github.io/causal_inference_prodlift/methods/did.stacked.html) | Строит для каждой когорты своё окно с чистым контролем, затем объединяет окна | `panel` | certified |
| [`did.lp`](https://klipbn.github.io/causal_inference_prodlift/methods/did.lp.html) | Эффект через один, два и более периодов после запуска: отдельная регрессия с чистым контролем для каждого | `panel` | validated |
| [`did.switchers`](https://klipbn.github.io/causal_inference_prodlift/methods/did.switchers.html) | Функцию включают и выключают. Даёт эффект первого переключения | `panel` | validated |
| [`did.staggered_random`](https://klipbn.github.io/causal_inference_prodlift/methods/did.staggered_random.html) | Даты запуска назначены случайно, за счёт этого интервал уже | `panel` | validated |
| [`did.triple`](https://klipbn.github.io/causal_inference_prodlift/methods/did.triple.html) | В запущенной группе подходила только часть объектов. Остальные показывают, что изменилось бы и так | `panel, eligible` | validated |
| [`did.continuous`](https://klipbn.github.io/causal_inference_prodlift/methods/did.continuous.html) | Запуск одновременный, а доза разная, например расходы на рекламу в городе | `panel, dose` | experimental |
| [`did.twfe`](https://klipbn.github.io/causal_inference_prodlift/methods/did.twfe.html) | Классическая регрессия с эффектами объектов и периодов. Верна, если эффект у всех одинаковый | `panel` | certified |
| [`did.two_by_two`](https://klipbn.github.io/causal_inference_prodlift/methods/did.two_by_two.html) | Две группы, один период до и один после | `panel` | certified |
| [`did.bacon`](https://klipbn.github.io/causal_inference_prodlift/methods/did.bacon.html) | Из каких сравнений складывается оценка did.twfe и какие из них вводят в заблуждение | `panel` | certified |
| [`did.honest`](https://klipbn.github.io/causal_inference_prodlift/methods/did.honest.html) | Насколько могут разойтись тренды, прежде чем вывод изменится | `effect` | certified |
| [`did.pretrend_power`](https://klipbn.github.io/causal_inference_prodlift/methods/did.pretrend_power.html) | Могла ли проверка до запуска заметить существенное расхождение трендов | `effect` | validated |

</details>

<details>
<summary><b>Один или несколько регионов: синтетический контроль</b><br>synth: sdid, sc, augmented, penalized, forward, robust, factor, matrix_completion, staggered, multi_outcome, trop</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`synth.sdid`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.sdid.html) | Один или несколько регионов. Допускает постоянный разрыв с контролем. Начните с него | `panel` | certified |
| [`synth.sc`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.sc.html) | Один регион. Взвешенная смесь других регионов повторяет его историю | `panel` | certified |
| [`synth.augmented`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.augmented.html) | Смесь плохо повторяет историю. Остаток исправляет гребневая регрессия | `panel` | validated |
| [`synth.penalized`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.penalized.html) | Предпочитает доноров, похожих на сам регион, далёким, которые совпадают с ним только в среднем | `panel` | validated |
| [`synth.forward`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.forward.html) | История короткая. Отбирает доноров по одному и усредняет их | `panel` | validated |
| [`synth.robust`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.robust.html) | Данные доноров шумные или с пропусками. Сначала убирает шум | `panel` | validated |
| [`synth.factor`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.factor.html) | Регионы с разной силой реагируют на общие события, например на сезон | `panel` | validated |
| [`synth.matrix_completion`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.matrix_completion.html) | Восстанавливает исходы без запуска по структуре всей таблицы | `panel` | validated |
| [`synth.staggered`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.staggered.html) | Регионы запускали в разные даты. Совмещает отдельные и общие веса | `panel` | validated |
| [`synth.multi_outcome`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.multi_outcome.html) | Несколько метрик одного региона с одним набором весов | `panels` | validated |
| [`synth.trop`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.trop.html) | Совмещает веса по времени, веса по сходству и скрытые общие факторы | `panel` | experimental |

</details>

<details>
<summary><b>Геоэксперименты и окупаемость рекламы</b><br>geo: design, lift, tbr, trimmed_match</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`geo.design`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.design.html) | Какие регионы взять, на какой срок и какой прирост получится заметить | `panel, n_test, horizon` | validated |
| [`geo.lift`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.lift.html) | Дополнительная выручка региональной кампании и доход на рубль расходов (iROAS) | `panel` | validated |
| [`geo.tbr`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.tbr.html) | Прогнозирует сумму по тестовым регионам из суммы по контрольным | `panel` | validated |
| [`geo.trimmed_match`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.trimmed_match.html) | Случайно разделённые пары регионов, среди которых есть выбросы. Отсекает самые крайние пары | `pairs, response, spend` | validated |

</details>

<details>
<summary><b>Включение и выключение на одном рынке</b><br>switchback: design, effect, randomization_test</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`switchback.design`](https://klipbn.github.io/causal_inference_prodlift/methods/switchback.design.html) | Расписание включений и эффект, который оно позволит заметить | `periods, clusters, carryover` | validated |
| [`switchback.effect`](https://klipbn.github.io/causal_inference_prodlift/methods/switchback.effect.html) | «Всегда включено» против «всегда выключено» с учётом последействия предыдущего блока | `panel` | validated |
| [`switchback.randomization_test`](https://klipbn.github.io/causal_inference_prodlift/methods/switchback.randomization_test.html) | Есть ли вообще эффект, последействие или реакция заранее | `panel, design` | experimental |

</details>

<details>
<summary><b>Есть только временной ряд</b><br>series: its, structural, counterfactual</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`series.its`](https://klipbn.github.io/causal_inference_prodlift/methods/series.its.html) | До запуска был устойчивый линейный тренд. Даёт изменение уровня и наклона | `series` | certified |
| [`series.structural`](https://klipbn.github.io/causal_inference_prodlift/methods/series.structural.html) | Уровень и сезонность плавают. Строит прогноз по признакам, на которые запуск не влиял | `series` | certified |
| [`series.counterfactual`](https://klipbn.github.io/causal_inference_prodlift/methods/series.counterfactual.html) | Берёт вашу модель прогноза и поправляет её на прошлые ошибки | `series, model` | validated |

</details>

<details>
<summary><b>Изменение получают по порогу</b><br>rdd: sharp, fuzzy, kink, local_randomization, density, placebo_cutoffs</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`rdd.sharp`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.sharp.html) | Изменение получают все, кто выше порога. Даёт эффект рядом с порогом | `cs` | certified |
| [`rdd.fuzzy`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.fuzzy.html) | Переход через порог лишь повышает шанс получить изменение | `cs` | validated |
| [`rdd.kink`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.kink.html) | У порога меняется наклон правила, например ставка субсидии | `cs` | experimental |
| [`rdd.local_randomization`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.local_randomization.html) | Рядом с порогом мало строк. Считает узкое окно экспериментом | `cs` | validated |
| [`rdd.density`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.density.html) | Подгоняли ли участники свой балл, чтобы пройти порог | `cs` | certified |
| [`rdd.placebo_cutoffs`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.placebo_cutoffs.html) | Есть ли скачки у ложных порогов и в признаках, которые меняться не должны | `cs` | validated |

</details>

<details>
<summary><b>Случайный стимул: инструментальные переменные</b><br>iv: tsls, liml, dml_pliv, dml_iivm, anderson_rubin, effective_f, shift_share</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`iv.tsls`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.tsls.html) | Случайное приглашение влияет на участие. Даёт эффект для тех, кто на него откликнулся | `cs` | certified |
| [`iv.liml`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.liml.html) | То же с несколькими инструментами. Меньше смещается, если они слабые | `cs` | certified |
| [`iv.dml_pliv`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.dml_pliv.html) | Нужно учесть много признаков, эффект у всех одинаковый | `cs` | validated |
| [`iv.dml_iivm`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.dml_iivm.html) | Много признаков, стимул и участие бинарные, эффект у всех разный | `cs` | validated |
| [`iv.anderson_rubin`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.anderson_rubin.html) | Интервал, который остаётся верным даже при слабом инструменте | `cs` | certified |
| [`iv.effective_f`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.effective_f.html) | Достаточно ли силён инструмент, чтобы на него опираться | `cs` | certified |
| [`iv.shift_share`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.shift_share.html) | Общие шоки доходят до регионов через доли отраслей или продуктов | `cs, shares, shocks` | experimental |

</details>

<details>
<summary><b>Люди выбрали сами</b><br>obs: aipw, regression, ipw, entropy_balance, cbps, match, tmle, dml_plr, dml_irm, negative_control</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`obs.aipw`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.aipw.html) | Пользователи сами включили функцию. Моделирует и выбор, и исход. Начните с него | `cs` | certified |
| [`obs.regression`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.regression.html) | Признаков немного, связь с исходом близка к линейной | `cs` | certified |
| [`obs.ipw`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.ipw.html) | Понятно, от чего зависит выбор. Веса делают группы похожими | `cs` | certified |
| [`obs.entropy_balance`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.entropy_balance.html) | Веса, при которых средние всех признаков совпадают точно | `cs` | validated |
| [`obs.cbps`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.cbps.html) | Модель выбора, настроенная на баланс признаков | `cs` | experimental |
| [`obs.match`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.match.html) | Сравнивает каждого с самыми похожими участниками из другой группы | `cs` | validated |
| [`obs.tmle`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.tmle.html) | Как AIPW, но для ограниченных метрик, например конверсии | `cs` | validated |
| [`obs.dml_plr`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.dml_plr.html) | Много признаков или числовое воздействие, например цена. Даёт один наклон | `cs` | certified |
| [`obs.dml_irm`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.dml_irm.html) | Много признаков и бинарное воздействие, можно передать свои ML-модели | `cs` | certified |
| [`obs.negative_control`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.negative_control.html) | Ищет скрытые различия по метрике, на которую изменение повлиять не могло | `cs, outcome` | validated |

</details>

<details>
<summary><b>Кому это помогает: uplift и таргетинг</b><br>uplift: learner, policy, rate, qini, gates, segments</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`uplift.learner`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.learner.html) | Прогнозирует эффект для каждого по признакам (модели S, T, X, R и DR) | `cs` | validated |
| [`uplift.policy`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.policy.html) | Кому делать предложение при заданных ценности, цене контакта и бюджете и сколько это принесёт | `cs, score` | validated |
| [`uplift.rate`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.rate.html) | Ранжирует ли модель пользователей лучше случайного порядка | `cs, score` | validated |
| [`uplift.qini`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.qini.html) | Кривые Qini и uplift для бинарного исхода | `cs, score` | certified |
| [`uplift.gates`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.gates.html) | Фактический эффект в группах от низкого прогноза к высокому | `cs, score` | validated |
| [`uplift.segments`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.segments.html) | Эффект в заранее выбранных сегментах с поправкой на множественные сравнения | `data, by` | validated |

</details>

<details>
<summary><b>Распределения, влияние на соседей и механизмы</b><br>qte: effect, changes_in_changes · interference: exposure, two_stage · mediation: natural · dag: test</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`qte.effect`](https://klipbn.github.io/causal_inference_prodlift/methods/qte.effect.html) | Эффект на медиану или хвост, если люди выбирали сами | `cs, q` | validated |
| [`qte.changes_in_changes`](https://klipbn.github.io/causal_inference_prodlift/methods/qte.changes_in_changes.html) | Эффект на медиану или хвост для двух групп до и после запуска | `panel, q` | validated |
| [`interference.exposure`](https://klipbn.github.io/causal_inference_prodlift/methods/interference.exposure.html) | Пользователи влияют на знакомых. Сравнивает их по тому, что получили соседи | `cs, graph, mapping, design` | validated |
| [`interference.two_stage`](https://klipbn.github.io/causal_inference_prodlift/methods/interference.two_stage.html) | В кластерах изменение получила разная доля людей. Отделяет прямой эффект от влияния на соседей | `cs, saturation` | validated |
| [`mediation.natural`](https://klipbn.github.io/causal_inference_prodlift/methods/mediation.natural.html) | Какая часть эффекта идёт через промежуточный шаг | `cs` | validated |
| [`dag.test`](https://klipbn.github.io/causal_inference_prodlift/methods/dag.test.html) | Не противоречат ли данные причинному графу, который вы нарисовали | `graph, data` | validated |

</details>

<details>
<summary><b>Результаты, которые приходят с задержкой</b><br>longterm: maturity, ppi, surrogate_index</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`longterm.maturity`](https://klipbn.github.io/causal_inference_prodlift/methods/longterm.maturity.html) | Конверсии ещё приходят. Показывает видимую долю по дням и конверсию с поправкой | `data, exposed_at, converted_at, as_of, horizon` | validated |
| [`longterm.ppi`](https://klipbn.github.io/causal_inference_prodlift/methods/longterm.ppi.html) | Итоговая метрика известна не у всех. Добавляет прогноз для остальных и исправляет его ошибку | `trial, metric, surrogates, labeled` | validated |
| [`longterm.surrogate_index`](https://klipbn.github.io/causal_inference_prodlift/methods/longterm.surrogate_index.html) | Известны только ранние сигналы. Прогнозирует по ним долгосрочный эффект | `trial, history, surrogates, outcome` | experimental |

</details>

<details>
<summary><b>Почему изменилась метрика</b><br>explain: kitagawa, lmdi, shapley, segments</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`explain.kitagawa`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.kitagawa.html) | Упали сами показатели или изменился состав аудитории | `before, after, by, rate, weight` | certified |
| [`explain.lmdi`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.lmdi.html) | Выручка = трафик × конверсия × чек. Даёт вклад каждого множителя | `before, after, factors` | certified |
| [`explain.shapley`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.shapley.html) | Вклад каждого параметра в любую формулу | `before, after, formula` | certified |
| [`explain.segments`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.segments.html) | Находит сегменты, которые сильнее всего сдвинули среднее, и защищает от случайных находок | `before, after, by, metric` | validated |

</details>

<details>
<summary><b>Проверить вывод на прочность</b><br>refute: run · sens: tipping_point, ovb, dml_ovb, evalue, rosenbaum</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`refute.run`](https://klipbn.github.io/causal_inference_prodlift/methods/refute.run.html) | Ложная дата запуска, исключение объектов, случайный признак, внесённый эффект и другие проверки одним вызовом | `effect, data` | validated |
| [`sens.tipping_point`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.tipping_point.html) | Какое смещение изменило бы решение | `effect` | validated |
| [`sens.ovb`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.ovb.html) | Насколько сильным должен быть неучтённый признак, чтобы обнулить результат регрессии | `effect_or_fit` | certified |
| [`sens.dml_ovb`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.dml_ovb.html) | Тот же вопрос для Double ML | `effect, cf_y, cf_d` | validated |
| [`sens.evalue`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.evalue.html) | Тот же вопрос для отношения рисков | `effect` | certified |
| [`sens.rosenbaum`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.rosenbaum.html) | Тот же вопрос для подобранных пар | `effect` | validated |

</details>

<details>
<summary><b>Принять решение и объединить результаты</b><br>decide: money, verdict · meta: pool</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`decide.money`](https://klipbn.github.io/causal_inference_prodlift/methods/decide.money.html) | Переводит эффект в чистую прибыль по ценности единицы, масштабу, сроку и затратам | `effect, decision` | validated |
| [`decide.verdict`](https://klipbn.github.io/causal_inference_prodlift/methods/decide.verdict.html) | Внедрять, остановить или собрать больше данных | `effect, money, decision` | validated |
| [`meta.pool`](https://klipbn.github.io/causal_inference_prodlift/methods/meta.pool.html) | Один эффект из нескольких исследований или рынков | `effects` | validated |

</details>

<details>
<summary><b>Симуляции с известным ответом</b><br>sim: trial, panel, cross_section, threshold, series, market, coverage</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`sim.trial`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.trial.html) | Рандомизированный тест (`Trial`) |  | experimental |
| [`sim.panel`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.panel.html) | Города по неделям с запусками (`Panel`) |  | experimental |
| [`sim.cross_section`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.cross_section.html) | Пользователи, которые сами выбрали функцию (`CrossSection`) |  | experimental |
| [`sim.threshold`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.threshold.html) | Пользователи по обе стороны порога (`CrossSection`) |  | experimental |
| [`sim.series`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.series.html) | Один ряд и признак, на который запуск не влиял (`Series`) |  | experimental |
| [`sim.market`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.market.html) | Рекламодатели с общим бюджетом (`Trial`) |  | experimental |
| [`sim.coverage`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.coverage.html) | Как часто интервал любого метода содержит истинный эффект | `method, make` | validated |

</details>

<details>
<summary><b>Связь с другими пакетами</b><br>bridge.pyfixest: feols · bridge.causalpy: synthetic_control · bridge.causalml: tree · bridge.stochtree: bcf · bridge.dowhy: refute, attribute · bridge.causal_learn: pc · bridge: crosscheck · bridge.mmm: roi_prior, lift_tests</summary>

| Метод | Для чего | Аргументы | Уровень |
| --- | --- | --- | --- |
| [`bridge.pyfixest.feols`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.pyfixest.feols.html) | Регрессия с большим числом фиксированных эффектов из pyfixest | `formula, data` | validated |
| [`bridge.causalpy.synthetic_control`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.causalpy.synthetic_control.html) | Байесовский синтетический контроль из CausalPy | `panel` | validated |
| [`bridge.causalml.tree`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.causalml.tree.html) | Честное причинное дерево из CausalML | `cs` | validated |
| [`bridge.stochtree.bcf`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.stochtree.bcf.html) | Байесовский причинный лес из stochtree | `cs` | validated |
| [`bridge.dowhy.refute`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.dowhy.refute.html) | Плацебо-проверка с перемешанным воздействием из DoWhy | `effect, data` | experimental |
| [`bridge.dowhy.attribute`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.dowhy.attribute.html) | Какая связь причинного графа сдвинула среднее, с помощью DoWhy | `before, after, graph` | experimental |
| [`bridge.causal_learn.pc`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.causal_learn.pc.html) | Гипотеза о причинном графе из causal-learn | `data` | experimental |
| [`bridge.crosscheck`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.crosscheck.html) | Пересчитывает оценку в другом пакете и показывает расхождение | `effect, data` | experimental |
| [`bridge.mmm.roi_prior`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.mmm.roi_prior.html) | Превращает эксперимент в априорное распределение ROI для Meridian | `effect, spend` | validated |
| [`bridge.mmm.lift_tests`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.mmm.lift_tests.html) | Выгружает эксперименты как lift-тесты для PyMC-Marketing | `effects, channel, x, delta_x` | validated |

</details>

<!-- /methods -->

### Как проверяли методы

| Уровень | Методов | Что это значит |
| --- | ---: | --- |
| `certified` | 36 | Совпадает с эталонами из статей или других пакетов и проходит симуляции с известным эффектом |
| `validated` | 70 | Проходит симуляции с известным эффектом |
| `experimental` | 17 | Проверен недостаточно, годится для разведки |

На [страницах с проверками](docs/evidence/index.md) перечислены все эталоны с источниками и то, как часто интервалы содержат истину. Ни одна проверка не докажет, что допущение выполнено на ваших данных. Исследование называет свои допущения, проверяет всё, что можно проверить, и предупреждает, если проверка слишком слаба, чтобы заметить проблему.

<a id="extras"></a>

## Дополнения

| Установка | Что добавляет |
| --- | --- |
| `prodlift[ml]` | Модели scikit-learn для Double ML, CUPAC и uplift |
| `prodlift[plot]` | Графики в Matplotlib |
| `prodlift[forest]` | Причинные леса из EconML |
| `prodlift[graph]` | Проверки и объяснения из DoWhy |
| `prodlift[bayes]` | Байесовский синтетический контроль из CausalPy |
| `prodlift[mcp]` | Локальный MCP-сервер, чтобы ИИ-ассистент провёл исследование на ваших файлах |
| `prodlift[all]` | Всё перечисленное, кроме `bayes` |

## Что ещё почитать

- Восемь [учебных тетрадей](docs/tutorials) на русском и английском: первое исследование, несколько городов, один регион, ClickHouse, общий бюджет, самоотбор, скидки и падение метрики.
- [Рецепты](docs/ru/recipes.md): каннибализация, общий бюджет, отложенные результаты.
- [Когда взять другой пакет](docs/comparison.md).
- `lift.guide(lang="ru")` печатает шаги исследования в консоль.

## Участникам проекта

Прочитайте [план проекта](agent-plan/README.md) и [правила совместимости API](docs/api-stability.md). До версии 1.0 интерфейс может меняться. Чтобы запустить примеры из исходников с uv:

```sh
uv sync --locked --no-default-groups
uv run --no-sync python examples/quickstart.py
uv run --no-sync python examples/geo_launch.py
```

После изменения метода или примера выполните `uv run --locked python tools/update_readme.py`. Команда обновит таблицы и вывод примеров на обоих языках.
