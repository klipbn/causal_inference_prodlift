# 01. Что уже есть и как из этого собрать prodlift

Исследование для библиотеки `prodlift`. Срез данных: 28.12.2026. Звёзды, версии и лицензии сняты с GitHub и PyPI, возможности — из README 42 проектов, числа в §6 посчитаны на этой машине.

Документ отвечает на три вопроса: какие есть аналоги, что из них взять, почему нужна ещё одна библиотека. Каталог методов — в [02-methods.md](02-methods.md), книги и статьи — в [03-literature.md](03-literature.md), контрольные числа — в [04-golden-and-traps.md](04-golden-and-traps.md).

---

## 1. Короткий ответ

1. **Методов в Python хватает.** StatsPAI заявляет 2 278 функций, DoWhy, EconML, CausalML, DoubleML, CausalPy и diff-diff закрывают почти всю академическую часть. Соревноваться числом функций бессмысленно.
2. **Не собран путь аналитика продукта и рекламы.** В 42 просмотренных README каннибализация не упомянута ни разу, switchback описан только у `cluster-experiments`. Деньги, решение и «насколько этому можно верить» почти везде остаются за аналитиком.
3. **Поставить всё сразу нельзя.** Восемь популярных пакетов вместе — это 133 зависимости. DoWhy при этом молча откатывается до 0.12, а на Python 3.13+ сборка не сходится.
4. **Ответ зависит от реализации.** На одних и тех же данных классический синтетический контроль даёт от −0,69 до +0,40 в зависимости от оптимизатора (§6). Поэтому в `prodlift` контрольные числа и симуляции входят в определение готовности метода.

**Ниша `prodlift`:** лёгкое ядро с широким набором методов, которое ведёт от вопроса бизнеса до решения в деньгах и честно говорит, когда причинный вывод сделать нельзя.

---

## 2. Идеальный конечный результат

> Аналитик описывает вопрос, данные и то, как включали изменение. Библиотека сама отбирает допустимые методы, проверяет допущения, считает эффект с честной неопределённостью, пытается опровергнуть результат и выдаёт вывод в деньгах. Если причинный вывод невозможен, она говорит об этом первой строкой.

Ресурсы, которые у аналитика уже есть и которые аналоги почти не используют:

| Ресурс | Как используем |
|---|---|
| История до запуска | проверяем на ней всю процедуру: ложные срабатывания, MDE, смещение — до того, как увидели эффект |
| СУБД, где лежат данные | она считает суммы и произведения, в Python приезжают сотни строк, а не миллиарды |
| Прошлые эксперименты | из них берутся априорные оценки эффектов и поправка на «проклятие победителя» |
| Соседние продукты и регионы | служат донорами, плацебо и местом, где ищут каннибализацию |
| Дата релиза и список регионов | отдельный факт, который фиксируем в протоколе: сдвиг даты на год меняет оценку в 5,7 раза (§6) |

---

## 3. Аналоги

### 3.1. Ближайшие прототипы

| Проект | Звёзды, лицензия | Что сделано лучше всех | Чего нам не хватает |
|---|---|---|---|
| [StatsPAI](https://github.com/brycewang-stanford/StatsPAI) 1.66.0 | 400, MIT | реестр функций с уровнем доказанности, сверка с R и Stata, протокол исследования с журналом всех оценок, MCP | ориентация на статьи и эконометрику; среди 2 278 имён функций нет `uplift`, `qini`, `iroas`, `cannibal`, `holdout`, `lmdi`, `cupac` (поиск по именам) |
| [diff-diff](https://github.com/igerber/diff-diff) 4.4.0 | 423, MIT | весь современный DiD на одних numpy, pandas и scipy; `diagnose_design` — плацебо на своей истории; экспорт в MMM | одно семейство методов; интервалы Honest DiD уже эталонных из R (§6) |
| [CausalPy](https://github.com/pymc-labs/CausalPy) 0.9.0 | 1 233, Apache-2.0 | проверки как отдельный слой, `effect_summary()` словами и таблицей, навыки для агентов внутри пакета | тяжёлый стек PyMC, нет A/B, ratio-метрик и денег |
| [DoWhy](https://github.com/py-why/dowhy) 0.14 | 8 463, MIT | четыре шага «модель → идентификация → оценка → опровержение», поиск причин изменения распределения | панельные методы и эксперименты слабо представлены |
| [Causalis](https://github.com/causalis-causalcraft/Causalis) | 45, MIT | сценарий вместо алгоритма, контракты данных, генератор с известной правдой | мало квазиэкспериментов |
| [tea-tasting](https://github.com/e10v/tea-tasting) 2.0.0 | 341, MIT | метрики-объекты, статистики считаются внутри СУБД | только A/B |

### 3.2. Остальные, по семействам

| Семейство | Python | R и другие эталоны |
|---|---|---|
| Идентификация, графы | [pgmpy](https://github.com/pgmpy/pgmpy) 3 418 MIT · [causal-learn](https://github.com/py-why/causal-learn) 1 751 MIT · [lingam](https://github.com/cdt15/lingam) 515 MIT · [tigramite](https://github.com/jakobrunge/tigramite) 1 754 GPL-3 · [gCastle](https://github.com/huawei-noah/trustworthyAI) 1 155 Apache | — |
| Гетерогенный эффект, uplift | [EconML](https://github.com/py-why/EconML) 4 898 MIT · [CausalML](https://github.com/uber/causalml) 6 074 Apache · [scikit-uplift](https://github.com/maks-sh/scikit-uplift) 824 MIT · [metalearners](https://github.com/Quantco/metalearners) 54 BSD · [causaltune](https://github.com/py-why/causaltune) 247 Apache · [stochtree](https://github.com/StochasticTree/stochtree) 79 MIT · [fractional_uplift](https://github.com/google-marketing-solutions/fractional_uplift) 42 Apache, архив | [grf](https://github.com/grf-labs/grf) 1 125 GPL-3 |
| DML | [DoubleML](https://github.com/DoubleML/doubleml-for-py) 816 BSD-3 · [doubleml-pipeline](https://github.com/google/doubleml-pipeline) 143 Apache | — |
| DiD | [pyfixest](https://github.com/py-econometrics/pyfixest) 377 MIT · [csdid](https://github.com/d2cml-ai/csdid) 70 MIT · [moderndid](https://github.com/jordandeklerk/moderndid) 30 MIT · [differences](https://github.com/bernardodionisi/differences) 117 GPL-3 | [did](https://github.com/bcallaway11/did) 434 · [HonestDiD](https://github.com/asheshrambachan/HonestDiD) 263 · [fixest](https://github.com/lrberge/fixest) 467 |
| Синтетический контроль | [pysyncon](https://github.com/sdfordham/pysyncon) 87 MIT · [mlsynth](https://github.com/jgreathouse9/mlsynth) 67 MIT, 46 оценщиков · [azcausal](https://github.com/amazon-science/azcausal) 47 Apache · [SparseSC](https://github.com/microsoft/SparseSC) 92 MIT · [scpi](https://github.com/nppackages/scpi) 45 GPL | [synthdid](https://github.com/synth-inference/synthdid) 321 BSD-3 · [augsynth](https://github.com/ebenmichael/augsynth) 183 · [gsynth](https://github.com/xuyiqing/gsynth) 156 · [fect](https://github.com/xuyiqing/fect) 91 |
| Временные ряды | [tfcausalimpact](https://github.com/WillianFuks/tfcausalimpact) 685 Apache, TensorFlow | [CausalImpact](https://github.com/google/CausalImpact) 1 871 Apache |
| A/B | [spotify-confidence](https://github.com/spotify/confidence) 318 Apache · [HypEx](https://github.com/sb-ai-lab/HypEx) 137 Apache · [Ambrosia](https://github.com/MTSWebServices/Ambrosia) 245 Apache · [cluster-experiments](https://github.com/david26694/cluster-experiments) 58 MIT · [confseq](https://github.com/gostevehoward/confseq) 91 MIT | [GrowthBook](https://github.com/growthbook/growthbook) 8 761, платформа |
| Гео и реклама | [GeoLift](https://github.com/facebookincubator/GeoLift) MIT, официальная Python-версия 1.0.1 от 17.12.2026 · [trimmed_match](https://github.com/google/trimmed_match) 73 Apache · [matched_markets](https://github.com/google/matched_markets) 106 Apache, архив | [GeoexperimentsResearch](https://github.com/google/GeoexperimentsResearch), архив |
| MMM | [Meridian](https://github.com/google/meridian) 2 184 Apache · [PyMC-Marketing](https://github.com/pymc-labs/pymc-marketing) 1 341 Apache | [Robyn](https://github.com/facebookexperimental/Robyn) 1 571 MIT |
| RDD и IV | [linearmodels](https://github.com/bashtage/linearmodels) 1 103 NCSA · [ivmodels](https://github.com/mlondschien/ivmodels) 10 BSD · [rdrobust](https://github.com/rdpackages/rdrobust) 100 GPL | rddensity, rdlocrand, rdmulti, rdpower — GPL |
| Чувствительность | [PySensemakr](https://github.com/nlapier2/PySensemakr) 61 MIT · [causal-falsify](https://github.com/RickardKarl/causal-falsify) 41 MIT | [sensemakr](https://github.com/carloscinelli/sensemakr) 100 |
| Наблюдательные данные | [causallib](https://github.com/BiomedSciAI/causallib) 838 Apache · [zEpid](https://github.com/pzivich/zEpid) 160 MIT · [CausalMatch](https://github.com/bytedance/CausalMatch) 112 Apache · [Delicatessen](https://github.com/pzivich/Delicatessen) 34 MIT | MatchIt, WeightIt, cobalt |
| Внутри СУБД | [fast-causal-inference](https://github.com/Tencent/fast-causal-inference) 188, ClickHouse | — |
| Агенты | [everyday-causal-skills](https://github.com/RobsonTigre/everyday-causal-skills) 86 MIT · [Causal-Copilot](https://github.com/Lancelot39/Causal-Copilot) 211 MIT · [causal-agent](https://github.com/causalNLP/causal-agent) 45 MIT · [pywhyllm](https://github.com/py-why/pywhyllm) 326 MIT | — |
| Объяснение изменений | [wise-pizza](https://github.com/transferwise/wise-pizza) 120 Apache · DoWhy GCM | — |

Проекты в архиве или без развития, на которые опираться нельзя: CausalNex, lightweight_mmm, matched_markets, fractional_uplift, pymarginaleffects (репозиторий), upliftml (последний коммит в 2023 году), expan.

---

## 4. Противоречия и как их снимаем

| Противоречие | Приём ТРИЗ | Решение в `prodlift` |
|---|---|---|
| Методов нужно много, а зависимостей мало | разделить в пространстве | ядро на numpy, pandas, scipy; тяжёлые пакеты — дополнительные наборы и мосты |
| Методов много, а верить нужно каждому | предварительное действие | реестр с уровнем доказанности; без контрольного числа и проверки покрытия метод не попадает в автоматический выбор |
| Выбор метода хочется автоматизировать, но перебор методов подгоняет ответ | посредник | протокол: основная спецификация объявлена до расчёта, все остальные расчёты посчитаны и видны в отчёте |
| Новичку нужен простой вход, эксперту — все рычаги | матрёшка | `Study` поверх обычных функций; обе дороги возвращают один `Effect` |
| Нужны строки пользователей, но они не помещаются в память | вынесение | СУБД считает достаточные статистики, Python — оценку |
| Лучшие эталоны под GPL, а библиотека под MIT | копирование идеи вместо объекта | пишем по статьям; GPL-пакеты используем только для сверки чисел вне репозитория |
| Проверка «тренды параллельны» успокаивает, но при малой мощности ничего не значит | обратить вред в пользу | статус `pass` только вместе с мощностью проверки; слабая проверка даёт `warn` |
| Контрольную группу хочется подобрать получше, но подбор ломает p-value | объединение | подбор — часть процедуры, поэтому он повторяется внутри каждого плацебо |
| Руководителю нужна одна цифра, аналитику — вся неопределённость | переход в другое измерение | отчёт слоями: вывод → деньги P10/P50/P90 → проверки → методика |
| Метод SC с подбором важности признаков популярен, но неустойчив | заранее подложенная подушка | по умолчанию веса только по истории метрики: задача выпуклая, решение не зависит от оптимизатора |

---

## 5. Карта переноса

«Как берём»: **идея** — реализуем по статье или описанию; **мост** — вызываем чужой пакет как дополнительный; **данные** — сверяемся с числом. Код из пакетов под MIT, BSD и Apache копировать можно только с сохранением уведомления, и по умолчанию мы этого не делаем.

| Что берём | Откуда | Во что превращается | Как | Фаза |
|---|---|---|---|---|
| Уровни доказанности и сверка с эталоном | StatsPAI | `MethodSpec.tier`, `golden.json`, тест, который обходит реестр | идея | 1 |
| Контракты данных и генератор с известной правдой | Causalis | `Panel`, `CrossSection`, `Trial`; `sim.*` | идея | 1 |
| Плацебо на своей истории | diff-diff, GeoLift | `design.backtest`: размер, мощность, MDE процедуры целиком | идея | 5 |
| Современный DiD | did, diff-diff, pyfixest | `did.*` | идея, данные | 3 |
| Honest DiD | R HonestDiD | `did.honest` с условным тестом C-LF | идея, данные | 3 |
| SC, ASCM, SDID, матричное дополнение | synthdid, pysyncon, mlsynth, augsynth | `synth.*` | идея, данные | 4 |
| Блок «факт — контрфакт — эффект — накоплено» | azcausal | поля `Effect` | идея | 1 |
| Четыре шага и опровержения | DoWhy | `Study`, `refute.*` | идея, мост | 5, 12 |
| Протокол и счётчик расчётов | StatsPAI | `Study.declare`, журнал | идея | 5 |
| Проверки отдельным слоем, вывод словами | CausalPy | `Check`, `Effect.summary(lang)` | идея | 1, 5 |
| ROI кампании из панели | doubleml-pipeline | `decide.money`, `obs.dml_plr` | идея | 5, 8 |
| Статистики в СУБД | tea-tasting, fast-causal-inference | `Aggregates`, `sql.moments` | идея | 6 |
| CUPAC, стратификация, подбор контроля к пилоту | HypEx, Ambrosia | `experiment.cupac`, `experiment.stratified`, `obs.match` | идея | 6, 8 |
| Кластерные и switchback-дизайны, мощность симуляцией | cluster-experiments | `switchback.*`, `design.backtest` | идея | 7 |
| Парный гео-тест с отсечением | trimmed_match | `geo.trimmed_match` | идея | 7 |
| Бюджетный сплит | статья LinkedIn 2012.08724 | `experiment.budget_split` | идея | 7 |
| DML с границами смещения | DoubleML | `obs.dml_*`, `sens.dml_ovb` | идея, данные | 8 |
| OVB, robustness value | sensemakr | `sens.ovb` | идея, данные | 8 |
| RDD с робастным смещением | rdrobust | `rdd.sharp` | идея, данные | 9 |
| Правильный кросс-фиттинг и переиспользование моделей | metalearners | `uplift.*` | идея | 10 |
| Qini, AUUC, RATE | CausalML, scikit-uplift, grf | `uplift.qini`, `uplift.rate` | идея | 10 |
| Таргетинг при ограничении ROI | fractional_uplift | `uplift.policy` с бюджетом | идея | 10 |
| Каузальный лес, BCF | EconML, stochtree | `bridge.econml`, `bridge.stochtree` | мост | 10, 12 |
| Объяснение сегментами | wise-pizza | `explain.segments` | идея | 11 |
| Причины сдвига распределения | DoWhy GCM | `bridge.dowhy` | мост | 12 |
| Калибровка MMM | diff-diff, Meridian, PyMC-Marketing | `bridge.mmm`: априорные ROI и строки lift-тестов | идея, мост | 12 |
| Навык, руководство в пакете, MCP | CausalPy, diff-diff, everyday-causal-skills | `prodlift/agent/` | идея | 13 |

**Чего ни у кого не взять, делаем сами:** каннибализация как часть оценки (`experiment.cannibalization`), незрелые когорты и лаг атрибуции (`longterm.maturity`), вердикт с уровнем причинности (`Effect.claim`), плацебо процедуры вместе с подбором контроля.

---

## 6. Что проверено руками

Числа воспроизводят `golden/make_golden.py` (результаты в `golden.json`) и скрипты из `prototypes/`. Проверки установки, импорта и скорости сделаны вручную.

| Проверка | Результат | Вывод для проекта |
|---|---|---|
| Восемь пакетов вместе (DoWhy, EconML, CausalML, DoubleML, pyfixest, CausalPy, diff-diff, pysyncon) | 133 зависимости на Python 3.11 и 3.12; DoWhy откатывается до 0.12, потому что 0.14 требует scipy ≤ 1.15.3, а CausalML — ≥ 1.16; на 3.13 и 3.14 решения нет: у CausalML нет сборок | обёртка над всем подряд нежизнеспособна |
| Python 3.15 | numpy, pandas, scipy, scikit-learn, LightGBM ставятся; EconML и CausalML — нет, DoWhy откатывается до 0.8 | ядро поддерживает 3.11–3.15, мосты — по мере готовности |
| SC без решателя выпуклых задач | NNLS с уточнением совпал с CLARABEL до 3·10⁻¹³; 200 случайных задач — 0,25 мс каждая | cvxpy в ядре не нужен |
| SC с подбором важности признаков, данные о Стране Басков | эффект за 1975–1997: −0,69; −0,67; +0,40; −0,51 при четырёх сочетаниях оптимизатора и старта | по умолчанию — веса по истории метрики |
| Honest DiD, Medicaid, M̄ = 2 | R: [−0,001; 0,088]; diff-diff 4.4.0: [0,012; 0,081] | эталон — R; упрощённый интервал меняет вывод |
| Дата вмешательства, castle doctrine | сдвиг старта на год меняет ATT с 0,019 до 0,110 | дата старта и её источник — обязательная часть протокола |
| Модели на `float32`, данные 401(k) | логистическая регрессия встала после 20 итераций; ATE 4 275 вместо 1 735 | контракт приводит числа к `float64`, признаки масштабируются |
| SE для SDID с одним регионом | 200 случайных плацебо — 10,9; полный перебор 38 доноров — 9,4; в статье — 8,4 | при малом числе доноров перебираем все |
| Honest DiD на одном scipy | прототип совпал с опубликованными интервалами R до 0,0004 и считает их за 0,3 с | отдельный решатель не нужен, метод может быть `certified` |
| Callaway–Sant'Anna на чистом numpy | 54 строки R `did`: ячейки и четыре сводки совпали до 4·10⁻¹⁴ вместе с SE | допуск 10⁻⁶ реален |
| Общий бюджет | спрос вырос на 10%, но 70% рекламодателей упёрлись в бюджет, и расход вырос на 1,8%. Обычный A/B показывает +10,0%, бюджетный сплит — +1,8% | вопрос про общий бюджет обязателен |
| Подглядывание | эффекта нет, на результат смотрят 100 раз: z-тест «находит» его в 39% случаев, доверительная последовательность — в 2% | `experiment.sequential` |
| Подбор контроля | эффекта нет, контроль выбран из 30 по самой похожей истории: t-тест «находит» эффект в 52% случаев, плацебо всей процедуры — в 5% | `design.backtest` повторяет и подбор |
| Незрелые когорты | конверсии приходят с задержкой: сырая доля 8,3% вместо 9,8%, сумма по лагам — 9,8% при покрытии 95% | `longterm.maturity` |
| Мало кластеров | 8 кластеров: нормальный квантиль ошибается в 16% случаев вместо 5%, wild bootstrap — в 5,8% | до 30 кластеров — wild bootstrap |
| Скорость | Callaway–Sant'Anna на 2 млн строк: прототип на чистом numpy — 1,3 с, из них 1,2 с сортировка; ATT и SE совпали с diff-diff до последнего знака | компилируемое ядро не нужно |
| Импорт | pandas — 0,21 с, `scipy.stats` — 0,43 с | `scipy.stats` загружаем лениво |

---

## 7. Чего не берём

| Что | Почему |
|---|---|
| Код под GPL и AGPL: rdrobust, rddensity, scpi, grf, differences, marginaleffects, tigramite, contdid | лицензия несовместима с MIT; пишем по статьям, числа сверяем |
| TensorFlow и PyMC в ядре | вес; байесовские модели — через мост |
| Обнаружение причин из данных как основание для решения | результат меняется от масштаба признаков ([2102.13647](https://arxiv.org/abs/2102.13647)); оставляем мостом с пометкой «гипотеза» |
| LLM, который сам выбирает метод и пишет вывод | в [TRACE](https://arxiv.org/abs/2612.06351) агенты уступают структурированным оценщикам; агенту даём инструменты и протокол |
| Повтор A/B-отчётов из `fast_exp_analytics` | у автора уже есть библиотека для Excel и чатов; `prodlift` отдаёт ей `Effect` |
| Две тысячи функций | каждый метод стоит контрольного числа, симуляции и страницы документации |

---

## 8. Риски

| Риск | Как заметим рано | Что делаем |
|---|---|---|
| Ширина съест качество | реестр: доля методов уровня `experimental` растёт | релиз с меньшим числом методов; `experimental` не участвует в автоматическом выборе |
| StatsPAI или diff-diff закроют ту же нишу | раз в релиз сверяем их списки изменений с §1 | усиливаем то, чего у них нет: каннибализация, деньги, зрелость когорт, русский язык |
| Числа расходятся с эталоном | тесты `golden` | сначала ищем причину, порог меняем только с записью в `DECISIONS.md` |
| Подбор полосы в RDD разойдётся с `rdrobust` | отдельная задача с собственной приёмкой | оценка при заданной полосе остаётся `certified`, автоматический подбор помечаем `experimental` |
| Имя на PyPI займут | «ожидающий издатель» имя не бронирует | первый релиз выходит после фазы 5 |
| В публичный репозиторий попадут внутренние данные | проверка перед каждым коммитом и в CI | примеры только на открытых и сгенерированных данных |
