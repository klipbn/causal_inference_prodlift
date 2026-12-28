# 03. Книги, статьи, практика компаний

Все ссылки на arXiv и DOI проверены запросом к arXiv и Crossref 28.12.2026: номер существует, название совпадает. Страницы с пометкой † закрыты от автоматических запросов, их существование подтверждено поиском. Статьи, на которых стоит конкретный метод, указаны в [02-methods.md](02-methods.md) и здесь не повторяются.

---

## 1. С чего начать

Если времени мало, этих пяти материалов хватит, чтобы осмысленно пользоваться библиотекой:

1. [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html), Матеуш Факур — весь набор методов на Python, бесплатно.
2. [The Remix](https://mixtape.scunning.com/), Скотт Каннингем — второе издание Mixtape, онлайн, ещё правится. DiD и синтетический контроль с кодом.
3. [Difference-in-Differences Designs: A Practitioner's Guide](https://arxiv.org/abs/2503.13323), Baker и др. — как делать DiD сегодня, по шагам.
4. [Using Synthetic Controls](https://doi.org/10.1257/jel.20191450), Абади — когда синтетический контроль применим, а когда нет.
5. [Trustworthy Online Controlled Experiments](https://doi.org/10.1017/9781108653985), Kohavi, Tang, Xu — эксперименты в продукте.

---

## 2. Книги

### Бесплатно онлайн

| Книга | Чем полезна для библиотеки |
|---|---|
| [Causal Inference: What If](https://miguelhernan.org/whatifbook), Hernán, Robins | язык оценок и целевого эксперимента; данные NHEFS для сверки |
| [Applied Causal Inference Powered by ML and AI](https://causalml-book.org/), Chernozhukov и др. ([arXiv](https://arxiv.org/abs/2403.02467)) | DML, чувствительность, гетерогенность |
| [A First Course in Causal Inference](https://arxiv.org/abs/2305.18793), Ding | строгие выводы формул и дисперсий |
| [The Effect](https://theeffectbook.net/), Huntington-Klein | дизайн исследования простыми словами |
| [Causal Inference in R](https://www.r-causal.org/), Barrett, McGowan, Gerke | веса, баланс, G-computation в коде |
| [Research Design in the Social Sciences](https://book.declaredesign.org/), Blair, Coppock, Humphreys | «объяви дизайн, прогони его на симуляции» — основа `sim` и `design.backtest` |
| [Causal Inference and Its Applications in Online Industry](https://alexdeng.github.io/causal/), Deng | A/B, метрики-отношения, снижение дисперсии |
| [Targeted Learning in R](https://tlverse.org/tlverse-handbook/) | TMLE на практике |
| [Everyday Causal Inference](https://www.everydaycausal.com/), Tigre | как объяснять результат руководителю |
| [Causal Inference with AI Agents](https://brycewang-stanford.github.io/statspai-book/) | работа агента с протоколом исследования |
| [Elements of Causal Inference](https://mitpress.mit.edu/9780262037310/elements-of-causal-inference/)†, Peters, Janzing, Schölkopf | графы и структурные модели |

### Платные

| Книга | Чем полезна |
|---|---|
| [Causal Inference for Statistics, Social, and Biomedical Sciences](https://doi.org/10.1017/CBO9781139025751), Imbens, Rubin, 2015 | случайные назначения, мэтчинг, теория |
| [Causality](https://doi.org/10.1017/CBO9780511803161), Pearl, 2-е изд., 2009 | do-исчисление, основа модуля `dag` |
| [Causal Inference in Python](https://www.oreilly.com/library/view/causal-inference-in/9781098140243/)†, Facure, 2023 | продуктовые примеры, switchback, гео |
| [Causal Analysis](https://mitpress.mit.edu/9780262545914/causal-analysis/)†, Huber, 2023 | квантильные эффекты, посредники, DML |
| [Causal Inference and Discovery in Python](https://www.packtpub.com/en-us/product/causal-inference-and-discovery-in-python-9781804612989)†, Molak, 2023 | DoWhy и EconML |
| [Causal AI](https://www.manning.com/books/causal-ai), Ness, 2025 | графовые модели в коде |
| [Causal Inference for Data Science](https://www.manning.com/books/causal-inference-for-data-science), Ruiz de Villa | наблюдательные данные в индустрии |
| RDD: [Foundations](https://doi.org/10.1017/9781108684606) и [Extensions](https://doi.org/10.1017/9781009441896), Cattaneo, Idrobo, Titiunik | полный рецепт разрывного дизайна |
| Mostly Harmless Econometrics, Angrist, Pischke, 2009 | инструменты, кластеры, LATE |
| Design of Observational Studies, Rosenbaum | границы Розенбаума |
| Field Experiments, Gerber, Green | несоблюдение назначения, перетоки |
| [The Data Analyst's Guide to Cause and Effect](https://collegepublishing.sagepub.com/products/298063), Bendixen, Purzycki, 2026 | связка «оценка — оценщик — симуляция» |

### Курсы и справочники

[Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course), Brady Neal · [DiD: указатель методов](https://asjadnaqvi.github.io/DiD/) · [DiD для практиков](https://diff.healthpolicydatascience.org/) · [LOST: рецепты на R, Stata, Python](https://lost-stats.github.io/) · [RD Packages](https://rdpackages.github.io/) · [документация R did](https://bcallaway11.github.io/did/articles/did-basics.html) · [лекция «Основные понятия Causal Inference»](https://habr.com/ru/articles/847382), на русском

---

## 3. Обзорные статьи по темам

| Тема | Что читать |
|---|---|
| DiD | [2201.01194](https://arxiv.org/abs/2201.01194) обзор · [2010.04814](https://arxiv.org/abs/2010.04814) чувствительность к функциональной форме · [2309.15983](https://arxiv.org/abs/2309.15983) перепроверка опубликованных работ · [2506.17729](https://arxiv.org/abs/2506.17729) эффективные оценщики |
| Панели | [2311.15458](https://arxiv.org/abs/2311.15458) обзор · [2107.00856](https://arxiv.org/abs/2107.00856) контрфактические оценщики · [1610.07748](https://arxiv.org/abs/1610.07748) связь SC и DiD |
| Синтетический контроль | [1911.08521](https://arxiv.org/abs/1911.08521) неидеальная подгонка · [2401.12084](https://arxiv.org/abs/2401.12084) агрегация по времени · [2108.02196](https://arxiv.org/abs/2108.02196) SC для дизайна эксперимента · [2202.05984](https://arxiv.org/abs/2202.05984) неопределённость |
| Эксперименты | [2212.11366](https://arxiv.org/abs/2212.11366) обзор задач A/B · [2210.08589](https://arxiv.org/abs/2210.08589) регрессия с непрерывным мониторингом · [2102.11297](https://arxiv.org/abs/2102.11297) сжатие данных без потери оценки |
| Интерференция | [2002.05670](https://arxiv.org/abs/2002.05670) двусторонние рынки · [2112.13495](https://arxiv.org/abs/2112.13495) несколько рандомизаций · [2109.11647](https://arxiv.org/abs/2109.11647) рыночное равновесие · [1404.7530](https://arxiv.org/abs/1404.7530) сети |
| Реклама | [2201.07055](https://arxiv.org/abs/2201.07055) неэкспериментальные методы против рандомизированных тестов · [2403.14674](https://arxiv.org/abs/2403.14674) MMM Robyn |
| Наблюдательные данные | [2406.00827](https://arxiv.org/abs/2406.00827) сорок лет после ЛаЛонда · [2106.05024](https://arxiv.org/abs/2106.05024) смещение регрессии с несколькими воздействиями · [2110.14831](https://arxiv.org/abs/2110.14831) балансировка |
| DML | [2504.08324](https://arxiv.org/abs/2504.08324) введение · [2401.01645](https://arxiv.org/abs/2401.01645) усреднение моделей · [2107.00681](https://arxiv.org/abs/2107.00681) функции влияния |
| Инструменты | [2303.11399](https://arxiv.org/abs/2303.11399) насколько верить IV · [2010.05058](https://arxiv.org/abs/2010.05058) t-статистика для IV · [2511.03572](https://arxiv.org/abs/2511.03572) дизайн со «строгостью» экзаменаторов |
| Графы | [2102.13647](https://arxiv.org/abs/2102.13647) почему бенчмарки обманывают · [2307.09552](https://arxiv.org/abs/2307.09552) проверка без известной правды · [2206.06821](https://arxiv.org/abs/2206.06821) DoWhy-GCM · [2102.13384](https://arxiv.org/abs/2102.13384) почему изменилось распределение |

---

## 4. Свежие работы, которые меняют настройки по умолчанию

Главный результат чтения: эти статьи 2025–2026 годов превращаются в конкретные правила библиотеки.

| Работа | Что показала | Правило в `prodlift` |
|---|---|---|
| [2610.01464](https://arxiv.org/abs/2610.01464) Hoshino, Nakano | контроль выбран по лучшему совпадению до запуска — и 5%-ный тест отвергает верную нулевую гипотезу в 20,9% случаев | подбор контроля входит в процедуру и повторяется в каждом плацебо; иначе `warn` |
| [2610.39995](https://arxiv.org/abs/2610.39995) Hull; [2611.11003](https://arxiv.org/abs/2611.11003) Proserpio | в экономике TWFE и современные оценки обычно близки; в бизнес-журналах знак меняется в 18–25% сравнений | основной — современный метод, TWFE рядом для сравнения |
| [2612.31780](https://arxiv.org/abs/2612.31780) Bhowal | путь event study движется и тогда, когда просто меняется состав когорт | вместе с путём показываем число когорт на горизонте и сбалансированный вариант |
| [2610.26576](https://arxiv.org/abs/2610.26576) Abadie, Shang | подбор важности признаков V в SC — невыпуклая задача без гарантии сходимости | веса по истории метрики; V задаёт пользователь |
| [2610.32383](https://arxiv.org/abs/2610.32383) Spruk | когда регион вне оболочки доноров, обычные интервалы слишком узкие | веса учим на раннем отрезке, ошибку меряем на позднем: `time_split` |
| [2606.03012](https://arxiv.org/abs/2606.03012) Pankratev | у switchback есть пол мощности из-за неравных кластеров | `switchback.design` показывает пол, а не только MDE |
| [2608.24038](https://arxiv.org/abs/2608.24038) Pankratev, Arora | для switchback много лагов и часовые эффекты сильнее обычного CUPED; нужен кросс-фиттинг | набор ковариат по умолчанию для `switchback.effect` |
| [2602.23257](https://arxiv.org/abs/2602.23257) Liu, Zhong | при малом числе блоков работает тест перестановок, есть тест на перенос | вывод по умолчанию при числе блоков меньше 30 |
| [2510.22864](https://arxiv.org/abs/2510.22864) Lin, Ding | регрессия с HAC даёт консервативную дисперсию | второй способ, когда блоков много |
| [2609.30528](https://arxiv.org/abs/2609.30528) Chen | покрытие суррогатного индекса рушится при нарушении допущения, и диагностика это часто не видит; PPI++ устойчивее | `longterm.ppi` — основной, индекс — анализ чувствительности |
| [1605.09171](https://arxiv.org/abs/1605.09171) Basse и др.; [2402.07322](https://arxiv.org/abs/2402.07322) Liao и др. | общий бюджет связывает группы A и B | вопрос «делят ли единицы бюджет» обязателен в `Study` |
| [2606.26690](https://arxiv.org/abs/2606.26690) Li и др. | атрибутированные конверсии завышают прирост, если канал забирает органику | рядом с атрибутированной метрикой всегда общая |
| [2609.18257](https://arxiv.org/abs/2609.18257) Filippou и др. | резкие изменения бюджета можно использовать как естественные эксперименты | кандидат в `design.find_events` после 1.0 |
| [2502.06231](https://arxiv.org/abs/2502.06231) Karlsson, Krijthe | допущение «всё измерено» можно опровергнуть, если есть несколько сред | кандидат в проверки `obs.*` |
| [2612.06351](https://arxiv.org/abs/2612.06351) Fan и др. | обычные LLM-агенты ненадёжно оценивают ATE | агенту даём вызовы с проверками, а не свободу выбора |

---

## 5. Практика компаний

| Материал | Что взяли |
|---|---|
| [Spotify: проверка значимости в DiD](https://engineering.atspotify.com/2023/09/how-to-accurately-test-significance-with-difference-in-difference-models) | мало рядов — перестановки, много — кластерные ошибки |
| [Spotify: инструменты для A/B](https://engineering.atspotify.com/2023/08/encouragement-designs-and-instrumental-variables-for-a-b-testing/) | `experiment.cace` |
| [LinkedIn Ocelot](https://www.linkedin.com/blog/engineering/data-science/ocelot-scaling-observational-causal-inference-at-linkedin) | наблюдательные исследования как процесс с проверкой |
| [DoorDash: switchback](https://careersatdoordash.com/blog/switchback-tests-and-randomized-experimentation-under-network-effects-at-doordash/)† | единица анализа = единица назначения |
| [Airbnb ACE](https://airbnb.tech/?p=52) | A/A на истории исправляют смещение и дают интервал: `series.counterfactual` |
| Netflix: [платформа экспериментов](https://arxiv.org/abs/1910.03878), [вычислительный причинный вывод](https://arxiv.org/abs/2007.10979) | сжатие данных и единый слой моделей |
| [X5: от A/B к causal inference в ритейле](https://habr.com/en/companies/X5Tech/articles/768008) | похожая на вид контрольная группа обманчива |
| [Авито: влияние обращений в поддержку](https://habr.com/ru/companies/avito/articles/981614/)† | наблюдательный дизайн в продукте |
| [Wildberries: синтетический контроль](https://habr.com/ru/post/885602) | два квазитеста без A/B |
| [Ситимобил: switchback](https://habr.com/ru/post/560426) | география и время при сетевых эффектах |
| [Оценка релиза без A/B через DiD](https://habr.com/ru/articles/986182) | проверка разрыва до релиза |
| [Валидация каузальных моделей](https://habr.com/ru/articles/990726) | проверка uplift-моделей |

---

## 6. Чего не удалось проверить

- Статьи Netflix о квазиэкспериментах, Uber и Lyft о причинных прогнозах: страницы закрыты от роботов, поиск первоисточник не вернул. В обоснованиях на них не опираемся.
- Книга [Стефана Вагера](https://web.stanford.edu/~swager/causal_inf_book.pdf): сервер обрывал соединение.
- Второе издание The Effect: сайт книги открывается, выходные данные издания не сверены.
