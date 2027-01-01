# prodlift: спецификация

Что строим и как оно устроено. Порядок работ — в файлах фаз `01-…14-*.md`, правила агента — в [00-AGENT-RULES.md](00-AGENT-RULES.md), обоснования — в [../research/](../research/).

---

## 1. Назначение

`prodlift` отвечает на вопрос «что изменилось из-за нашего решения и стоит ли оно денег». Пользователь — аналитик продукта или рекламы: данные в СУБД, рандомизация есть не всегда, результат читает руководитель.

**Внутри:** эксперименты, квазиэксперименты, наблюдательные данные, uplift, чувствительность, деньги, отчёт.
**Снаружи:** выгрузка из СУБД, расписания, отправка отчётов, платформа A/B, MMM. Библиотека не ходит в сеть, кроме явного `lift.data.load`.

### Решения, на которых всё держится

1. **Лёгкое ядро.** Обязательные зависимости — numpy, pandas, scipy. Остальное ставится дополнительно и загружается при вызове.
2. **Один результат.** Любой метод возвращает `Effect`. Отчёт, деньги и опровержения работают с ним и не знают о методе.
3. **Контракт раньше оценки.** Данные проверяются один раз, при создании `Panel`, `Trial`, `CrossSection` или `Series`.
4. **Уровень доказанности — часть метода.** Его показывает реестр, и по нему решает автоматика.
5. **Причинность — отдельное поле.** `Effect.claim` говорит, что можно утверждать. Отчёт не использует слово «эффект» для `association`.
6. **Процедура проверяется целиком.** Плацебо повторяет и подбор контроля, и оценку.
7. **Поиск спецификаций виден.** Журнал хранит каждую посчитанную оценку, отчёт печатает их число.

---

## 2. Как это выглядит

```python
import prodlift as lift

panel = lift.Panel(
    df, unit="city", time="week", outcome="orders",
    cohort="launch_week", related=("orders_other_category",),
)

study = lift.Study(
    panel,
    question="Как запуск доставки изменил заказы?",
    assignment="staged",                 # включали по очереди, не случайно
    decision=lift.Decision(unit_value=120, scale=300, cost=9_000_000, horizon=26, min_effect=5),
    lang="ru",
)

study.plan()                             # какие методы допустимы и что они увидят на истории
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
result = study.run()                     # result.effect, result.money, result.verdict
study.refute()
study.report("report.html", format="html")
```

То же без фасада:

```python
effect = lift.did.att_gt(panel, control="not_yet", aggregate="event", bands="uniform")
effect.summary("ru")
lift.did.honest(effect, m=(0.5, 1, 2))
lift.decide.money(effect, decision)
```

Рекомендуемый псевдоним — `lift`: `pl` занят Polars.

---

## 3. Слои

```
src/prodlift/
  __init__.py        ленивые подмодули (PEP 562), __version__, options
  core/              contracts.py, effect.py, checks.py, registry.py, errors.py, i18n.py, journal.py
  stats/             linear.py, demean.py, logit.py, simplex.py, resample.py, delta.py,
                     multiplicity.py, crossfit.py, sequential.py, kalman.py
  did/ synth/ series/ experiment/ design/ switchback/ geo/ interference/
  obs/ sens/ rdd/ iv/ uplift/ longterm/ mediation/ qte/ explain/ meta/ dag/
  study/ refute/ decide/ report/ sim/ sql/ data/ bridge/ agent/
  locale/            ru.json, en.json
tests/               зеркалит src; golden/, coverage/, properties/
```

| Слой | Может импортировать |
|---|---|
| `core`, `stats` | только numpy, pandas, scipy; `stats` — ещё `core.errors` |
| методы (`did` … `meta`, `dag`) | `core`, `stats` и друг друга по явной причине (`geo` → `synth`) |
| `study`, `refute`, `decide`, `report` | методы — только через реестр |
| `bridge`, `agent` | всё; чужие пакеты — внутри функций |

Нарушение ловит `tests/test_layers.py`, который разбирает импорты через `ast`.

---

## 4. Контракты данных

`core/contracts.py`, все классы — `@dataclass(frozen=True)`.

```python
class Panel:
    data: pd.DataFrame
    unit: str
    time: str
    outcome: str
    cohort: str | None = None              # первый период воздействия; пусто или 0 — никогда
    treated: str | None = None             # 0/1 в строке; задаётся ровно одно из cohort и treated
    denominator: str | None = None         # метрика = сумма outcome / сумма denominator
    covariates: tuple[str, ...] = ()
    cluster: str | None = None             # по умолчанию unit
    weight: str | None = None
    related: tuple[str, ...] = ()          # соседние метрики для каннибализации
    cohort_meaning: Literal["first_full_period", "includes_launch"] = "first_full_period"
    maturity: Maturity | None = None       # фаза 11: поправка незрелых периодов

class Series:
    data: pd.DataFrame
    time: str
    outcome: str
    start: Hashable                        # первый период воздействия
    controls: tuple[str, ...] = ()
    denominator: str | None = None
    season: int | None = None

class CrossSection:
    data: pd.DataFrame
    outcome: str
    treatment: str | None = None
    covariates: tuple[str, ...] = ()
    instruments: tuple[str, ...] = ()
    running: str | None = None
    cutoff: float = 0.0
    mediator: str | None = None
    cluster: str | None = None
    weight: str | None = None

class Trial:
    data: pd.DataFrame | Aggregates
    variant: str
    control: Hashable
    metrics: tuple[Mean | Ratio | Quantile, ...]
    unit: str | None = None                # единица назначения; повторы складываются
    cluster: str | None = None
    strata: str | None = None
    exposed: str | None = None
    time: str | None = None
    expected_split: Mapping[Hashable, float] | None = None
```

Метрики: `Mean(name, column, covariates=(), better="up")`, `Ratio(name, numerator, denominator, covariates=(), better="up")`, `Quantile(name, column, q, better="up")`.

**Общие методы:** `issues() -> tuple[Check, ...]`, `fingerprint() -> str` (SHA-256 содержимого, не зависит от порядка строк). У `Panel` ещё `arrays() -> PanelArrays` (`Y` и `D` формы N×T, `cohort` длины N с `inf` для «никогда», веса, ковариаты, подписи), `window(start, end)` и `history()` — всё до первого воздействия.

**Что контракт делает при создании**

| Ситуация | Поведение |
|---|---|
| polars, pyarrow, duckdb-relation | вызывает `to_pandas()`, исходник не меняет |
| целые, `float32`, `Decimal`, nullable-типы | приводит к `float64` |
| дубли `unit × time`, вторая строка на пользователя | `DataProblem` с числом дублей и примером ключей |
| пропуск в метрике, знаменатель ≤ 0 | `DataProblem`; `on_bad_rows="drop"` отбрасывает и пишет число в `issues()` |
| дыры в панели | хранит, `issues()` даёт `warn`; методы, которым нужна полная панель, говорят об этом |
| воздействие выключалось | `cohort` не строится, доступен только `did.switchers` и `switchback.*` |
| все единицы затронуты в первом периоде | `NotIdentified`: нет периода «до» |

При `cohort_meaning="includes_launch"` период запуска затронут частично: он не входит ни в «до», ни в сводный эффект и показывается отдельно.

Для метрик-отношений единица анализа — отношение за единицу и период, вес — знаменатель. Так эффект относится к событию, а не к среднему по единицам, и это записано в `Effect.estimand`.

---

## 5. Результат

`core/effect.py`

```python
class Interval:                   # NamedTuple: value, low, high

class Effect:                     # frozen dataclass
    method: str                   # ID из реестра
    outcome: str
    estimand: str                 # "ATT", "ATE", "ITT", "LATE", "ATO", ...
    absolute: Interval            # на единицу за период
    relative: Interval | None     # доля от контрфактического уровня
    total: Interval | None        # сумма за всё время и все затронутые единицы
    observed: float | None
    counterfactual: float | None
    se: float | None
    p_value: float | None
    level: float                  # 0.95
    inference: str                # "cluster", "placebo", "conformal", "bootstrap", "always_valid", ...
    n: Mapping[str, int]          # units, treated, periods, clusters, rows
    claim: Claim                  # раздел 6
    assumptions: tuple[str, ...]  # ID допущений, тексты — в locale
    checks: tuple[Check, ...]
    tables: Mapping[str, pd.DataFrame]   # "event", "group_time", "weights", "path", ...
    influence: np.ndarray | None  # вклад единиц, N × строк главной таблицы: из него считаются сводки и ковариации
    meta: Mapping[str, Any]       # params, seed, version, fingerprint, tier
```

Методы: `summary(lang=None) -> str`, `to_frame()`, `to_dict()`, `to_json()`, `plot(kind=None)`, `with_checks(*checks)`. `EffectTable` — последовательность `Effect` с `to_frame()`, `summary()` и поправкой на множественность.

`Check` (`core/checks.py`): `id`, `status` (`pass` / `warn` / `fail` / `skip`), `critical: bool`, `statistic`, `threshold`, `params`, `text(lang)`.

**Правило слабой проверки.** Проверка, которая «не нашла нарушения», получает `pass`, только если она нашла бы нарушение размером с половину эффекта с вероятностью не ниже 50%. Иначе `warn` с текстом «проверка слабая».

Интервал относительного эффекта считается совместно с контрфактом (`stats.delta.relative`), а не делением границ. Если контрфакт статистически неотличим от нуля, `relative = None` и есть `warn`.

---

## 6. Что можно утверждать

`Claim` — перечисление. Назначается функцией `core.effect.decide_claim(spec, assignment, checks)`.

| Claim | Когда | Как говорит отчёт |
|---|---|---|
| `causal` | назначение случайное, критичных `fail` нет | «запуск дал +4,1%» |
| `causal_if` | квазиэксперимент, критичных `fail` нет | «запуск дал +4,1%, если города росли бы одинаково» |
| `association` | `obs.*` без проверки чувствительности или есть критичный `fail` | «у пользователей функции на 4,1% больше заказов; причина не доказана» |
| `forecast` | `series.*` без незатронутых рядов | «факт выше прогноза на 4,1%» |
| `accounting` | `explain.*` | «из 4,1% роста 3,0 п.п. — трафик» |

---

## 7. Реестр

`core/registry.py`

```python
class MethodSpec:
    id: str                       # "did.att_gt"
    needs: type                   # Panel, Series, CrossSection, Trial
    estimands: tuple[str, ...]
    designs: tuple[str, ...]      # "random", "staged", "threshold", "self_selected", "single_event"
    assumptions: tuple[str, ...]
    references: tuple[str, ...]   # "arXiv:1803.09015", "doi:10.1257/..."
    tier: Literal["certified", "validated", "experimental"]
    golden: tuple[str, ...]       # пути внутри golden.json
    coverage: tuple[str, ...]     # имена сценариев в tests/coverage

@method(id="did.att_gt", needs=Panel, ...)
def att_gt(panel: Panel, *, ...) -> Effect: ...
```

`lift.methods(family=None, tier=None) -> pd.DataFrame` с колонками `id`, `kind`, `tier`, `needs`, `designs`, `references`, `lift.method(id) -> MethodSpec`, `lift.rerun(effect, data, **overrides) -> Effect` повторяет расчёт по `meta`.

**Уровень подтверждается тестом.** `tests/test_registry.py` обходит реестр: у `certified` есть и `golden`, и `coverage`, у `validated` есть `coverage`, все указанные тесты существуют, у каждого метода есть тексты в обоих языках и источник. Поднять уровень без теста нельзя.

---

## 8. Движок `stats`

```python
linear.ols(y, X, *, weights=None, absorb=(), cluster=None, vcov="HC1", names=None) -> LinearFit
linear.tsls(y, endog, exog, instruments, *, weights=None, cluster=None, vcov="HC1", kappa=1.0) -> LinearFit
#   vcov: "classic" | "HC0" | "HC1" | "HC2" | "HC3" | "cluster" | "twoway" | "HAC:<лаги>"
#   LinearFit: coef, cov, se, df, resid, names, nobs, influence, test(R, r) -> TestResult
demean.absorb(values, groups, weights=None, *, tol=1e-10) -> np.ndarray
logit.fit(y, X, *, weights=None, l2=0.0) -> GlmFit                    # predict(X)
simplex.solve(A, b, *, ridge=0.0, intercept=False, weights=None) -> SimplexFit   # weights, intercept, loss
resample.bootstrap(stat, n, *, clusters=None, draws=999, rng) -> np.ndarray
resample.wild_cluster(fit, index, *, null=0.0, draws=9999, dist="webb", rng) -> WildResult
resample.permutation(stat, assignments, observed) -> float            # p-value, перебор или выборка
resample.uniform_band(influence, estimates, *, level, draws=999, rng) -> tuple[np.ndarray, np.ndarray]
delta.ratio(num, den, cov) -> tuple[float, float]                     # оценка, SE
delta.relative(effect, base, cov, *, level) -> Interval | None        # Филлер
multiplicity.adjust(p, method="holm") -> np.ndarray                   # "holm" | "bh" | "by"
multiplicity.romano_wolf(estimates, influence, *, draws, rng) -> np.ndarray
crossfit.folds(n, k, *, cluster=None, strata=None, rng) -> np.ndarray
crossfit.predict(model, X, y, folds, *, weights=None, subset=None) -> np.ndarray
sequential.confidence_sequence(mean, sd, n, *, alpha, planned_n) -> tuple[float, float]
kalman.fit(y, X=None, *, level="local", season=None) -> StateSpaceFit # forecast(h, X), loglike, params
```

Правила:

- Поправка кластерной дисперсии — G/(G−1) · (N−1)/(N−K). В K входят коэффициенты и эффекты, не вложенные в кластер. Так воспроизводятся SE у `twfe`, `interaction_weighted`, `etwfe` и `stacked` на `mpdta`.
- `absorb` сохраняет единицы с одним наблюдением.
- `simplex.solve` — NNLS с тяжёлой строкой суммы и точным решением на найденном носителе. Рабочий прототип со штрафом и свободным членом — `research/prototypes/sdid.py`.
- Кластеров меньше 30 — вывод по умолчанию через `wild_cluster`, меньше 6 — `permutation`. Цена ошибки измерена в `research/prototypes/simulations.py`.
- Случайность приходит через `rng: np.random.Generator`. Публичные функции принимают `seed: int = 0`.

**Модели для мешающих функций** — любой объект с `fit(X, y, sample_weight=None)` и `predict(X)` либо `predict_proba(X)`. По умолчанию — свои `stats.linear.Ridge` и `stats.logit.Logit` с подбором штрафа и масштабированием, поэтому DML работает и без scikit-learn.

---

## 9. Публичные функции методов

Общее для всех: первый аргумент — контракт, остальные только по имени, `level=0.95`, `seed=0`, результат — `Effect`, если не указано иное.

```python
# did
att_gt(panel, control="not_yet"|"never", method="dr"|"ipw"|"reg", base="varying"|"universal",
       anticipation=0, aggregate="simple"|"event"|"group"|"calendar", bands="pointwise"|"uniform", balance_horizon=None)
two_by_two(panel, method="dr")            imputation(panel, se="bjs"|"gmm", aggregate="simple")
interaction_weighted(panel, control="never")   etwfe(panel, family="gaussian"|"poisson"|"logit")
stacked(panel, pre=3, post=3)             lp(panel, pre=3, post=3)
switchers(panel, horizon=0, placebo=1)    triple(panel, eligible)
continuous(panel, dose)                   staggered_random(panel)          twfe(panel, event=False)
bacon(panel) -> DataFrame
honest(effect, kind="relative"|"smoothness", m=(0.5, 1, 1.5, 2), horizon=0) -> HonestResult   # table, breakdown
pretrend_power(effect, power=0.5) -> Check

# synth
sc(panel, match="outcomes"|"predictors", predictors=None, v=None, inference="placebo"|"conformal"|"time_split"|"ttest")
sdid(panel, inference="placebo"|"jackknife"|"bootstrap")
augmented(panel, ridge="cv")  penalized(panel, penalty="cv")  staggered(panel, pooling="cv")
multi_outcome(panels)  matrix_completion(panel)  factor(panel, factors="cv")  forward(panel)  robust(panel, rank="auto")  trop(panel)

# series
its(series, hac_lags="auto")   structural(series, level="local"|"trend"|"fixed")   counterfactual(series, model, windows=20)

# experiment; trial — Trial, metric — имя метрики
analyze(trial, adjust="holm", sequential=False) -> EffectTable
mean, ratio, quantile, cuped, stratified, cluster, cace, sequential (trial, metric)
cupac(trial, metric, features, model=None)   interaction(trial, metric, other)   shrinkage(effects) -> EffectTable
holdout(trial, metric)   budget_split(trial, metric)   cannibalization(trial, own, siblings) -> EffectTable

# design
sample_size(metric, effect, power=0.8, ...) -> float     mde(metric, n, power=0.8, ...) -> float
srm(trial) -> Check      aa(trial, draws=1000) -> Check
backtest(panel, method, horizon, n_treated=1, effects=(0, .02, .05, .1), select=None, max_runs=500) -> Backtest

# switchback, geo, interference
switchback.design(periods, clusters, carryover, history=None) -> SwitchbackDesign
switchback.effect(panel, carryover=0, method="auto"|"regression"|"ht")
switchback.randomization_test(panel, design, carryover=0, draws=2000) -> Check
geo.design(panel, n_test, horizon, method="synth.sdid", candidates=500) -> GeoDesign
geo.lift(panel, spend=None, method="synth.sdid")   geo.tbr(panel, spend=None)   geo.trimmed_match(pairs, response, spend)
interference.exposure(cs, graph, mapping, design)      interference.two_stage(cs, saturation)

# obs, sens
obs.regression, ipw, entropy_balance, cbps, match, aipw, tmle (cs, estimand="ATE"|"ATT"|"ATO")
obs.aipw(cs, outcome_model=None, propensity_model=None, folds=5, repeats=5, trim=0.01)     # folds — число или готовый вектор частей, 1 — без кросс-фиттинга
obs.dml_plr(cs, ...)   obs.dml_irm(cs, ...)   obs.negative_control(cs, outcome) -> Check
sens.ovb(effect_or_fit, benchmark=None, k=(1, 2, 3)) -> OvbResult      sens.evalue(effect) -> EValue
sens.dml_ovb(effect, cf_y, cf_d)   sens.rosenbaum(effect)   sens.tipping_point(effect, minimum=0.0)

# rdd, iv
rdd.sharp(cs, h="auto", b="auto", kernel="triangular", p=1)   rdd.fuzzy   rdd.kink
rdd.local_randomization(cs, window)   rdd.density(cs) -> Check   rdd.placebo_cutoffs(cs) -> Check
iv.tsls(cs)  iv.liml(cs)  iv.anderson_rubin(cs) -> IntervalSet  iv.effective_f(cs) -> Check
iv.dml_pliv(cs, ...)  iv.dml_iivm(cs, ...)  iv.shift_share(cs, shares, shocks)

# uplift
learner(cs, kind="dr"|"r"|"x"|"t"|"s", outcome_model=None, propensity=None, effect_model=None, folds=5) -> UpliftModel
qini(cs, score) -> Curve    rate(cs, score, kind="autoc"|"qini") -> Interval    gates(cs, score, groups=5) -> EffectTable
policy(cs, score, value=1.0, cost=0.0, budget=None, kind="threshold"|"tree") -> Policy     select(cs, candidates) -> UpliftModel
segments(data, by, shrink=True, adjust="bh") -> EffectTable

# longterm, mediation, qte, explain, meta
longterm.maturity(data, *, exposed_at, converted_at, as_of, horizon, value=None, variant=None) -> Maturity     # строки
longterm.maturity_from_table(table, *, cohort, lag, exposed, value, horizon, variant=None) -> Maturity           # «когорта × лаг»
longterm.ppi(trial, metric, surrogates, labeled)   longterm.surrogate_index(trial, history, surrogates, outcome)
mediation.natural(cs) -> EffectTable    qte.effect(cs, q)    qte.changes_in_changes(panel, q)
explain.lmdi(before, after, factors, by=None)  explain.kitagawa(before, after, by, rate, weight)
explain.shapley(before, after, formula)  explain.segments(before, after, by, metric) -> Contributions
meta.pool(effects, method="random") -> Effect

# dag
Graph(edges)                              # "A -> Y; X -> A; X -> Y" или список пар
  .d_separated(a, b, given=()) -> bool    .implications() -> tuple[Independence, ...]    .test(data) -> tuple[Check, ...]
  .adjustment_sets(treatment, outcome)  .frontdoor_sets(treatment, outcome)  .instruments(treatment, outcome) -> tuple[frozenset[str], ...]
```

Небольшие результаты, у каждого есть `summary(lang)`:

| Класс | Поля |
|---|---|
| `HonestResult` | `table`, `breakdown` |
| `OvbResult` | `rv`, `rv_alpha`, `partial_r2`, `bounds` |
| `EValue` | `point`, `limit` |
| `IntervalSet` | `parts`: отрезок, два луча, вся прямая или пусто |
| `Curve` | `x`, `y`, `area` |
| `UpliftModel` | `predict(X)`, `scores`, `effect`, `spec` |
| `Policy` | `assign(X)`, `value`, `rules`, `share`, `cost` |
| `Maturity` | `share`, `matured`, `ready_at`, `table` |
| `Contributions` | `table`, `total` |
| `SwitchbackDesign` | `schedule`, `block`, `mde`, `floor`, `n_blocks` |
| `GeoDesign` | `test`, `control`, `mde`, `size`, `cost` |

Имена методов в реестре — это путь функции: `did.att_gt`, `geo.lift`. Функции, которые возвращают `Check`, таблицу или кривую, в реестре помечены `kind="diagnostic"`.

---

## 10. Планирование и протокол

`study/`

```python
Study(data, *, question, assignment, primary=None, decision=None, shared_budget=None, graph=None, journal=None, lang=None)
  .plan() -> PlanReport              # table: method, status, reason, tier, size, mde; recommended
  .declare(method, *, robustness=(), **params) -> Protocol
  .run() -> StudyResult              # effect, robustness: EffectTable, money, verdict, protocol
  .explore(method, **params) -> Effect
  .refute(tests=None) -> RefutationReport
  .report(path=None, *, format="md"|"html"|"json", lang=None) -> str
Study.verify(journal, data) -> Check
```

`assignment`: `"random"`, `"staged"`, `"threshold"`, `"self_selected"`, `"single_event"`.

**Как `plan()` выбирает.** Берёт из реестра методы, у которых подходят `needs` и `designs`, уровень не ниже `validated`, и отсеивает по данным:

| Условие | Следствие |
|---|---|
| затронутая единица одна | `synth.sc` и `synth.sdid` с плацебо; `did.*` исключены: по одной единице дисперсию не оценить |
| затронуто 2–9 | `synth.sdid`, `synth.staggered` впереди `did.*` |
| затронуто ≥ 10 и ≥ 10 незатронутых или ещё не затронутых | `did.att_gt` |
| доноров меньше 19 | плацебо по единицам не может дать p < 0,05: `warn` и другой способ вывода |
| незатронутых единиц нет совсем | остаются `series.*`; без рядов-предикторов `claim = "forecast"` |
| периодов до запуска меньше 5 | `synth.*` исключены |
| периодов до запуска меньше 2 | остаётся `did.two_by_two`, проверка трендов — `skip` |
| `shared_budget=True` и `assignment="random"` | обычный A/B исключён, рекомендуется `experiment.budget_split` |
| `related` пуст | `warn`: каннибализация не проверена |
| не осталось ни одного метода | вердикт `no_claim` и список данных, которых не хватает |

Для оставшихся запускается `design.backtest` на истории. Метод с фактическим размером 5%-ного теста выше 10% понижается до «возможен, но ошибается на вашей истории».

Исключённый метод можно объявить вручную: расчёт пройдёт, но результат получит критичный `fail` с той же причиной.

**Журнал** — JSON Lines, по строке на событие `create`, `declare`, `run`, `explore`, `refute`: номер, время, метод, параметры, отпечаток данных, версия, SHA-256 предыдущей строки. `run()` без `declare()` работает, но результат помечен как разведочный. Отчёт печатает: «Посчитано 7 спецификаций, основная объявлена до расчёта: да/нет».

---

## 11. Проверка процедуры на истории

`design.backtest` — главный ответ на вопрос «можно ли этому верить на моих данных».

1. Берёт `panel.history()` — период, где воздействия не было.
2. Выбирает случайные или все возможные ложные запуски: единицы и дату.
3. Если передан `select`, заново подбирает контроль для каждого.
4. Запускает метод и собирает оценку, интервал, p-value.
5. Для каждого значения из `effects` умножает метрику затронутых на 1 + эффект и повторяет.

`Backtest`: `size` (доля ложных срабатываний при нулевом эффекте), `power` по сетке, `mde` (наименьший эффект с мощностью 80%), `bias`, `coverage`, `runs: DataFrame`. Если возможных запусков меньше `max_runs`, перебираются все.

---

## 12. Опровержения

`refute.run(effect, data, tests=None) -> RefutationReport` повторяет расчёт через `lift.rerun`.

| Тест | Что делает | `fail`, если |
|---|---|---|
| `placebo_time` | переносит запуск в прошлое | интервал не накрывает 0 |
| `placebo_units` | «запускает» на незатронутых | эффект среди них не выделяется, p > 0,1 |
| `placebo_outcome` | метрика, на которую влиять не могли | интервал не накрывает 0 |
| `leave_one_out` | убирает по одному донору, кластеру, когорте | знак меняется |
| `window` | сдвигает границы периода | знак меняется |
| `inject` | добавляет известный эффект | он вне 95%-ного интервала |
| `noise_covariate` | случайная ковариата | сдвиг больше 0,5 SE |

`placebo_units`, `leave_one_out` и `window` судят об эффекте, интервал которого не накрывает 0. Для нулевого эффекта они получают `skip`: там знак меняется сам собой.

---

## 13. Деньги и вердикт

```python
Decision(unit_value, scale, cost=0.0, horizon=1, half_life=None, min_effect=0.0, max_loss=None, currency="RUB")
decide.money(effect, decision, *, draws=20_000, seed=0) -> Money
decide.verdict(effect, money, decision) -> Verdict
```

- `unit_value`, `scale`, `cost` — число или распределение: `Normal(mean, sd)`, `Triangular(low, mode, high)`, `Uniform(low, high)`.
- Результат одной симуляции: эффект × ценность × масштаб × Σ затухания по горизонту − затраты. Затухание периода t: 0,5^(t / half_life).
- `Money`: `p10`, `p50`, `p90`, `prob_positive`, `prob_worth` (эффект не ниже `min_effect`), `breakeven_effect`, `expected_loss`, `draws`.
- Эффект берётся из `N(value, se)`. Когда `se` нет, он выводится из ширины интервала.
- `decision=None` — отчёт без денег и вердикта: только эффект и проверки.

| Вердикт | Условие, сверху вниз |
|---|---|
| `no_claim` | claim — `association`, `forecast` или `accounting` |
| `ship` | `prob_positive` ≥ 0,9, `prob_worth` ≥ 0,5 и P10 не ниже −`max_loss` |
| `stop` | `prob_positive` ≤ 0,1 |
| `more_data` | всё остальное; в тексте — какого размера выборка нужна |

---

## 14. Отчёт

Один документ, Markdown или автономный HTML без внешних файлов. Порядок:

1. Вывод одним предложением с вердиктом.
2. Масштаб: факт, контрфакт, эффект абсолютный, относительный и накопленный.
3. Деньги: P10, P50, P90, точка безубыточности.
4. Насколько верить: claim, допущения, проверки, результаты опровержений, итог `backtest`.
5. Соседи: каннибализация или пометка, что она не проверена.
6. Следующий шаг.
7. Методика: метод, параметры, число посчитанных спецификаций, версия, отпечаток данных.

Числа округляются до двух значащих цифр неопределённости. Графики добавляются, если установлен `prodlift[plot]`.

---

## 15. Данные, симуляции, покрытие

`lift.data.load(name) -> DataFrame` скачивает открытый набор по закреплённой ссылке и сверяет SHA-256, `lift.data.available() -> DataFrame` показывает имя, размер, источник и лицензию.

`sim/`: `trial`, `panel`, `series`, `cross_section`, `threshold`, `market` возвращают `Simulated(data: контракт, truth: Mapping[str, float])`. Параметры: размер эффекта, разнородность, автокорреляция, нарушение допущений, перенос, общий бюджет, задержка конверсий.

```python
sim.coverage(method, make, *, runs=1000, truth="ATT", seed=0, jobs=1) -> CoverageReport
# bias, rmse, coverage, size, power, width, failures
```

| Проверка | Быстрый прогон, 300 симуляций | Полный, 2 000 |
|---|---|---|
| покрытие 95%-ного интервала | 0,91–0,985 | 0,935–0,965 |
| размер 5%-ного теста | ≤ 0,085 | ≤ 0,065 |
| \|смещение\| | ≤ 0,2 SE | ≤ 0,1 SE |

Границы — примерно три стандартные ошибки самой симуляции. Быстрый — в каждом PR, полный — раз в неделю и перед релизом. Для методов, где вывод заведомо консервативный (конформный, плацебо, always-valid), верхней границы покрытия нет.

---

## 16. Агрегаты и SQL

`Aggregates` хранит по строке на `вариант × страта`: `n`, средние и ковариации с делителем n. Суммы квадратов не используем: на больших числах теряется точность.

```python
Aggregates.from_frame(df, group_by, columns)     Aggregates.from_table(table, group_by, columns)
sql.moments(source, *, unit, variant, metrics, strata=None, where=None, dialect="clickhouse") -> str
sql.panel(source, *, unit, time, outcome, denominator=None, where=None, dialect="clickhouse") -> str
```

Диалекты: `clickhouse` (`covarPopStable`), `duckdb`, `postgres` (`covar_pop`), `yql`. Библиотека возвращает текст запроса, выполняет его пользователь. Имена проверяются регулярным выражением идентификатора, `where` вставляется как есть и помечен в документации.

Результат из агрегатов обязан совпадать с расчётом по строкам до 1e-9.

---

## 17. Мосты и дополнительные наборы

| Набор | Пакеты | Зачем |
|---|---|---|
| `ml` | scikit-learn ≥ 1.5 | гибкие модели |
| `plot` | matplotlib ≥ 3.8 | графики |
| `forest` | econml ≥ 0.17, Python < 3.15 | каузальный лес |
| `graph` | dowhy ≥ 0.14, Python < 3.15 | GCM, опровержения DoWhy |
| `bayes` | causalpy ≥ 0.9 | байесовские модели |
| `mcp` | mcp ≥ 2 | сервер для агентов |
| `all` | `ml`, `plot`, `forest`, `graph`, `mcp` | ставится одной командой |

```python
bridge.econml.forest(cs, **params) -> UpliftModel          bridge.causalml.tree(cs, **params) -> UpliftModel
bridge.stochtree.bcf(cs, **params) -> UpliftModel          bridge.causalpy.synthetic_control(panel, **params) -> Effect
bridge.dowhy.refute(effect, data) -> RefutationReport      bridge.dowhy.attribute(before, after, graph) -> Contributions
bridge.pyfixest.feols(formula, data, **params) -> Effect   bridge.causal_learn.pc(data, **params) -> dag.Graph
bridge.mmm.roi_prior(effect, spend) -> tuple[float, float]     # mu, sigma логнормального распределения ROI для Meridian
bridge.mmm.lift_tests(effects, channel, x, delta_x) -> DataFrame   # channel, x, delta_x, delta_y, sigma для PyMC-Marketing
bridge.crosscheck(effect, data) -> DataFrame               # тот же вопрос установленным пакетам, расхождение в SE
```

CausalML и stochtree остаются мостами без набора: CausalML ≥ 0.17 требует scipy ≥ 1.16, а DoWhy 0.14 на Python до 3.13 — не новее 1.15.3, вместе они не ставятся. Нет пакета — `MissingExtra` с готовой командой установки.

---

## 18. Язык, ошибки, стиль

- Код, имена и docstring — на английском. Тексты для пользователя — в `locale/en.json` и `locale/ru.json`, ключи одинаковые. Язык: аргумент `lang`, затем `lift.options.lang`, затем `PRODLIFT_LANG`, затем `en`.
- Ошибки: `DataProblem`, `NotIdentified`, `MissingExtra` — наследники `ProdliftError`. Сообщение говорит, что не так, где и что сделать.
- Docstring в формате numpydoc: формула или ссылка на статью, допущения, пример, который проходит doctest.
- Типы везде, `py.typed`, `mypy --strict` на `core` и `stats`.

---

## 19. Упаковка и бюджеты

| Параметр | Значение |
|---|---|
| Имя на PyPI и импорт | `prodlift` (свободно на 28.12.2026) |
| Репозиторий | `klipbn/causal_inference_prodlift`, публичный |
| Лицензия, автор | MIT, Alexey Voronko |
| Python | `>=3.11`; CI: 3.11, 3.12, 3.13, 3.14, 3.15 |
| Обязательные зависимости | `numpy>=2.0`, `pandas>=2.2.2`, `scipy>=1.13` — нижние границы проверены вместе на 3.11 |
| Сборка | hatchling, раскладка `src/`, версия в `prodlift/__init__.py` |
| Версии | SemVer; до 1.0 минорная может ломать совместимость с записью в CHANGELOG |
| Документация | Sphinx, pydata-sphinx-theme, MyST-NB, numpydoc; GitHub Pages. Material for MkDocs объявлен завершённым, Zensical ещё 0.1 |
| README | `README.md` на английском, `README.ru.md` на русском |
| `import prodlift` | не дольше 1,3 × `import pandas`; `scipy.stats`, matplotlib и sklearn не загружаются |
| `did.att_gt` | 2 млн строк — до 5 с (прототип — 1,3 с) |
| `synth.sc` с перебором плацебо, 39×31 | до 1 с (прототип — 0,3 с) |
| `design.backtest`, 200 запусков `synth.sdid`, 40×60 | до 15 с (прототип — 4 с) |
| Быстрые тесты | до 2 минут |
| Wheel | до 1 МБ, без данных |

---

## 20. Публичность

Репозиторий публичный. В коде, примерах, тестах, коммитах и документации — только открытые или сгенерированные данные и нейтральные примеры: города, доставка, подписка. Названия внутренних продуктов, таблиц, задач, метрик компании и адреса сервисов в репозиторий не попадают.
