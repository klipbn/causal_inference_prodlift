# Фаза 1. Каркас

## Промпт для запуска

```
Фаза 1 «Каркас». Прочитай agent-plan/00-AGENT-RULES.md, agent-plan/01-bootstrap.md, agent-plan/design.md целиком, research/04-golden-and-traps.md.
Цель — библиотека, которая ставится, проверяется в CI и умеет описать данные, результат и метод. Методов ещё нет. Выполни T1.1–T1.8, итог в agent-plan/STATUS.md, стоп.
Коммитить по задачам в ветку phase-01 разрешаю. Push, PR и публикацию — нет.
```

## Цель

Всё, на что опираются следующие фазы: упаковка, контракты, `Effect`, реестр, симуляторы и эталоны. После этой фазы новый метод — это один модуль, одна запись в реестре и три теста.

## Задачи

### T1.1. Проект
- **Файлы:** `pyproject.toml`, `uv.lock`, `Makefile`, `LICENSE`, `CHANGELOG.md`, `THIRD_PARTY.md`, `.gitignore`, `src/prodlift/{__init__.py,py.typed}`, `tests/test_package.py`.
- **Сделать:** design §19: hatchling, `src/`, версия `0.1.0.dev0` в `__init__.py`, дополнительные наборы из design §17. Группы разработки: `test` (pytest, pytest-xdist, hypothesis, polars, duckdb), `sql` (chdb), `lint` (ruff, mypy), `reference` (statsmodels, scikit-learn, linearmodels). Подмодули и классы открываются лениво через `__getattr__`. `.gitignore` закрывает `.venv`, `.refenv`, `.golden-cache`, `dist`, `.DS_Store` и кеши: `__pycache__`, pytest, ruff, mypy, hypothesis. Цели `Makefile`: `check` (ruff, mypy, быстрые тесты), `golden`, `coverage-quick`, `coverage`, `build`, `public`.
- **Приёмка:** `uv sync` проходит на 3.11 и 3.15. `make build` собирает wheel и sdist, `twine check --strict` чистый, в wheel только `prodlift/` и метаданные, в sdist — `src/`, `README.md`, `LICENSE`, `CHANGELOG.md`: без явного `only-include` туда уедут план агента и исследование. Тест в отдельном процессе: после `import prodlift` в `sys.modules` нет `scipy.stats`, `matplotlib`, `sklearn`.

### T1.2. CI и проверка публичности
- **Файлы:** `.github/workflows/{ci,weekly}.yml`, `.github/dependabot.yml`, `tools/check_public.py`, `tests/test_check_public.py`.
- **Сделать:** `ci.yml` запускается на PR и на push в `main`: стиль и типы; тесты на Linux 3.11–3.15, на macOS и Windows 3.13; нижние границы зависимостей (`--resolution lowest-direct`, 3.11); эталоны с кешем данных; сборка. `weekly.yml`: полное покрытие и свежие версии зависимостей. Действия закреплены по SHA, права `contents: read`. `check_public.py` ищет домашние пути, почту, токены (`pypi-`, `ghp_`, `sk-`), внутренние домены и слова из файла `PRODLIFT_FORBIDDEN_FILE`, который лежит вне репозитория; адреса авторов в новых коммитах — только `users.noreply.github.com`.
- **Приёмка:** `uvx --from actionlint-py actionlint` и `uvx zizmor .github/workflows` без замечаний. Каждый шаг `ci.yml` выполнен локально той же командой. `check_public.py` находит подложенные путь, почту, токен и слово из `PRODLIFT_FORBIDDEN_FILE`, а на самом репозитории чист. Переменная задана, но файла нет — ошибка, а не пропуск проверки.

### T1.3. Контракты данных
- **Файлы:** `src/prodlift/core/{contracts,errors}.py`, `tests/core/test_contracts.py`, `tests/properties/test_contracts.py`.
- **Сделать:** design §4 целиком: `Panel`, `PanelArrays`, `Series`, `CrossSection`, `Trial`, `Mean`, `Ratio`, `Quantile`. `Trial` пока принимает только таблицу, агрегаты — в фазе 6.
- **Приёмка:** тест на каждую строку таблицы «Что контракт делает при создании». Свойства: перестановка строк не меняет `fingerprint()` и `arrays()`; одна и та же панель из pandas, polars и duckdb даёт равные массивы; исходная таблица не изменилась. `Panel` на 2 млн строк создаётся до 2 с.

### T1.4. Результат, проверки, язык
- **Файлы:** `src/prodlift/core/{effect,checks,i18n}.py`, `src/prodlift/locale/{ru,en}.json`, `tests/core/{test_effect,test_checks,test_i18n}.py`.
- **Сделать:** design §5, §6, §18: `Effect`, `EffectTable`, `Interval`, `Check`, `Claim`, `decide_claim`, `lift.options`. Правило слабой проверки — функция, а не соглашение.
- **Приёмка:** `Effect` → JSON → `Effect` без потерь, включая `None` и бесконечности. Снимки `summary("ru")` и `summary("en")` для каждого из пяти `Claim`; в тексте для `association` нет слов «эффект» и «effect». Проверка без нарушения и с мощностью ниже 50% получает `warn`. 1794,34 при SE 671,0 печатается как «1 790 ± 670». Наборы ключей в двух языках равны.

### T1.5. Реестр
- **Файлы:** `src/prodlift/core/registry.py`, `tests/{test_registry,test_layers}.py`.
- **Сделать:** design §3 и §7: `MethodSpec`, декоратор `@method`, `lift.methods()`, `lift.method()`, `lift.rerun()`. Тест слоёв разбирает импорты через `ast`.
- **Приёмка:** учебный метод уровня `certified` без пути в `golden` роняет `test_registry`; импорт `sklearn` на верхнем уровне `stats` роняет `test_layers`. `lift.rerun(effect, data)` повторяет оценку бит в бит.

### T1.6. Симуляторы и лаборатория покрытия
- **Файлы:** `src/prodlift/sim/{generators,coverage}.py`, `tests/sim/{test_generators,test_coverage}.py`.
- **Сделать:** design §15. Правда берётся из потенциальных исходов, а не из параметра «примерно». Зёрна — через `SeedSequence.spawn`, параллельность — через процессы. `sim.market` повторяет схему `shared_budget` из `research/prototypes/simulations.py`.
- **Приёмка:** разность средних на `sim.trial` попадает в быстрые границы design §15. Та же оценка с SE, делённой на 1,5, покрывает около 81% и отбраковывается. Результат одинаков при `jobs=1` и `jobs=4`. На `sim.market` со спросом +10% правда +1,8%, а обычное сравнение групп показывает +10,0%, допуск 0,5 п.п.

### T1.7. Данные и эталоны
- **Файлы:** `src/prodlift/data/{__init__.py,sources.json}`, `tests/golden/{conftest.py,test_data.py}`, `tests/data/test_loader.py`.
- **Сделать:** `lift.data.load(name)` и `lift.data.available()` для 12 наборов из `golden.json` → `meta.datasets`, лицензии — из 04 §1. Ещё две записи там, `mpdta_r_*`, — таблицы эталонов R, их не публикуем. `prop99` разделён точкой с запятой. Файл скачивается по HTTPS, проверяется по SHA-256, лежит в кеше (`PRODLIFT_CACHE`, иначе папка кеша системы). В тестах — функция `golden("synth.sdid.att")` и классы допусков из 04 §3. Нет сети — тест пропускается, с `PRODLIFT_REQUIRE_DATA=1` — падает; в CI переменная включена.
- **Приёмка:** все наборы загружаются, число строк и столбцов равно `golden: datasets`. Повторная загрузка работает без сети. Подменённый файл даёт `DataProblem` и удаляется. Ошибка в пути `golden(...)` показывает ближайшие ключи.

### T1.8. Навигация и журналы
- **Файлы:** `agent-plan/{STATUS,DECISIONS,QUESTIONS}.md`, `AGENTS.md`.
- **Сделать:** журналы по 00 §7. В `AGENTS.md` добавить таблицу команд `make` и карту `src/`.
- **Приёмка:** каждая команда из `AGENTS.md` выполнена, вывод в `STATUS.md` одной строкой.

## Готово, когда

- [ ] `make check` проходит до 2 минут на чистом клоне.
- [ ] Учебный метод из теста реестра добавляется в один файл без правок ядра.
- [ ] `uv.lock` не содержит ничего, кроме numpy, pandas, scipy и их зависимостей, для набора по умолчанию.
- [ ] `make public` чистый.

## Проверка человеком (5 минут)

1. `uv sync && make check`.
2. `uv run python -c "import prodlift as lift; d = lift.data.load('prop99'); print(d.head()); print(lift.sim.panel(seed=1).truth)"`.
3. Сломать данные: продублировать строку в `Panel` и прочитать ошибку. Понятно ли, что делать?

## Подсказки

- Кеш данных в CI: ключ — хеш `golden.json`.
- `chdb` тянет большой `chdb-core`, поэтому он в отдельной группе `sql`: в CI ставь её только в задании с SQL.
- Один `uv.lock` на 3.11–3.15 со всеми наборами и группами собирается: проверено 28.12.2026, 145 пакетов. У `forest` и `graph` нужен маркер `python_version < "3.15"`.
- pandas 3 хранит строки в отдельном типе `str`: сравнивай группы по значениям, а не по `dtype == object`.
