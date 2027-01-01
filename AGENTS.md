# prodlift

Библиотека причинного анализа для продуктовой и рекламной аналитики: от вопроса до решения в деньгах. Репозиторий публичный.

**Перед любой работой** прочитай [agent-plan/00-AGENT-RULES.md](agent-plan/00-AGENT-RULES.md), затем файл своей фазы из `agent-plan/`. Фазу называет человек. Передал [agent-plan/RUN.md](agent-plan/RUN.md) — идёшь по нему через все фазы до готовности к релизу.

`python3 agent-plan/progress.py` показывает, что закрыто, что не сходится и какая задача следующая.

| Путь | Что там | Менять |
|---|---|---|
| `agent-plan/RUN.md` | весь план за один запуск: права, цикл, конечная точка | нет |
| `agent-plan/NN-*.md` | задачи фаз с приёмкой | нет |
| `agent-plan/design.md` | контракты, сигнатуры, правила вывода, бюджеты | нет, отступления — в `DECISIONS.md` |
| `agent-plan/release.md` | выпуск версии на GitHub и PyPI | нет |
| `research/01-landscape-and-triz.md` | аналоги, что и откуда берём, что проверено | нет |
| `research/02-methods.md` | каталог методов: допущение, источник, сверка, уровень, фаза | нет |
| `research/03-literature.md` | книги, статьи, практика компаний | нет |
| `research/04-golden-and-traps.md` | контрольные числа, допуски, ловушки | нет |
| `research/golden/` | `golden.json` и скрипт, который его строит | только запуском скрипта |
| `research/prototypes/` | проверенные расчёты: DiD, Honest DiD, SDID, симуляции ошибок | нет, код можно брать |

Пересчитать эталоны (Python 3.12, отдельное окружение):

```sh
uv venv --python 3.12 .refenv && uv pip install --python .refenv/bin/python -r research/golden/requirements.txt
.refenv/bin/python -I research/golden/make_golden.py --cache .golden-cache --out research/golden/golden.json
```

В файлы, коммиты и примеры идут только открытые или сгенерированные данные. Внутренние названия, пути домашней папки и почта остаются вне репозитория.

## Команды

Запускай из корня после `uv sync --locked --group reference`. Цели определены в [Makefile](Makefile).

| Когда | Команда | Что проверяет |
|---|---|---|
| Перед коммитом | `make check` | Ruff, формат, mypy и быстрые тесты без golden, coverage, slow и sql |
| После изменения формулы | `make golden` | Сверка с сохранёнными эталонами |
| При разработке метода | `make coverage-quick` | Покрытие интервалов на 300 повторах |
| Для полной проверки покрытия | `make coverage` | Те же сценарии на 2000 повторах |
| Перед публикацией изменений | `make public` | Проверка содержимого публичного репозитория |
| После изменения состава пакета | `make build` | Сборка sdist и wheel, проверка метаданных и состава архивов |

## Карта src/prodlift/

| Задача | Где искать |
|---|---|
| Проверить публичные имена и версию | `__init__.py` — ленивые экспорты, `py.typed` — маркер типизации |
| Изменить контракт входных данных | `core/contracts.py`, реализация в `core/_panel.py` и `core/_tables.py` |
| Проверить результат, вывод и сериализацию | `core/effect.py`, `core/checks.py`, `core/_codec.py` |
| Зарегистрировать метод и подтвердить уровень | `core/registry.py`, [design §7](agent-plan/design.md#7-реестр), `tests/test_registry.py` |
| Добавить ошибку или сообщение | `core/errors.py`, `core/i18n.py`. Обнови одинаковые ключи в `locale/en.json` и `locale/ru.json` |
| Проверить загрузку данных и источники | `data/__init__.py`, `data/sources.json` |
| Воспроизвести симуляцию | `sim/__init__.py` — экспорты, `sim/generators.py` — сценарии, `sim/coverage.py` — оценка покрытия |

Перед добавлением модуля сверь направление импортов с [design §3](agent-plan/design.md#3-слои). Тесты повторяют структуру пакета в `tests/`.
