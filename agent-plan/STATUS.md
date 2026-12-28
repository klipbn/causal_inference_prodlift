# Ход работы над 0.9.0

## Фаза 1. Каркас

✅ T1.1 — uv sync --locked на 3.11 и 3.15, make check build, twine и тест содержимого архивов прошли.
✅ T1.2 — actionlint и zizmor чисты, проверка публичности прошла 12 тестов. Локально Python 3.11–3.15 и минимальные зависимости на 3.11. Эталоны и покрытие проверяются в конце фазы.
✅ T1.4 — uv run pytest tests/core проверяет JSON, все пять Claim, оба языка и порог мощности. Мутация округления нарушила 5 тестов.
✅ T1.3 — Контракты данных. uv run --locked --group reference --with pyarrow pytest -q tests/core/test_contracts.py tests/coverage/test_contract_ratio.py tests/properties/test_contracts.py — 30 passed, make check.
✅ T1.5 — Реестр. uv run --locked --group reference pytest -q tests/test_layers.py tests/test_registry.py — 10 passed, make check.
✅ T1.7 — PRODLIFT_REQUIRE_DATA=1 uv run pytest tests/data tests/golden — 23 passed. Проверены 12 наборов и подмена данных в кеше.
✅ T1.6 — Симуляторы и лаборатория покрытия. uv run --locked --group reference pytest -q tests/coverage/test_sim.py tests/golden/test_sim_market.py tests/properties/test_sim_truth.py — 29 passed, make check.
✅ T1.8 — make check — 112, golden — 16, coverage-quick и coverage — по 13, build и public прошли. Эталоны пересчитаны отдельно на 3.12, совпали все 12 разделов. progress.py указал конец фазы.

Повторная проверка фазы 1 — исправить порядок числовых строк времени и сохранение numpy.datetime64 → отдельно проверить регрессии и мутации → повторить чистый клон.
