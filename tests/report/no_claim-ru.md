# Причинный вывод недоступен · Разница между группами 2,00 [1,00 – 3,00] · 95%.

## Масштаб

- &lt;script&gt;alert("x")&lt;/script&gt;

- orders · ATT

- Факт · —

- Контрфакт · —

- Абсолютное изменение · 2,00 \[1,00 – 3,00\]

- Относительное изменение (доля) · —

- Накопленное изменение · —

## Чистый доход

- Расчёт по сценарию. Причинная связь не доказана.

- P10 · 13,5 RUB

- P50 · 20,0 RUB

- P90 · 26,5 RUB

- Изменение для безубыточности · 0

## Надёжность вывода

- Причина различия не доказана.

- Доля ложных срабатываний на истории, число прогонов 10 · 0,2

- На истории больше 10% ложных срабатываний. Проверьте группу сравнения.

## Соседние метрики

- Каннибализация не проверена.

## Следующий шаг

- Пересмотрите дизайн и устраните причины проваленных проверок.

## Методика

- did.att_gt

- Параметры · {}

- Посчитано спецификаций · 1

- Основная спецификация объявлена до расчёта · Да

- Версия · 0.1.0.dev0

- Отпечаток данных · <fingerprint>

## Журнал исследования

    {"event": "create", "fingerprint": "<fingerprint>", "method": null, "number": 1, "params": {"assignment": "staged", "shared_budget": null}, "previous": "<previous>", "time": "<time>", "version": "0.11.0.dev0"}

    {"event": "declare", "fingerprint": "<fingerprint>", "method": "did.att_gt", "number": 2, "params": {"params": {}, "robustness": [], "source": "g", "start": "4"}, "previous": "<previous>", "time": "<time>", "version": "0.11.0.dev0"}

    {"event": "run", "fingerprint": "<fingerprint>", "method": "did.att_gt", "number": 3, "params": {"aggregate": "simple", "anticipation": 0, "balance_horizon": null, "bands": "pointwise", "base": "varying", "control": "not_yet", "level": 0.95, "method": "dr", "seed": 0}, "previous": "<previous>", "time": "<time>", "version": "0.11.0.dev0"}
