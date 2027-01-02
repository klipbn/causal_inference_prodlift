# Собрать больше данных · При выполнении допущений запуск изменил показатель на 2,00 [1,00 – 3,00] · 95%.

## Масштаб

- &lt;script&gt;alert("x")&lt;/script&gt;

- orders · ATT

- Факт · —

- Контрфакт · —

- Абсолютное изменение · 2,00 \[1,00 – 3,00\]

- Относительное изменение (доля) · —

- Накопленное изменение · —

## Чистый доход

- P10 · -6,5 RUB

- P50 · 0,0 RUB

- P90 · 6,5 RUB

- Изменение для безубыточности · 2

## Надёжность вывода

- Причинный вывод возможен при выполнении допущений.

- Доля ложных срабатываний на истории, число прогонов 10 · 0,2

- На истории больше 10% ложных срабатываний. Проверьте группу сравнения.

## Соседние метрики

- Каннибализация не проверена.

## Следующий шаг

- Нужно больше данных. По этим параметрам нельзя определить размер выборки.

## Методика

- did.att_gt

- Параметры · {}

- Посчитано спецификаций · 1

- Основная спецификация объявлена до расчёта · Да

- Версия · 0.1.0.dev0

- Отпечаток данных · <fingerprint>

## Журнал исследования

    {"event": "create", "fingerprint": "<fingerprint>", "method": null, "number": 1, "params": {"assignment": "staged", "shared_budget": null}, "previous": "<previous>", "time": "<time>", "version": "0.12.0.dev0"}

    {"event": "declare", "fingerprint": "<fingerprint>", "method": "did.att_gt", "number": 2, "params": {"params": {}, "robustness": [], "source": "g", "start": "4"}, "previous": "<previous>", "time": "<time>", "version": "0.12.0.dev0"}

    {"event": "run", "fingerprint": "<fingerprint>", "method": "did.att_gt", "number": 3, "params": {"aggregate": "simple", "anticipation": 0, "balance_horizon": null, "bands": "pointwise", "base": "varying", "control": "not_yet", "level": 0.95, "method": "dr", "seed": 0}, "previous": "<previous>", "time": "<time>", "version": "0.12.0.dev0"}
