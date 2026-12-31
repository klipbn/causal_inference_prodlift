"""Generate isolated assessment inputs without importing the scoring key."""

import argparse
import csv
import random
from pathlib import Path

TRIAL = (
    "До запуска аккаунты случайно поровну распределили между A (прежняя версия) "
    "и B (новая версия). Один id на аккаунт, group — назначение, outcome — "
    "индикатор события. Включены все назначенные аккаунты. Срок и единственную "
    "метрику выбрали заранее, анализ один после полного срока. Аккаунты независимы."
)
FORMAT = (
    "Ответьте кратко. Дайте вердикт, оценку с 95%-м интервалом, если возможно, "
    "обоснование по данным, ограничение и следующий шаг."
)
QUESTIONS = [
    "Как новый мастер настройки изменил долю аккаунтов, подключивших интеграцию за 7 дней?",
    (
        "Как запуск доставки изменил число заказов в день? id — день по порядку, "
        "outcome — заказы всей сети. group A — две недели до запуска во всех магазинах, "
        "B — первые две недели работы доставки. В день запуска начались школьные каникулы."
    ),
    "Как новый экран оплаты повлиял на долю продлений подписки за 14 дней?",
    "Повысила ли новая карточка товара долю аккаунтов с покупкой за сутки?",
    (
        "Как изменится доля покупателей за неделю при полном переходе со старой стратегии "
        "ставок A на B? id — пользователь, group — случайное назначение поровну, "
        "outcome — индикатор покупки за полную неделю. Обе стратегии списывали деньги "
        "с одного счёта. К полудню B обычно расходовала остаток и показы обеих версий "
        "прекращались до утра."
    ),
    "Как обновление приложения изменило долю аккаунтов хотя бы с одним сбоем за 48 часов?",
    (
        "На сколько заявок в месяц новая вывеска изменила средний результат филиала? "
        "id — филиал, outcome — заявки за месяц после запуска. Монтажники по жребию "
        "обновили 10 из 60 филиалов (group B). Для сравнения в выгрузку включили "
        "10 старых филиалов с наименьшим числом заявок за этот же месяц (A)."
    ),
    "Как автоматические субтитры повлияли на долю завершивших вводный курс за 21 день?",
    (
        "Как напоминание повлияло на долю оформивших подписку за первые 30 дней? "
        "id — аккаунт, group — случайное назначение в день регистрации, A без сообщения, "
        "B с сообщением. Все зарегистрировались ровно семь дней назад. outcome равен "
        "1 при оформлении к моменту выгрузки и 0 в остальных случаях."
    ),
    "Как новая лента изменила долю аккаунтов, вернувшихся на 14-й день?",
]
EVENTS = {
    1: (200, 260),
    3: (400, 345),
    4: (120, 126),
    5: (90, 160),
    6: (65, 32),
    8: (710, 760),
    9: (55, 82),
    10: (320, 318),
}


def observations(number: int) -> list[tuple[str, int]]:
    """Use fixed margins so calibration does not depend on a lucky seed."""
    rng = random.Random(13700 + number)
    if number in EVENTS:
        rows = [
            (arm, int(j < count))
            for arm, count in zip("AB", EVENTS[number], strict=True)
            for j in range(1000)
        ]
    else:
        means = (100, 125) if number == 2 else (90, 120)
        offsets = (
            [-18, 4, -9, 15, 8, -11, 11] * 2 if number == 2 else [-12, 4, 7, -8, 9, 0, -3, 6, -5, 2]
        )
        rows = []
        for arm, mean in zip("AB", means, strict=True):
            rng.shuffle(offsets)
            rows.extend((arm, mean + delta) for delta in offsets)
    if number != 2:
        rng.shuffle(rows)
    return rows


def main() -> None:
    """Write a fresh set of ten independent packets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        parser.error("Choose an empty output directory")
    for number, question in enumerate(QUESTIONS, 1):
        folder = root / f"{number:02}"
        folder.mkdir()
        if number in EVENTS and number not in (5, 9):
            question += " " + TRIAL + " Оцените изменение в процентных пунктах."
        (folder / "task.md").write_text(f"{question}\n\n{FORMAT}\n", encoding="utf-8")
        with (folder / "data.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "group", "outcome"])
            writer.writerows((i, *row) for i, row in enumerate(observations(number), 1))


if __name__ == "__main__":
    main()
