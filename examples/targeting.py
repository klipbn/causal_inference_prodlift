"""Discount campaign with independent training, selection and policy evaluation."""

from dataclasses import replace

import numpy as np
import pandas as pd

from prodlift import CrossSection, Interval, uplift


def sample(seed: int, heterogeneous: bool) -> CrossSection:
    """Generate randomized discount offers and margin after the discount."""
    rng = np.random.default_rng(seed)
    visits = rng.integers(0, 11, 4000)
    offer = rng.integers(2, size=len(visits))
    effect = 5 + 3 * visits if heterogeneous else 20
    margin = 50 + visits + offer * effect + rng.normal(0, 10, len(visits))
    frame = pd.DataFrame({"визиты": visits, "offer": offer, "margin": margin})
    return CrossSection(frame, "margin", "offer", ("визиты",))


def money(label: str, interval: Interval, n: int) -> str:
    """Scale per-person estimates to a campaign of n people."""
    return (
        f"{label}  {n * interval.value:,.0f} ₽ "
        f"(95% ДИ [{n * interval.low:,.0f}, {n * interval.high:,.0f}] ₽)"
    )


def report(heterogeneous: bool = True) -> str:
    """Compare net gains on the same held-out customers."""
    train, validation, test = (sample(i, heterogeneous) for i in range(3))
    candidates = [uplift.learner(train, kind=k) for k in ("dr", "t")]
    model = uplift.select(validation, candidates)
    cost = 18.0
    target = uplift.policy(test, model, cost=cost, kind="tree")
    evaluation = replace(test, data=test.data.iloc[target.evaluation_rows])
    n = len(evaluation.data)
    everyone = uplift.policy(evaluation, np.full(n, cost + 1), cost=cost)
    useful = min(v.low for v in target.value.values()) > 0
    recommendation = (
        "Показывайте скидку по правилу дерева."
        if useful
        else "Не стройте таргетинг. Прогноз не доказал выгоду перед обеими простыми стратегиями."
    )
    return "\n".join(
        [
            recommendation,
            f"Визиты за месяц. Контакт стоит {cost:g} ₽. Маржа уже учитывает скидку.",
            target.summary("ru").splitlines()[1],
            f"Охват {target.share:.1%}. Расходы на контакты {target.cost:,.0f} ₽.",
            f"Чистый прирост к отказу от рассылки на {n} клиентов",
            "Никому  0 ₽ (база сравнения)",
            money("Всем", everyone.value["none"], n),
            money("Политика", target.value["none"], n),
            money("Политика минус всем", target.value["all"], n),
        ]
    )


if __name__ == "__main__":
    print("Одинаковый эффект скидки")
    print(report(False))
    print("\nЭффект зависит от числа визитов")
    print(report())
