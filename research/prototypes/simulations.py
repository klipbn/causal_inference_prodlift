"""Пять ошибок, ради которых в prodlift есть отдельные методы. Каждая посчитана на симуляции с известной правдой.

Запуск (около 10 с): python -I research/prototypes/simulations.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def peeking(runs: int = 4000, n: int = 10_000, step: int = 100, planned: int = 5000, alpha: float = 0.05) -> None:
    """Эффекта нет, на результат смотрят 100 раз. Как часто его «находят»?"""
    rng = np.random.default_rng(1)
    looks = np.arange(step, n + 1, step)
    rho2 = (-2 * np.log(alpha) + np.log(-2 * np.log(alpha) + 1)) / planned
    half = np.sqrt(2 * (looks * rho2 + 1) / (looks**2 * rho2) * np.log(np.sqrt(looks * rho2 + 1) / alpha))
    hits = np.zeros(3)
    for _ in range(runs):
        x = rng.exponential(size=n) - 1
        mean = x.cumsum()[looks - 1] / looks
        sd = np.sqrt((x * x).cumsum()[looks - 1] / looks - mean**2)
        z = np.abs(mean) / sd * np.sqrt(looks)
        hits += [(z > 1.96).any(), z[-1] > 1.96, (np.abs(mean) > half * sd).any()]
    print("подглядывание: z-тест на каждом взгляде {:.1%}, один тест в конце {:.1%}, доверительная последовательность {:.1%}".format(*hits / runs))


def shared_budget(lift: float = 0.1, runs: int = 200, n: int = 3000, capped: float = 0.7) -> None:
    """Спрос в группе B выше на lift, но 70% рекламодателей упираются в бюджет. Группы делят бюджет или нет."""
    rng = np.random.default_rng(2)
    out = {"правда": [], "обычный A/B": [], "бюджетный сплит": []}
    for _ in range(runs):
        budget = rng.lognormal(3, 1, n)
        demand = budget * np.where(rng.random(n) < capped, rng.uniform(1.2, 3, n), rng.uniform(0.2, 0.8, n))
        noise = rng.lognormal(0, 0.1, (4, n))
        a, b = demand / 2 * noise[0], demand / 2 * (1 + lift) * noise[1]
        share = np.minimum(1, budget / (a + b))
        out["правда"].append(np.minimum(demand * (1 + lift) * noise[2], budget).sum() / np.minimum(demand * noise[3], budget).sum() - 1)
        out["обычный A/B"].append((b * share).sum() / (a * share).sum() - 1)
        out["бюджетный сплит"].append(np.minimum(b, budget / 2).sum() / np.minimum(a, budget / 2).sum() - 1)
    print("общий бюджет, прирост расхода:", ", ".join(f"{k} {np.mean(v):+.1%}" for k, v in out.items()))


def few_clusters(groups: int, treated: int, runs: int = 2000, draws: int = 399) -> None:
    """Эффекта нет, назначены целые кластеры. Размер 5%-ного теста: нормальный квантиль, t(G-1), wild bootstrap."""
    rng = np.random.default_rng(0)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    size = rng.integers(20, 200, groups)
    index, n = np.repeat(np.arange(groups), size), size.sum()
    d = (np.arange(groups) < treated).astype(float)
    bread = np.linalg.inv(np.array([[n, size @ d], [size @ d, size @ d]]))
    adjust = groups / (groups - 1) * (n - 1) / (n - 2)
    weights = webb[rng.integers(0, 6, (draws, groups))]
    hits = np.zeros(3)

    def t_stat(total: np.ndarray) -> np.ndarray:
        """total: суммы y по кластерам, строка на повтор."""
        beta = np.column_stack([total.sum(1), total @ d]) @ bread
        resid = total - beta[:, :1] * size - beta[:, 1:] * size * d
        meat00, meat11 = (resid**2).sum(1), (resid**2) @ d
        c0, c1 = bread[1]
        return beta[:, 1] / np.sqrt((c0**2 * meat00 + (2 * c0 * c1 + c1**2) * meat11) * adjust)

    for _ in range(runs):
        y = rng.normal(size=groups)[index] * 0.4 + rng.normal(size=n)
        total = np.bincount(index, y, groups)
        t = abs(t_stat(total[None])[0])
        boot = np.abs(t_stat(weights * (total - total.sum() / n * size)))
        hits += [t > 1.96, t > stats.t.ppf(0.975, groups - 1), (boot >= t).mean() <= 0.05]
    print("кластеров {}, затронуто {}: нормальный квантиль {:.1%}, t(G-1) {:.1%}, wild bootstrap {:.1%}".format(groups, treated, *hits / runs))


def control_selection(runs: int = 800, donors: int = 30, periods: int = 60, horizon: int = 6, window: int = 12) -> None:
    """Эффекта нет. Контроль выбирают по самой похожей истории, затем считают DiD с одним контролем."""
    rng = np.random.default_rng(3)

    def estimate(y: np.ndarray, unit: int, pre: int, pick: int | None = None) -> float:
        """t-статистика DiD. pick = None: контроль выбирается по истории, иначе задан."""
        pool = np.delete(np.arange(len(y)), unit)
        gap = y[unit, pre - window : pre] - y[pool, pre - window : pre]
        control = pool[gap.std(1).argmin()] if pick is None else pick
        d = y[unit] - y[control]
        before = d[pre - window : pre]
        return (d[pre : pre + horizon].mean() - before.mean()) / (before.std(ddof=1) * np.sqrt(1 / horizon + 1 / window))

    hits, critical = np.zeros(3), stats.t.ppf(0.975, window - 1)
    for _ in range(runs):
        common = 0.3 * rng.normal(size=(2, periods)).cumsum(1)
        noise = rng.normal(size=(donors + 1, periods))
        for t in range(1, periods):
            noise[:, t] += 0.6 * noise[:, t - 1]
        y = rng.uniform(size=(donors + 1, 2)) @ common + noise
        pre = periods - horizon
        t = abs(estimate(y, 0, pre))
        # Плацебо повторяет всю процедуру вместе с выбором контроля: каждая единица, каждое окно в истории.
        placebo = [abs(estimate(y, u, p)) for p in range(window + horizon, pre - horizon + 1, horizon) for u in range(donors + 1)]
        p_value = (1 + sum(v >= t for v in placebo)) / (1 + len(placebo))
        hits += [t > critical, abs(estimate(y, 0, pre, 1 + rng.integers(donors))) > critical, p_value <= 0.05]
    print("выбор контроля: t-тест с лучшим контролем {:.1%}, со случайным {:.1%}, плацебо всей процедуры {:.1%}".format(*hits / runs))


def immature_cohorts(runs: int = 400, n: int = 40_000, days: int = 45, horizon: int = 30, delay: float = 8.0) -> None:
    """Конверсия 10% приходит с задержкой. Сырая доля сегодня против суммы по лагам среди тех, кто дожил до лага."""
    rng = np.random.default_rng(0)
    truth = 0.1 * (1 - np.exp(-horizon / delay))
    raw, est, hit = [], [], 0
    for _ in range(runs):
        age = days - rng.integers(0, days, n)
        lag = np.floor(rng.exponential(delay, n)).astype(int)
        seen = (rng.random(n) < 0.1) & (lag < age) & (lag < horizon)
        at_risk = np.array([(age > k).sum() for k in range(horizon)])
        rate = np.bincount(lag[seen], minlength=horizon)[:horizon] / at_risk
        # Вклад пользователя: его конверсия минус ожидаемая за прожитые им лаги.
        phi = np.where(seen, 1 / at_risk[np.minimum(lag, horizon - 1)], 0) - np.r_[0, np.cumsum(rate / at_risk)][np.minimum(age, horizon)]
        raw.append(seen.mean())
        est.append(rate.sum())
        hit += abs(rate.sum() - truth) < 1.96 * np.sqrt((phi**2).sum())
    print(f"незрелые когорты: правда {truth:.2%}, сырая конверсия {np.mean(raw):.2%}, оценка по лагам {np.mean(est):.2%}, покрытие {hit / runs:.0%}")


if __name__ == "__main__":
    peeking()
    shared_budget()
    control_selection()
    immature_cohorts()
    for g, k in ((8, 4), (12, 3), (20, 10), (40, 20)):
        few_clusters(g, k)
