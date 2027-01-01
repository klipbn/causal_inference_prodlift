"""Plan on history, run a fresh campaign and convert revenue to net proceeds."""

import numpy as np
import pandas as pd

import prodlift as pl


def main() -> None:
    rng = np.random.default_rng(42)
    base = np.linspace(50, 200, 60)

    def sample(periods: int, test: tuple[int, ...] = (), horizon: int = 0) -> pl.Panel:
        i, t = np.indices((60, periods))
        d = np.isin(i, test) & (t >= periods - horizon)
        y = base[:, None] + rng.normal(0, 10, i.shape) + 6 * d
        frame = pd.DataFrame(
            {"region": i.ravel(), "day": t.ravel(), "sales": y.ravel(), "ad": d.astype(int).ravel()}
        )
        return pl.Panel(frame, "region", "day", "sales", treated="ad")

    params = {"inference": "jackknife", "unit_weights": False, "time_weights": False}
    plan = pl.geo.design(sample(160), 20, [4, 8], candidates=10, params=params)
    print("Days, MDE, size", plan.horizon, plan.mde, plan.size)
    campaign = sample(40 + plan.horizon, plan.test, plan.horizon)
    spend = 2 * plan.cost
    result = pl.geo.lift(campaign, spend, params=params)
    print("iROAS", result.iroas)
    decision = pl.Decision(unit_value=1, scale=plan.cost, cost=spend)
    print("Median net revenue", pl.decide.money(result, decision).p50)


if __name__ == "__main__":
    main()
