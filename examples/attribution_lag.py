"""Compare observed conversions with a closed 30-day window estimate."""

import numpy as np
import pandas as pd

from prodlift.longterm import maturity


def main() -> None:
    rng = np.random.default_rng(0)
    day = rng.integers(0, 45, 40000)
    event = day + np.floor(rng.exponential(8, len(day)))
    event[rng.random(len(day)) >= 0.1] = np.nan
    data = pd.DataFrame({"day": day, "event": event})
    result = maturity(data, exposed_at="day", converted_at="event", as_of=45, horizon=30)
    print(result.summary())
    week = result.table.tail(7).copy()
    week["adjusted"] = week.raw / week.share
    print(week)


if __name__ == "__main__":
    main()
