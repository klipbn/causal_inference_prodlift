"""Compare a live week with its eventual ten-day conversion rate."""

import numpy as np
import pandas as pd

from prodlift.core.i18n import tr
from prodlift.longterm import maturity


def main(lang: str | None = None) -> None:
    """Simulate stable delays with ten conversions per lag per daily cohort."""
    day = np.repeat(np.arange(35), 1000)
    user = np.arange(day.size) % 1000
    event = np.where(user < 100, day + user % 10, np.nan)
    # Hide future arrivals until the retrospective check.
    data = pd.DataFrame({"day": day, "event": np.where(event < 35, event, np.nan)})
    result = maturity(data, exposed_at="day", converted_at="event", as_of=35, horizon=10)
    week = result.table.tail(7)
    raw = np.average(week.raw, weights=week.exposed)
    adjusted = np.average(week.raw / week.share, weights=week.exposed)
    closed = result.table.head(7)
    print(
        tr(
            "example.week",
            lang,
            baseline=np.average(closed.raw, weights=closed.exposed),
            raw=raw,
            adjusted=adjusted,
            delta=100 * (adjusted - raw),
            final=np.isfinite(event[day >= 28]).mean(),
        )
    )


if __name__ == "__main__":
    main()
