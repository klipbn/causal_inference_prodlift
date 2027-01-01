"""Break down a synthetic CTR decline into rate and traffic mix."""

import numpy as np
import pandas as pd

from prodlift import explain
from prodlift.core.i18n import tr


def main(lang: str | None = None) -> None:
    """Express CTR in percent so contributions are percentage points."""
    before = pd.DataFrame({"device": ["mobile", "desktop"], "ctr": [2.0, 6.0], "views": [400, 600]})
    after = before.assign(ctr=[2.1, 6.1], views=[700, 300])
    report = explain.kitagawa(before, after, "device", "ctr", "views")
    components = report.table.contribution
    print(
        tr(
            "example.ctr",
            lang,
            before=np.average(before.ctr, weights=before.views),
            after=np.average(after.ctr, weights=after.views),
            total=report.total,
            mix=components["mix"],
            rate=components["rate"],
        )
    )


if __name__ == "__main__":
    main()
