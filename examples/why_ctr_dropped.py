"""Break down a synthetic CTR decline into rate and traffic mix."""

import pandas as pd

from prodlift import explain

before = pd.DataFrame({"device": ["mobile", "desktop"], "ctr": [0.02, 0.06], "views": [400, 600]})
after = before.assign(ctr=[0.021, 0.061], views=[700, 300])
report = explain.kitagawa(before, after, "device", "ctr", "views")
for language in ("en", "ru"):
    print(report.summary(language))
