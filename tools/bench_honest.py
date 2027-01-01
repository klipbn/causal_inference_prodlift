"""Time five sensitivity values on the EHEC 2014 event study."""

from time import perf_counter

import prodlift as lift

if __name__ == "__main__":
    raw = lift.data.load("ehec").astype({"year": int, "stfips": str})
    d = raw[(raw.year < 2016) & (raw.yexp2 != 2015)].copy()
    d["g"] = d.yexp2.where(d.yexp2 == 2014)
    effect = lift.did.twfe(lift.Panel(d, "stfips", "year", "dins", cohort="g"), event=True)
    for kind, grid in [
        ("relative", (0, 0.5, 1, 1.5, 2)),
        ("smoothness", (0, 0.01, 0.02, 0.03, 0.04)),
    ]:
        start = perf_counter()
        result = lift.did.honest(effect, kind=kind, m=grid)
        print(kind, perf_counter() - start, result.breakdown)
