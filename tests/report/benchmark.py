"""Run with .venv/bin/python tests/report/benchmark.py after caching prop99."""

from time import perf_counter

import numpy as np

import prodlift as lift

if __name__ == "__main__":
    df = lift.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    start = perf_counter()
    study = lift.Study(
        panel, question="California cigarette consumption", assignment="single_event"
    )
    study.declare("synth.sc")
    result = study.run()
    html = study.report(format="html")
    print(result.effect.method, len(html), perf_counter() - start)
