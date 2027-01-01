"""Free shipping for baskets worth at least 50 before the offer appears."""

from pathlib import Path

import numpy as np
import pandas as pd

import prodlift as lift


def run(directory: Path) -> lift.Study:
    """Estimate the local change in checkout probability and save the audit trail."""
    rng = np.random.default_rng(9)
    basket = rng.uniform(30, 70, 6000)
    probability = 0.4 + 0.004 * (basket - 50) + 0.12 * (basket >= 50)
    frame = pd.DataFrame({"basket": basket, "checkout": rng.binomial(1, probability)})
    cs = lift.CrossSection(frame, "checkout", running="basket", cutoff=50)
    study = lift.Study(
        cs,
        question="Does free shipping change checkout near 50?",
        assignment="threshold",
        journal=directory / "threshold.jsonl",
    )
    study.declare("rdd.sharp")
    effect = study.run().effect
    assert effect is not None
    print(effect.summary())
    study.report(directory / "threshold.html", format="html")
    return study


if __name__ == "__main__":
    run(Path.cwd())
