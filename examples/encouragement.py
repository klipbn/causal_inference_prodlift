"""Random invitations to training with voluntary enrollment."""

from pathlib import Path

import numpy as np
import pandas as pd

import prodlift as lift


def run(directory: Path) -> lift.Study:
    """Estimate the training contrast for compliers and save the audit trail."""
    rng = np.random.default_rng(9)
    invite = rng.binomial(1, 0.5, 3000)
    motivation = rng.random(len(invite))
    enrolled = (motivation + 0.4 * invite > 0.7).astype(int)
    score = 50 + 10 * motivation + 5 * enrolled + rng.normal(0, 3, len(invite))
    cs = lift.CrossSection(
        pd.DataFrame(
            {
                "score": score,
                "invite": invite,
                "enrolled": enrolled,
                "baseline": rng.normal(size=len(invite)),
            }
        ),
        "score",
        "enrolled",
        covariates=("baseline",),
        instruments=("invite",),
    )
    study = lift.Study(
        cs,
        question="How does training change the test score for those induced to enroll?",
        assignment="instrument",
        journal=directory / "encouragement.jsonl",
    )
    study.declare(
        "iv.tsls",
        assume_exclusion=True,
        exclusion="The invitation contains only a sign-up link. Course material is available only after enrollment.",
    )
    effect = study.run().effect
    assert effect is not None
    print(effect.summary())
    study.report(directory / "encouragement.html", format="html")
    return study


if __name__ == "__main__":
    run(Path.cwd())
