"""Compare NSW trainees with CPS controls and the randomized NSW arm."""

import pandas as pd

import prodlift as lift


def compare() -> tuple[float, float, float, str]:
    """Return observed earnings contrasts in dollars and the study report."""
    nsw = lift.data.load("nsw_mixtape")
    treated = nsw[nsw.treat == 1]
    cps = lift.data.load("cps_mixtape")
    df = pd.concat([treated, cps], ignore_index=True)
    df = df.assign(age2=df.age**2, educ2=df.educ**2)
    names = ("age", "age2", "educ", "educ2", "marr", "nodegree", "black", "hisp", "re74", "re75")
    cs = lift.CrossSection(df, "re78", "treat", names)
    study = lift.Study(
        cs,
        question="How did NSW trainees fare relative to comparable CPS workers?",
        assignment="self_selected",
    )
    study.declare("obs.entropy_balance")
    effect = study.run().effect
    assert effect is not None
    mean = treated.re78.astype(float).mean()
    naive = mean - cps.re78.astype(float).mean()
    trial = mean - nsw.loc[nsw.treat == 0, "re78"].astype(float).mean()
    balanced = effect.absolute.value
    report = (
        f"NSW vs CPS, raw ${naive:,.0f}, balanced ${balanced:+,.0f}. Randomized NSW difference ${trial:+,.0f}.\n"
        f"The raw comparison mixes training with selection. Mean baseline earnings in 1975 "
        f"were ${treated.re75.mean():,.0f} for trainees and ${cps.re75.mean():,.0f} for CPS workers. "
        "Balancing observed characteristics cannot remove selection on unmeasured factors.\n\n"
        + study.report(lang="en")
    )
    return naive, balanced, trial, report


if __name__ == "__main__":
    print(compare()[-1])
