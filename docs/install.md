# First report

[По-русски](ru/install.md)

Install prodlift in a Python 3.11 or later environment. Once installed,
the example runs offline with no optional packages.

```sh
python -m pip install prodlift
```

## Would you extend delivery?

Simulate 40 cities over 20 weeks. Half introduce delivery at different times.
The other half never launch. The simulation adds eight orders per city per
week after launch, so you can check how close the estimate comes.

Suppose a rollout to 300 more cities costs 9 million RUB. Each extra order
contributes 120 RUB. Over 26 weeks, breaking even takes
**9,000,000 ÷ (120 × 300 × 26) ≈ 9.62** extra orders per city per week.
That exceeds the team's minimum useful increase of five orders.

Save this as `study.py` and run `python study.py`.

```python
import prodlift as lift

panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
decision = lift.Decision(
    unit_value=120,
    scale=300,
    cost=9_000_000,
    horizon=26,
    min_effect=5,
)
study = lift.Study(
    panel,
    question="Did delivery increase orders?",
    assignment="staged",
    decision=decision,
    lang="en",
)
plan = study.plan()
if not plan.executable or plan.recommended != "did.att_gt":
    raise SystemExit(plan)

study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
study.run()
study.refute()
study.report("report.html", format="html")

result = study.result
estimate, low, high = result.effect.absolute
print(f"{estimate:.2f} [{low:.2f}, {high:.2f}] {result.verdict.code}")
```

## Read the result

```text
7.66 [7.15, 8.18] stop
```

The estimated gain is **7.66 orders per city per week**. The entire 95%
confidence interval is above five and below 9.62. If the same gain lasts
26 weeks in the new cities, the projected median loss is **1.83 million RUB**.

Open `report.html` to compare the primary estimate with the two alternatives.
The checks from `refute()` include a test for apparent effects before launch.
The report also flags possible reporting delays. To check whether delivery
displaced pickup orders, [add a second outcome](recipes.md).

> The [difference-in-differences estimate](methods/did.att_gt.md) assumes
> that without delivery, orders would have followed parallel trends in
> comparable cities. A clean pre-launch check cannot establish that assumption.

## Use your own cities

Replace the simulation line with this block. Supply one row per city and week,
a common integer week scale and the first launch week repeated for each city
(zero for never treated). Keep untreated cities and pre-launch weeks.
If cities launched partway through that week, add
`cohort_meaning="includes_launch"` to leave the partial week out of the effect.

```python
import pandas as pd

df = pd.read_csv("orders.csv", encoding="utf-8")
panel = lift.Panel(df, "city", "week", "orders", cohort="launch_week")
```

Replace the question, costs and decision threshold too. Run through
`plan = study.plan()` and inspect `plan.table`. If the comparison is infeasible
or the recommendation changes, [review the design](choose.md) before
declaring a method.

## Run from a local checkout

With uv installed, save `study.py` in the repository root and run these
commands there to use the checked-out code.

```sh
uv sync --locked --python 3.14 --no-default-groups
uv run --no-sync python study.py
```
