# First report

From the repository root, install the local package with uv and Python 3.14.
Save the Python block as `study.py` and run `uv run --no-sync python study.py`.

```sh
uv sync --locked --python 3.14 --no-default-groups
```

## Would you extend delivery?

Assume 120 per extra order across 300 cities for 26 weeks.
Launching costs 9 million in the same currency.

```python
import prodlift as lift

panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
study = lift.Study(
    panel,
    question="Did delivery increase orders?",
    assignment="staged",
    decision=lift.Decision(unit_value=120, scale=300, cost=9_000_000, horizon=26, min_effect=5),
    lang="en",
)
print(study.plan())
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
result = study.run()
study.refute()
study.report("report.html", format="html")
```

Open `report.html`. The simulated increase falls short of break-even
(about 9.62 orders per city per week). Check the interval and historical
placebos before committing funds. Keep conflicting estimates in the report.

## Use your own cities

Replace the simulation line with this block. Supply one row per city and week,
a common integer week scale and the first launch week repeated for each city
(zero for never treated). Keep untreated cities and pre-launch weeks.

```python
import pandas as pd

df = pd.read_csv("orders.csv", encoding="utf-8")
panel = lift.Panel(df, "city", "week", "orders", cohort="launch_week")
```

Replace the costs and question too. Stop after `plan()` if the comparison
is infeasible. [Review the design](choose.md) before declaring a method.
