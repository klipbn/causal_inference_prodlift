<div align="center">

<img src="docs/_static/mark.svg" width="64" alt="">

# prodlift

**Did the launch work, and was it worth the money?**

Causal inference in Python for product and advertising teams

[Русский](README.ru.md) · [Documentation](https://klipbn.github.io/causal_inference_prodlift/) · [Changelog](CHANGELOG.md)

[![PyPI](https://img.shields.io/pypi/v/prodlift?color=006876)](https://pypi.org/project/prodlift/)
[![Python versions](https://img.shields.io/pypi/pyversions/prodlift?color=006876)](https://pypi.org/project/prodlift/)
[![Tests](https://github.com/klipbn/causal_inference_prodlift/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/klipbn/causal_inference_prodlift/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006876)](LICENSE)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/readme/cover-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/_static/readme/cover-en-light.svg">
  <img src="docs/_static/readme/cover-en-light.svg" width="100%" alt="After delivery launches, weekly orders per city rise from about 12 to about 20, while the estimate without delivery stays near 12. The effect is 7.66 orders with a 95% interval from 7.15 to 8.18. Breaking even takes 9.62, so the verdict is stop.">
</picture>

You tell prodlift who got a change and when. It finds the comparisons your data allow, estimates the effect with an interval, tries to break the result and works out whether the change pays for itself. Use it for A/B tests and for changes that nobody randomized: staged launches, regional campaigns, price cutoffs, features that people switch on themselves.

- 123 methods in one registry, 106 of them checked against reference results or simulations with a known effect.
- Every result says whether you may speak of a cause, a cause under stated assumptions, or only of a difference.
- Results, warnings and reports come in English and Russian.
- The core needs only NumPy, pandas and SciPy, and your data stay on your machine.

[Quick start](#quick-start) · [Choose a method](#choose) · [Examples](#examples) · [Your data](#data) · [Reading a result](#result) · [All methods](#methods) · [Extras](#extras)

## Install

```sh
python -m pip install prodlift
```

You need Python 3.11 or later.

<a id="quick-start"></a>

## Quick start

Delivery came to 20 of 40 cities, in different weeks. Did orders grow enough to launch it in 300 more? The table has one row per city and week. `launch` is the first week with delivery. Cities that never got it have `inf` there, and an empty cell or 0 works too. `size` was measured before the launch.

| city | week | orders | launch | size |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 9.6 | inf | -1.04 |
| 2 | 12 | 12.6 | 13 | 0.75 |
| 2 | 13 | 19.8 | 13 | 0.75 |

The numbers are simulated with a true effect of 8 orders, so you can run this offline and see how close the estimate gets.

```python
import prodlift as lift

df = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data.data
df = df[["unit", "t", "y", "g", "x"]]
df.columns = ["city", "week", "orders", "launch", "size"]

panel = lift.Panel(df, "city", "week", "orders", cohort="launch", covariates=("size",))
study = lift.Study(
    panel,
    question="Should delivery come to 300 more cities?",
    assignment="staged",
    decision=lift.Decision(unit_value=120, scale=300, horizon=26, cost=9_000_000),
)
study.plan()
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
study.run()
study.refute()
study.report("report.html")

effect = study.result.effect.absolute
print(f"{effect.value:.2f} [{effect.low:.2f}, {effect.high:.2f}]", study.result.verdict.code)
```

```text
7.66 [7.15, 8.18] stop
```

Delivery added **7.66 orders per city per week**, with a 95% interval from 7.15 to 8.18. An order brings 120 and the launch costs 9 million, so breaking even within 26 weeks takes 9.62 orders. The whole interval is below that, and the verdict is `stop`. The full report is in `report.html`.

| Step | What it does |
| --- | --- |
| `Panel` | Names the columns and checks the table: duplicates, gaps, launch dates |
| `Study` | Records the question, how cities got the launch and what an order is worth |
| `plan()` | Shows which methods fit these data and why the others do not |
| `declare()` | Fixes the main method and two alternatives before you see any result |
| `run()` | Estimates the effect, runs the checks and turns the effect into money |
| `refute()` | Looks for effects where there can be none: an earlier date, a random predictor, one city fewer |
| `report()` | Saves HTML, Markdown or JSON, depending on the file name |

You can also call any method directly, without a study. The examples below do that.

<a id="choose"></a>

## Choose a method

Find the picture that looks like your data. Each one leads to an example.

<table>
<tr>
<td width="33%" valign="top"><a href="#ab"><img src="docs/_static/readme/ab.svg" alt="Two overlapping bell curves, one shifted to the right"></a><br><b>A/B test</b><br>Users were split at random<br><a href="#ab"><code>experiment.mean</code></a> <a href="#ab"><code>experiment.cuped</code></a></td>
<td width="33%" valign="top"><a href="#staged"><img src="docs/_static/readme/staged.svg" alt="Rows that change color one after another, two never change"></a><br><b>Staged launch</b><br>Cities or stores launched on different dates<br><a href="#staged"><code>did.att_gt</code></a> <a href="#staged"><code>did.honest</code></a></td>
<td width="33%" valign="top"><a href="#region"><img src="docs/_static/readme/region.svg" alt="One line jumps away from several similar lines"></a><br><b>One region</b><br>One place changed, similar places did not<br><a href="#region"><code>synth.sdid</code></a> <a href="#region"><code>synth.sc</code></a></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="#geo"><img src="docs/_static/readme/geo.svg" alt="A map of tiles with six of them highlighted"></a><br><b>Regional campaign</b><br>You choose where the ads will run<br><a href="#geo"><code>geo.design</code></a> <a href="#geo"><code>geo.lift</code></a></td>
<td width="33%" valign="top"><a href="#switchback"><img src="docs/_static/readme/switchback.svg" alt="A line that rises in highlighted blocks and falls between them"></a><br><b>On and off</b><br>One market, a schedule switches the change<br><a href="#switchback"><code>switchback.design</code></a> <a href="#switchback"><code>switchback.effect</code></a></td>
<td width="33%" valign="top"><a href="#series"><img src="docs/_static/readme/series.svg" alt="One line rises above its own dashed forecast"></a><br><b>One time series</b><br>Everyone got the change on the same day<br><a href="#series"><code>series.its</code></a> <a href="#series"><code>series.structural</code></a></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="#cutoff"><img src="docs/_static/readme/cutoff.svg" alt="Points that jump up to the right of a dashed cutoff"></a><br><b>A cutoff</b><br>Free delivery from 50, a loan from a score of 600<br><a href="#cutoff"><code>rdd.sharp</code></a> <a href="#cutoff"><code>rdd.density</code></a></td>
<td width="33%" valign="top"><a href="#invitation"><img src="docs/_static/readme/invitation.svg" alt="More people join in the row that received a letter"></a><br><b>A random invitation</b><br>The invitation was random, joining was not<br><a href="#invitation"><code>iv.tsls</code></a> <a href="#invitation"><code>iv.effective_f</code></a></td>
<td width="33%" valign="top"><a href="#choice"><img src="docs/_static/readme/choice.svg" alt="Two clouds of points that overlap only in part"></a><br><b>People chose</b><br>Users switched the feature on themselves<br><a href="#choice"><code>obs.aipw</code></a> <a href="#choice"><code>sens.tipping_point</code></a></td>
</tr>
</table>

There are also examples for [sample size](#sample-size), [sales that moved between products](#cannibalization), [late conversions](#late), [targeting](#targeting), [a metric that fell](#mix) and [tables too large for memory](#sql). The [selection guide](docs/choose.md) walks through the choice in words.

<a id="examples"></a>

## Examples

You can paste any example and run it: the data are simulated, so you can compare the result with the true effect. The one about California uses public data. The number after ± is the standard error. A 95% interval reaches about two of them each way.

<a id="ab"></a>
<details open>
<summary><b>A/B test.</b> Did the new checkout bring more orders?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(1)
n = 6000
df = pd.DataFrame({"variant": rng.choice(["old", "new"], n), "orders_before": rng.gamma(2, 2, n)})
df["orders"] = df.orders_before + rng.normal(0, 2, n) + 0.3 * (df.variant == "new")

orders = lift.Mean("orders", column="orders", covariates=("orders_before",))
trial = lift.Trial(df, variant="variant", control="old", metrics=(orders,))
print("Group sizes:", lift.design.srm(trial).status)
print(lift.experiment.mean(trial, metric="orders").summary())
print(lift.experiment.cuped(trial, metric="orders").summary())
```

```text
Group sizes: pass
orders. The launch changed the outcome by 0.237 ± 0.090
orders. The launch changed the outcome by 0.269 ± 0.051
```

The true effect is 0.3. `cuped` also uses orders from before the test, which almost halves the error. If one user has several rows, pass `unit="user_id"`. For CTR or average order value, use `lift.Ratio` with `experiment.ratio`.

</details>

<a id="staged"></a>
<details>
<summary><b>Staged launch.</b> How did the effect of delivery change week by week?</summary>

```python
import prodlift as lift

df = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data.data
df = df[["unit", "t", "y", "g", "x"]]
df.columns = ["city", "week", "orders", "launch", "size"]
panel = lift.Panel(df, "city", "week", "orders", cohort="launch", covariates=("size",))

effect = lift.did.att_gt(panel, aggregate="event", base="universal", balance_horizon=4)
print(effect.summary())
weeks = effect.tables["event"].query("-3 <= event <= 4")
print(weeks[["event", "att", "low", "high"]].round(1).to_string(index=False))
print(lift.did.honest(effect).summary())
```

```text
orders. Under the assumptions, the launch changed the outcome by 7.61 ± 0.26
 event  att  low  high
    -3 -0.5 -1.2   0.1
    -2  0.1 -0.7   0.8
    -1  0.0  0.0   0.0
     0  7.8  7.2   8.3
     1  7.6  6.8   8.4
     2  7.8  7.1   8.5
     3  7.6  7.0   8.3
     4  7.3  6.5   8.1
No interval on the tested grid includes zero.
```

`event` counts weeks since launch. Before the launch the differences stay near zero, as they should. `did.honest` then asks how far the trends may drift apart before the conclusion changes.

</details>

<a id="region"></a>
<details>
<summary><b>One region.</b> Did a tobacco tax in California reduce cigarette sales?</summary>

The data cover California and 38 other states from 1970 to 2000. The first run downloads a public file and checks its SHA-256. Proposition 99 passed in late 1988, so 1989 is its first full year.

```python
import prodlift as lift

df = lift.data.load("prop99")
df["start"] = (df.State == "California").astype(int) * 1989
panel = lift.Panel(df, "State", "Year", "PacksPerCapita", cohort="start")
study = lift.Study(panel, question="California Proposition 99", assignment="single_event")
study.plan()
study.declare("synth.sdid")
result = study.run()
study.refute()
study.report("report.html", format="html")
```

The estimate is **15.6 fewer packs per person per year**, with a 95% interval from −47.4 to +16.2. The interval includes zero, so these data alone do not settle the question. Synthetic difference in differences compares California with a weighted mix of other states and assumes that their trends would have stayed parallel.

</details>

<a id="geo"></a>
<details>
<summary><b>Regional campaign.</b> Where should the ads run, and did they pay off?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(1)


def sales(days, test=(), campaign=0):
    """Daily sales in 30 regions. The campaign adds 12 a day in each test region."""
    region, day = np.indices((30, days))
    ads = np.isin(region, test) & (day >= days - campaign)
    amount = np.linspace(50, 200, 30)[region] + rng.normal(0, 10, region.shape) + 12 * ads
    table = {"region": region, "day": day, "sales": amount, "ads": ads.astype(int)}
    return pd.DataFrame({name: values.ravel() for name, values in table.items()})


history = lift.Panel(sales(60), "region", "day", "sales", treated="ads")
plan = lift.geo.design(history, n_test=6, horizon=14, candidates=20)
print("Test regions:", *plan.test)
print(f"Lift you can notice: {plan.mde:.0%}")

campaign = lift.Panel(sales(74, plan.test, 14), "region", "day", "sales", treated="ads")
effect = lift.geo.lift(campaign, spend=500)
print(effect.summary())
value, low, high = effect.iroas
print(f"Return per unit of spend: {value:.1f} [{low:.1f}, {high:.1f}]")
```

```text
Test regions: 13 16 18 21 22 27
Lift you can notice: 3%
sales. Under the assumptions, the launch changed the outcome by 10.5 ± 1.8
Spatial placebo. Minimum p-value 0.0049751
Return per unit of spend: 1.8 [1.2, 2.4]
```

`geo.design` replays past weeks to find regions whose sales the others predict well. The true return here is 2.0.

</details>

<a id="switchback"></a>
<details>
<summary><b>On and off.</b> Does a delivery discount bring orders if everyone shares one market?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

# Four cities, four weeks by the hour. A discount can still act one hour after it ends.
plan = lift.switchback.design(periods=28 * 24, clusters=4, carryover=1)

rng = np.random.default_rng(1)
city, hour = np.indices(plan.schedule.shape)
on = plan.schedule.astype(int)
orders = 100 + 20 * np.sin(hour * np.pi / 12) + 6 * on + rng.normal(0, 5, on.shape)
table = {"city": city, "hour": hour, "discount": on, "orders": orders}
df = pd.DataFrame({name: values.ravel() for name, values in table.items()})

panel = lift.Panel(df, "city", "hour", "orders", treated="discount")
effect = lift.switchback.effect(panel, carryover=1, starts=plan.starts, assignment=plan.assignment)
print(effect.summary())
```

```text
orders. The launch changed the outcome by 6.85 ± 0.56
```

Splitting users would not work here: if half of them order more, couriers are late for the other half. `plan.schedule` says when to switch the discount on in each city. The true effect is 6.

</details>

<a id="series"></a>
<details>
<summary><b>One time series.</b> Orders rose after a redesign. Is that more than the trend?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(4)
week = np.arange(104)
orders = 500 + 2 * week + 40 * (week >= 78) + rng.normal(0, 15, 104)
df = pd.DataFrame({"week": week, "orders": orders})

series = lift.Series(df, time="week", outcome="orders", start=78)
print(lift.series.its(series).summary())
```

```text
orders. Difference from forecast 35.7 ± 5.2
Student test with the larger of HAC errors at lag 4 and first-order autocorrelated errors.
```

The true shift is 40. With no comparison group, the library speaks of a difference from the forecast and leaves the cause open. Anything else that happened in week 78 would look the same.

</details>

<a id="cutoff"></a>
<details>
<summary><b>A cutoff.</b> Does free delivery from 50 make people pay for the basket?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(1)
basket = rng.uniform(20, 80, 20_000)
paid = rng.random(20_000) < 0.4 + 0.004 * (basket - 50) + 0.12 * (basket >= 50)
df = pd.DataFrame({"basket": basket, "paid": paid.astype(int)})

data = lift.CrossSection(df, "paid", running="basket", cutoff=50)
print("No crowding at the cutoff:", lift.rdd.density(data).status)
print(lift.rdd.sharp(data).summary())
```

```text
No crowding at the cutoff: pass
paid. Under the assumptions, the launch changed the outcome by 0.140 ± 0.036
```

Baskets of 49 and 51 are alike in everything except delivery, so a jump at 50 is its effect. The true jump is 0.12. If shoppers add items to reach 50, `rdd.density` warns you.

</details>

<a id="invitation"></a>
<details>
<summary><b>A random invitation.</b> Does a course help, or do motivated people join it?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(9)
invited = rng.integers(0, 2, 4000)
motivation = rng.random(4000)
joined = (motivation + 0.4 * invited > 0.7).astype(int)
score = 50 + 10 * motivation + 5 * joined + rng.normal(0, 3, 4000)
df = pd.DataFrame({"invited": invited, "joined": joined, "score": score})
print("Joined minus not joined:", round(df.groupby("joined").score.mean().diff()[1], 1))

data = lift.CrossSection(df, "score", "joined", instruments=("invited",))
reason = "The letter only contains a link to sign up"
print(lift.iv.tsls(data, assume_exclusion=True, exclusion=reason).summary())
```

```text
Joined minus not joined: 9.1
score. Under the assumptions, the launch changed the outcome by 4.65 ± 0.34 · Anderson-Rubin HC1 95% [3.94741, 5.28911]
Effective F = 705.00 ≥ 23.109.
The user assumes the instrument has no direct effect on the outcome. These data cannot verify that assumption. The letter only contains a link to sign up
```

The true effect is 5. A plain comparison almost doubles it, because motivated people both join and score higher. The random invitation removes that. You have to explain why it could not affect the score in any other way, and the explanation goes into the result.

</details>

<a id="choice"></a>
<details>
<summary><b>People chose.</b> Do users with the feature spend more because of it?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(5)
n = 5000
activity = rng.gamma(2, 2, n)
feature = (rng.random(n) < 1 / (1 + np.exp(2 - 0.5 * activity))).astype(int)
spend = 100 + 20 * activity + 15 * feature + rng.normal(0, 30, n)
df = pd.DataFrame({"activity": activity, "feature": feature, "spend": spend})
print("With minus without:", round(df.groupby("feature").spend.mean().diff()[1], 1))

data = lift.CrossSection(df, "spend", "feature", covariates=("activity",))
effect = lift.obs.aipw(data)
print(effect.summary())
print("Bias that would cancel it:", round(lift.sens.tipping_point(effect).shift, 1))
```

```text
With minus without: 70.0
spend. Causality is unproven. Group difference 15.6 ± 1.3
Bias that would cancel it: 15.6
```

Active users switch the feature on more often and spend more anyway. After adjusting for activity, the estimate is close to the true 15. Something you did not measure could still explain it, so the result keeps the word "unproven".

</details>

<a id="sample-size"></a>
<details>
<summary><b>Sample size.</b> How many users does the test need?</summary>

```python
import prodlift as lift

# Conversion is 5%. A change of half a percentage point would matter.
sd = (0.05 * 0.95) ** 0.5
print("Users per group:", round(lift.design.sample_size(sd, effect=0.005)))
print("With CUPED:", round(lift.design.sample_size(sd, effect=0.005, r2=0.3)))
print(f"Effect you can notice with 50,000 per group: {lift.design.mde(sd, n=50_000):.4f}")
```

```text
Users per group: 29826
With CUPED: 20878
Effect you can notice with 50,000 per group: 0.0039
```

The defaults are 80% power and a 5% false alarm rate. `r2` is the share of variance that data from before the test explain.

</details>

<a id="cannibalization"></a>
<details>
<summary><b>Sales that moved.</b> Did delivery grow at the expense of pickup?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(6)
variant = np.arange(8000) % 2
delivery = rng.poisson(1 + 0.25 * variant)
pickup = rng.poisson(2 - 0.18 * variant)
df = pd.DataFrame({"variant": variant, "delivery": delivery, "pickup": pickup})

metrics = (lift.Mean("delivery", "delivery"), lift.Mean("pickup", "pickup"))
trial = lift.Trial(df, "variant", 0, metrics)
print(lift.experiment.cannibalization(trial, own="delivery", siblings=["pickup"]).summary())
```

```text
delivery. The launch changed the outcome by 0.242 ± 0.023
pickup. The launch changed the outcome by -0.161 ± 0.031
total. The launch changed the outcome by 0.081 ± 0.039
```

Delivery gained 0.24 orders per user, but two thirds of them came from pickup. The last line is the net change.

</details>

<a id="late"></a>
<details>
<summary><b>Late conversions.</b> Did conversion fall this week, or are orders still coming in?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

# 1,000 clicks a day. 100 of them turn into orders, evenly over the next ten days.
click_day = np.repeat(np.arange(35), 1000)
user = np.arange(35_000) % 1000
order_day = np.where(user < 100, click_day + user % 10, np.nan)
order_day[order_day >= 35] = np.nan
df = pd.DataFrame({"click_day": click_day, "order_day": order_day})

result = lift.longterm.maturity(
    df, exposed_at="click_day", converted_at="order_day", as_of=35, horizon=10
)
print(result.table[["raw", "share"]].tail(4))
print(result.summary())
```

```text
         raw  share
cohort             
31      0.04    0.4
32      0.03    0.3
33      0.02    0.2
34      0.01    0.1
Horizon estimate 0.1 (95% CI 0.096608 to 0.10339)
```

`raw` is the conversion you see today, and it seems to fall. `share` is the part of the final result that has arrived so far: after one day it is only 10%. Once orders have had their ten days, conversion is still 10%.

</details>

<a id="targeting"></a>
<details>
<summary><b>Targeting.</b> Who should get the offer?</summary>

```python
import numpy as np
import pandas as pd
import prodlift as lift

rng = np.random.default_rng(0)
visits = rng.integers(0, 11, 6000)
offer = rng.integers(0, 2, 6000)
margin = 50 + visits + offer * 6 * (visits - 4) + rng.normal(0, 10, 6000)
df = pd.DataFrame({"visits": visits, "offer": offer, "margin": margin})

train, test = (
    lift.CrossSection(half.reset_index(drop=True), "margin", "offer", covariates=("visits",))
    for half in (df[:3000], df[3000:])
)
model = lift.uplift.learner(train)
print(lift.uplift.policy(test, model, cost=5).summary())
```

```text
Targeting outperforms treating everyone.
Show when effect × 1.0 exceeds 5.
Share 52.9%, total cost 7930.
Gain per person vs none 8.64 (95% CI [7.983, 9.296]).
Gain per person vs all 8.023 (95% CI [7.411, 8.635]).
```

The offer helps frequent visitors and annoys the rest. The model learns this on one half of the users, and the gain is measured on the other half.

</details>

<a id="mix"></a>
<details>
<summary><b>A metric fell.</b> Did ads get worse, or did the audience change?</summary>

```python
import pandas as pd
import prodlift as lift

before = pd.DataFrame({"device": ["mobile", "desktop"], "ctr": [2.0, 6.0], "views": [400, 600]})
after = pd.DataFrame({"device": ["mobile", "desktop"], "ctr": [2.1, 6.1], "views": [700, 300]})
parts = lift.explain.kitagawa(before, after, by="device", rate="ctr", weight="views")
print(parts.summary())
```

```text
Observed change -1.1
Rate +0.1
Mix -1.2
```

CTR fell by 1.1 points although it grew on both devices. Views moved to mobile, where CTR is lower.

</details>

<a id="sql"></a>
<details>
<summary><b>Large tables.</b> How do I analyze a test without loading the rows?</summary>

The example needs DuckDB: `python -m pip install duckdb`.

```python
import duckdb
import prodlift as lift

db = duckdb.connect()
db.execute("""
    CREATE VIEW events AS
    SELECT i // 2 AS user_id, user_id % 2 AS variant, i % 10 + variant AS revenue
    FROM range(2000000) AS t(i)
""")
query = lift.sql.moments(
    "events", unit="user_id", variant="variant", metrics=["revenue"], dialect="duckdb"
)
moments = db.sql(query).df()
print(len(moments), "rows instead of 2,000,000")

data = lift.Aggregates.from_table(moments, "variant", ["revenue"])
trial = lift.Trial(data, "variant", 0, (lift.Mean("revenue", "revenue"),))
print(lift.experiment.mean(trial, metric="revenue").summary())
```

```text
2 rows instead of 2,000,000
revenue. The launch changed the outcome by 2.000 ± 0.011
```

The database does the summing and returns one row per group, which is enough for means, ratios and CUPED. The library only writes the query. You run it with your own client.

</details>

<a id="data"></a>

## Your data

Pick the container by what one row means, and name the columns.

| One row is | Container | Example |
| --- | --- | --- |
| a user in a test | `Trial` | `lift.Trial(df, "variant", "old", (lift.Mean("orders", "orders"),))` |
| a city in a week | `Panel` | `lift.Panel(df, "city", "week", "orders", cohort="launch")` |
| a user, measured once | `CrossSection` | `lift.CrossSection(df, "spend", "feature", covariates=("activity",))` |
| a week | `Series` | `lift.Series(df, "week", "orders", start=78)` |

- pandas, Polars, PyArrow and DuckDB tables all work.
- Duplicate keys, missing values and impossible dates raise an error that names the column.
- In a `Panel`, `cohort` is the first full period with the change. If the launch happened halfway through a week, add `cohort_meaning="includes_launch"`. If the change is switched on and off, pass a 0/1 column as `treated`.

<a id="result"></a>

## Reading a result

Every estimator returns an `Effect`.

| Field | In the quick start |
| --- | --- |
| `effect.absolute` | 7.66 [7.15, 8.18] orders per city per week |
| `effect.relative` | 0.63 [0.56, 0.72], a gain of 63% |
| `effect.observed`, `effect.counterfactual` | 19.7 orders with delivery, 12.1 expected without it |
| `effect.claim` | `causal_if`, see below |
| `effect.checks` | Every check with its status and an explanation |
| `effect.tables` | Details, such as the effect by week or the weights of the donors |
| `effect.summary("ru")` | One sentence in the language you ask for |

`claim` tells you which words the design allows.

| `claim` | When | What you may say |
| --- | --- | --- |
| `causal` | The change was assigned at random | "The new checkout added 0.27 orders" |
| `causal_if` | The comparison rests on an assumption | "If the cities had kept the same trend, delivery added 7.7 orders" |
| `association` | People chose for themselves | "Users with the feature spend 16 more at the same activity" |
| `forecast` | There is nothing to compare with | "Orders are 36 above the forecast" |
| `accounting` | A metric was split into parts | "The audience mix explains 1.2 points of the fall" |

With a `Decision`, a study also gives a verdict.

| `verdict.code` | When |
| --- | --- |
| `ship` | The chance of a profit is at least 90%, and the effect is more likely than not to reach `min_effect`. If you set `max_loss`, a bad outcome also stays within it |
| `stop` | The chance of a profit is 10% or less |
| `more_data` | Anything in between. Where possible, you also get the sample size that would settle it |
| `no_claim` | The design does not support a causal conclusion |

<a id="methods"></a>

## All methods

Open a group to see what each method is for. The names lead to pages with assumptions, formulas, an example and sources.

Every method is a function: `did.att_gt` is called as `lift.did.att_gt(panel)`. The tables list the arguments a call cannot do without. `trial`, `panel`, `cs` and `series` are the containers from [Your data](#data), and `effect` is the result of another method. `lift.methods()` returns the whole registry as a table.

<!-- methods -->

<details>
<summary><b>Plan an experiment and check it</b><br>design: sample_size, mde, srm, aa, backtest</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`design.sample_size`](https://klipbn.github.io/causal_inference_prodlift/methods/design.sample_size.html) | How many control units you need to notice an effect of a given size | `metric, effect` | validated |
| [`design.mde`](https://klipbn.github.io/causal_inference_prodlift/methods/design.mde.html) | The smallest effect you can notice with the traffic you have | `metric, n` | validated |
| [`design.srm`](https://klipbn.github.io/causal_inference_prodlift/methods/design.srm.html) | Did the groups come out in the planned proportion? A mismatch usually means broken assignment or lost rows | `trial` | certified |
| [`design.aa`](https://klipbn.github.io/causal_inference_prodlift/methods/design.aa.html) | Are the standard errors right? Splits past data at random many times, where the true effect is zero | `trial` | validated |
| [`design.backtest`](https://klipbn.github.io/causal_inference_prodlift/methods/design.backtest.html) | How a method behaves on your own history before the launch: false alarms, bias and power | `panel, method, horizon` | validated |

</details>

<details>
<summary><b>A/B tests</b><br>experiment: mean, ratio, quantile, cuped, cupac, stratified, cluster, sequential, cace, interaction, holdout, cannibalization, budget_split, shrinkage</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`experiment.mean`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.mean.html) | Difference in average orders, revenue or conversion | `trial, metric` | certified |
| [`experiment.ratio`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.ratio.html) | Difference in a ratio of sums, such as CTR or average order value, when one user has many views or orders | `trial, metric` | certified |
| [`experiment.quantile`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.quantile.html) | Difference in a median or another quantile, such as the 95th percentile of load time | `trial, metric` | validated |
| [`experiment.cuped`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cuped.html) | The same difference with a narrower interval, thanks to the metric measured before the test | `trial, metric` | certified |
| [`experiment.cupac`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cupac.html) | Like CUPED, with a prediction built from several features known before the test | `trial, metric, features` | validated |
| [`experiment.stratified`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.stratified.html) | Compares users inside countries, platforms or other strata and combines the results with common weights | `trial, metric` | validated |
| [`experiment.cluster`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cluster.html) | Whole cities, stores or teams were assigned at random | `trial, metric` | certified |
| [`experiment.sequential`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.sequential.html) | You look at the test every day and want to stop as soon as the result is clear | `trial, metric` | validated |
| [`experiment.cace`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cace.html) | Only some assigned users saw the change. Gives the effect on those who saw it because they were assigned | `trial, metric` | certified |
| [`experiment.interaction`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.interaction.html) | Two tests ran at once. Does one change the effect of the other? | `trial, metric, other` | validated |
| [`experiment.holdout`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.holdout.html) | What all launches of a period gave together, against users who got none of them | `trial, metric` | validated |
| [`experiment.cannibalization`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.cannibalization.html) | Did a product grow at the expense of its neighbors? Gives an interval for the net change | `trial, own, siblings` | validated |
| [`experiment.budget_split`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.budget_split.html) | Groups share an advertising budget, so each advertiser's limit is split between them | `trial, metric` | validated |
| [`experiment.shrinkage`](https://klipbn.github.io/causal_inference_prodlift/methods/experiment.shrinkage.html) | Many launches at once. Pulls noisy estimates towards the average, so the best one is overstated less | `effects` | validated |

</details>

<details>
<summary><b>Staged rollouts: difference in differences</b><br>did: att_gt, imputation, etwfe, interaction_weighted, stacked, lp, switchers, staggered_random, triple, continuous, twfe, two_by_two, bacon, honest, pretrend_power</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`did.att_gt`](https://klipbn.github.io/causal_inference_prodlift/methods/did.att_gt.html) | Launch dates differ and some units have not launched yet. Start here | `panel` | certified |
| [`did.imputation`](https://klipbn.github.io/causal_inference_prodlift/methods/did.imputation.html) | Predicts each outcome without the launch from untouched rows and averages the gaps. A good second opinion | `panel` | certified |
| [`did.etwfe`](https://klipbn.github.io/causal_inference_prodlift/methods/did.etwfe.html) | One regression with a separate effect for every cohort and date. Also fits counts and yes/no outcomes | `panel` | certified |
| [`did.interaction_weighted`](https://klipbn.github.io/causal_inference_prodlift/methods/did.interaction_weighted.html) | Effect by week since launch that stays correct when cohorts react differently. Needs units that never launched | `panel` | certified |
| [`did.stacked`](https://klipbn.github.io/causal_inference_prodlift/methods/did.stacked.html) | Gives each cohort its own window with clean controls, then combines the windows | `panel` | certified |
| [`did.lp`](https://klipbn.github.io/causal_inference_prodlift/methods/did.lp.html) | Effect one, two and more periods after launch, each from its own regression on clean controls | `panel` | validated |
| [`did.switchers`](https://klipbn.github.io/causal_inference_prodlift/methods/did.switchers.html) | The feature is switched on and off. Gives the effect of the first switch | `panel` | validated |
| [`did.staggered_random`](https://klipbn.github.io/causal_inference_prodlift/methods/did.staggered_random.html) | Launch dates were drawn at random, which makes the interval narrower | `panel` | validated |
| [`did.triple`](https://klipbn.github.io/causal_inference_prodlift/methods/did.triple.html) | Only some units in a launched group were eligible. The rest show what changed anyway | `panel, eligible` | validated |
| [`did.continuous`](https://klipbn.github.io/causal_inference_prodlift/methods/did.continuous.html) | One launch date, different doses, such as ad spend per city | `panel, dose` | experimental |
| [`did.twfe`](https://klipbn.github.io/causal_inference_prodlift/methods/did.twfe.html) | The classic regression with unit and period effects. Correct when the effect is the same for everyone | `panel` | certified |
| [`did.two_by_two`](https://klipbn.github.io/causal_inference_prodlift/methods/did.two_by_two.html) | Two groups, one period before and one after | `panel` | certified |
| [`did.bacon`](https://klipbn.github.io/causal_inference_prodlift/methods/did.bacon.html) | Which comparisons make up a did.twfe estimate and which of them mislead | `panel` | certified |
| [`did.honest`](https://klipbn.github.io/causal_inference_prodlift/methods/did.honest.html) | How far the trends may diverge before the conclusion changes | `effect` | certified |
| [`did.pretrend_power`](https://klipbn.github.io/causal_inference_prodlift/methods/did.pretrend_power.html) | Could the check before launch have caught a divergence that matters? | `effect` | validated |

</details>

<details>
<summary><b>One or a few regions: synthetic control</b><br>synth: sdid, sc, augmented, penalized, forward, robust, factor, matrix_completion, staggered, multi_outcome, trop</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`synth.sdid`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.sdid.html) | One or several regions. Allows a constant gap with the control. Start here | `panel` | certified |
| [`synth.sc`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.sc.html) | One region. A weighted mix of other regions repeats its history | `panel` | certified |
| [`synth.augmented`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.augmented.html) | The mix repeats the history poorly. A ridge regression corrects what is left | `panel` | validated |
| [`synth.penalized`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.penalized.html) | Prefers donors that resemble the region itself over distant ones that only average out | `panel` | validated |
| [`synth.forward`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.forward.html) | The history is short. Picks donors one by one and averages them | `panel` | validated |
| [`synth.robust`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.robust.html) | Donors are noisy or have gaps in their data. Removes the noise first | `panel` | validated |
| [`synth.factor`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.factor.html) | Regions react to shared events, such as a season, with different strength | `panel` | validated |
| [`synth.matrix_completion`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.matrix_completion.html) | Fills in the outcomes without the launch from the pattern of the whole table | `panel` | validated |
| [`synth.staggered`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.staggered.html) | Regions launched on different dates. Blends separate and shared weights | `panel` | validated |
| [`synth.multi_outcome`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.multi_outcome.html) | Several metrics of one region with a single set of weights | `panels` | validated |
| [`synth.trop`](https://klipbn.github.io/causal_inference_prodlift/methods/synth.trop.html) | Combines weights by time, weights by similarity and hidden common factors | `panel` | experimental |

</details>

<details>
<summary><b>Geo experiments and return on ad spend</b><br>geo: design, lift, tbr, trimmed_match</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`geo.design`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.design.html) | Which regions to take, for how long, and what lift you will be able to notice | `panel, n_test, horizon` | validated |
| [`geo.lift`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.lift.html) | Extra revenue from a regional campaign and the return on each unit of spend (iROAS) | `panel` | validated |
| [`geo.tbr`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.tbr.html) | Predicts the total of the test regions from the total of the control regions | `panel` | validated |
| [`geo.trimmed_match`](https://klipbn.github.io/causal_inference_prodlift/methods/geo.trimmed_match.html) | Randomized pairs of regions, some with outliers. Drops the most extreme pairs | `pairs, response, spend` | validated |

</details>

<details>
<summary><b>Switching one market on and off</b><br>switchback: design, effect, randomization_test</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`switchback.design`](https://klipbn.github.io/causal_inference_prodlift/methods/switchback.design.html) | A schedule of on and off blocks and the effect it can detect | `periods, clusters, carryover` | validated |
| [`switchback.effect`](https://klipbn.github.io/causal_inference_prodlift/methods/switchback.effect.html) | Always on against always off, allowing for what carries over from the previous block | `panel` | validated |
| [`switchback.randomization_test`](https://klipbn.github.io/causal_inference_prodlift/methods/switchback.randomization_test.html) | Is there any effect at all, any carryover or any reaction ahead of time? | `panel, design` | experimental |

</details>

<details>
<summary><b>Only a time series</b><br>series: its, structural, counterfactual</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`series.its`](https://klipbn.github.io/causal_inference_prodlift/methods/series.its.html) | The trend before launch was steady and linear. Gives the change in level and slope | `series` | certified |
| [`series.structural`](https://klipbn.github.io/causal_inference_prodlift/methods/series.structural.html) | The level and the season drift. Forecasts with predictors that the launch did not touch | `series` | certified |
| [`series.counterfactual`](https://klipbn.github.io/causal_inference_prodlift/methods/series.counterfactual.html) | Uses your own forecasting model and corrects it by its past errors | `series, model` | validated |

</details>

<details>
<summary><b>A cutoff decides who gets the change</b><br>rdd: sharp, fuzzy, kink, local_randomization, density, placebo_cutoffs</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`rdd.sharp`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.sharp.html) | Everyone past the cutoff gets the change. Gives the effect next to the cutoff | `cs` | certified |
| [`rdd.fuzzy`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.fuzzy.html) | Crossing the cutoff only raises the chance of getting the change | `cs` | validated |
| [`rdd.kink`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.kink.html) | The slope of a rule changes at the cutoff, such as a subsidy rate | `cs` | experimental |
| [`rdd.local_randomization`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.local_randomization.html) | There are few rows near the cutoff. Treats a narrow window as an experiment | `cs` | validated |
| [`rdd.density`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.density.html) | Did people adjust their score to get past the cutoff? | `cs` | certified |
| [`rdd.placebo_cutoffs`](https://klipbn.github.io/causal_inference_prodlift/methods/rdd.placebo_cutoffs.html) | Are there jumps at false cutoffs, or in features that should not change? | `cs` | validated |

</details>

<details>
<summary><b>A random push: instrumental variables</b><br>iv: tsls, liml, dml_pliv, dml_iivm, anderson_rubin, effective_f, shift_share</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`iv.tsls`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.tsls.html) | A random invitation changes who takes part. Gives the effect on those who responded to it | `cs` | certified |
| [`iv.liml`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.liml.html) | The same with several instruments. Less biased when they are weak | `cs` | certified |
| [`iv.dml_pliv`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.dml_pliv.html) | Many features to adjust for, one effect for everyone | `cs` | validated |
| [`iv.dml_iivm`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.dml_iivm.html) | Many features, a yes/no push and yes/no uptake, effects that vary | `cs` | validated |
| [`iv.anderson_rubin`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.anderson_rubin.html) | An interval that stays correct even when the instrument is weak | `cs` | certified |
| [`iv.effective_f`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.effective_f.html) | Is the instrument strong enough to rely on? | `cs` | certified |
| [`iv.shift_share`](https://klipbn.github.io/causal_inference_prodlift/methods/iv.shift_share.html) | Shared shocks reach regions through their industry or product shares | `cs, shares, shocks` | experimental |

</details>

<details>
<summary><b>People chose for themselves</b><br>obs: aipw, regression, ipw, entropy_balance, cbps, match, tmle, dml_plr, dml_irm, negative_control</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`obs.aipw`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.aipw.html) | Users switched the feature on themselves. Models both the choice and the outcome. Start here | `cs` | certified |
| [`obs.regression`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.regression.html) | A few features with a nearly linear link to the outcome | `cs` | certified |
| [`obs.ipw`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.ipw.html) | You know what the choice depends on. Weights make the groups alike | `cs` | certified |
| [`obs.entropy_balance`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.entropy_balance.html) | Weights that make the averages of all features match exactly | `cs` | validated |
| [`obs.cbps`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.cbps.html) | A model of the choice that is tuned to balance the features | `cs` | experimental |
| [`obs.match`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.match.html) | Compares each user with the most similar ones from the other group | `cs` | validated |
| [`obs.tmle`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.tmle.html) | Like AIPW, for outcomes with limits, such as conversion | `cs` | validated |
| [`obs.dml_plr`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.dml_plr.html) | Many features, or a numeric treatment such as price. Gives one slope | `cs` | certified |
| [`obs.dml_irm`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.dml_irm.html) | Many features and a yes/no treatment, with your own machine learning models | `cs` | certified |
| [`obs.negative_control`](https://klipbn.github.io/causal_inference_prodlift/methods/obs.negative_control.html) | Looks for hidden differences in a metric that the change could not affect | `cs, outcome` | validated |

</details>

<details>
<summary><b>Who benefits: uplift and targeting</b><br>uplift: learner, policy, rate, qini, gates, segments</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`uplift.learner`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.learner.html) | Predicts the effect for each user from features (S, T, X, R and DR learners) | `cs` | validated |
| [`uplift.policy`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.policy.html) | Whom to contact given the value, the cost and the budget, and how much it will bring | `cs, score` | validated |
| [`uplift.rate`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.rate.html) | Does the model rank users better than a random order? | `cs, score` | validated |
| [`uplift.qini`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.qini.html) | Qini and uplift curves for a yes/no outcome | `cs, score` | certified |
| [`uplift.gates`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.gates.html) | The actual effect in groups from the lowest prediction to the highest | `cs, score` | validated |
| [`uplift.segments`](https://klipbn.github.io/causal_inference_prodlift/methods/uplift.segments.html) | The effect in segments chosen in advance, with a correction for multiple tests | `data, by` | validated |

</details>

<details>
<summary><b>Distributions, spillovers and mechanisms</b><br>qte: effect, changes_in_changes · interference: exposure, two_stage · mediation: natural · dag: test</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`qte.effect`](https://klipbn.github.io/causal_inference_prodlift/methods/qte.effect.html) | The effect on a median or a tail when people chose for themselves | `cs, q` | validated |
| [`qte.changes_in_changes`](https://klipbn.github.io/causal_inference_prodlift/methods/qte.changes_in_changes.html) | The effect on a median or a tail for two groups before and after a launch | `panel, q` | validated |
| [`interference.exposure`](https://klipbn.github.io/causal_inference_prodlift/methods/interference.exposure.html) | Users affect their friends. Compares users by what their neighbors got | `cs, graph, mapping, design` | validated |
| [`interference.two_stage`](https://klipbn.github.io/causal_inference_prodlift/methods/interference.two_stage.html) | Clusters had different shares of treated users. Separates the direct effect from the spillover | `cs, saturation` | validated |
| [`mediation.natural`](https://klipbn.github.io/causal_inference_prodlift/methods/mediation.natural.html) | How much of the effect goes through an intermediate step | `cs` | validated |
| [`dag.test`](https://klipbn.github.io/causal_inference_prodlift/methods/dag.test.html) | Do the data contradict the causal graph you drew? | `graph, data` | validated |

</details>

<details>
<summary><b>Results that arrive late</b><br>longterm: maturity, ppi, surrogate_index</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`longterm.maturity`](https://klipbn.github.io/causal_inference_prodlift/methods/longterm.maturity.html) | Conversions are still arriving. Shows the visible share by day and the corrected rate | `data, exposed_at, converted_at, as_of, horizon` | validated |
| [`longterm.ppi`](https://klipbn.github.io/causal_inference_prodlift/methods/longterm.ppi.html) | The final metric is known for some users. Adds predictions for the rest and corrects their error | `trial, metric, surrogates, labeled` | validated |
| [`longterm.surrogate_index`](https://klipbn.github.io/causal_inference_prodlift/methods/longterm.surrogate_index.html) | Only early signals are known. Predicts the long-term effect from them | `trial, history, surrogates, outcome` | experimental |

</details>

<details>
<summary><b>Why a metric moved</b><br>explain: kitagawa, lmdi, shapley, segments</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`explain.kitagawa`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.kitagawa.html) | Did the rates fall, or did the mix of users shift? | `before, after, by, rate, weight` | certified |
| [`explain.lmdi`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.lmdi.html) | Revenue = traffic × conversion × order value. Gives the contribution of each factor | `before, after, factors` | certified |
| [`explain.shapley`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.shapley.html) | The contribution of each input to any formula | `before, after, formula` | certified |
| [`explain.segments`](https://klipbn.github.io/causal_inference_prodlift/methods/explain.segments.html) | Finds the segments that moved the average most and guards against chance findings | `before, after, by, metric` | validated |

</details>

<details>
<summary><b>Try to break the conclusion</b><br>refute: run · sens: tipping_point, ovb, dml_ovb, evalue, rosenbaum</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`refute.run`](https://klipbn.github.io/causal_inference_prodlift/methods/refute.run.html) | A false launch date, dropped units, a random predictor, an injected effect and other checks in one call | `effect, data` | validated |
| [`sens.tipping_point`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.tipping_point.html) | How large a bias would change the decision | `effect` | validated |
| [`sens.ovb`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.ovb.html) | How strong a missing feature must be to erase a regression result | `effect_or_fit` | certified |
| [`sens.dml_ovb`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.dml_ovb.html) | The same question for double machine learning | `effect, cf_y, cf_d` | validated |
| [`sens.evalue`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.evalue.html) | The same question for a risk ratio | `effect` | certified |
| [`sens.rosenbaum`](https://klipbn.github.io/causal_inference_prodlift/methods/sens.rosenbaum.html) | The same question for matched pairs | `effect` | validated |

</details>

<details>
<summary><b>Decide and combine results</b><br>decide: money, verdict · meta: pool</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`decide.money`](https://klipbn.github.io/causal_inference_prodlift/methods/decide.money.html) | Turns the effect into net profit, given the unit value, scale, horizon and cost | `effect, decision` | validated |
| [`decide.verdict`](https://klipbn.github.io/causal_inference_prodlift/methods/decide.verdict.html) | Ship, stop or collect more data | `effect, money, decision` | validated |
| [`meta.pool`](https://klipbn.github.io/causal_inference_prodlift/methods/meta.pool.html) | One effect from several studies or markets | `effects` | validated |

</details>

<details>
<summary><b>Simulated data with a known answer</b><br>sim: trial, panel, cross_section, threshold, series, market, coverage</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`sim.trial`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.trial.html) | A randomized test (`Trial`) |  | experimental |
| [`sim.panel`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.panel.html) | Cities by week, with launches (`Panel`) |  | experimental |
| [`sim.cross_section`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.cross_section.html) | Users who chose the feature themselves (`CrossSection`) |  | experimental |
| [`sim.threshold`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.threshold.html) | Users on both sides of a cutoff (`CrossSection`) |  | experimental |
| [`sim.series`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.series.html) | One series and a predictor that the launch did not touch (`Series`) |  | experimental |
| [`sim.market`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.market.html) | Advertisers with a shared budget (`Trial`) |  | experimental |
| [`sim.coverage`](https://klipbn.github.io/causal_inference_prodlift/methods/sim.coverage.html) | How often the interval of any method contains the true effect | `method, make` | validated |

</details>

<details>
<summary><b>Bridges to other packages</b><br>bridge.pyfixest: feols · bridge.causalpy: synthetic_control · bridge.causalml: tree · bridge.stochtree: bcf · bridge.dowhy: refute, attribute · bridge.causal_learn: pc · bridge: crosscheck · bridge.mmm: roi_prior, lift_tests</summary>

| Method | What it is for | Arguments | Tier |
| --- | --- | --- | --- |
| [`bridge.pyfixest.feols`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.pyfixest.feols.html) | A regression with many fixed effects from pyfixest | `formula, data` | validated |
| [`bridge.causalpy.synthetic_control`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.causalpy.synthetic_control.html) | Bayesian synthetic control from CausalPy | `panel` | validated |
| [`bridge.causalml.tree`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.causalml.tree.html) | An honest causal tree from CausalML | `cs` | validated |
| [`bridge.stochtree.bcf`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.stochtree.bcf.html) | A Bayesian causal forest from stochtree | `cs` | validated |
| [`bridge.dowhy.refute`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.dowhy.refute.html) | A placebo check with shuffled treatment from DoWhy | `effect, data` | experimental |
| [`bridge.dowhy.attribute`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.dowhy.attribute.html) | Which link of a causal graph moved the average, with DoWhy | `before, after, graph` | experimental |
| [`bridge.causal_learn.pc`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.causal_learn.pc.html) | A hypothesis about the causal graph from causal-learn | `data` | experimental |
| [`bridge.crosscheck`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.crosscheck.html) | Recomputes the estimate in another package and shows the gap | `effect, data` | experimental |
| [`bridge.mmm.roi_prior`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.mmm.roi_prior.html) | Turns an experiment into an ROI prior for Meridian | `effect, spend` | validated |
| [`bridge.mmm.lift_tests`](https://klipbn.github.io/causal_inference_prodlift/methods/bridge.mmm.lift_tests.html) | Exports experiments as lift tests for PyMC-Marketing | `effects, channel, x, delta_x` | validated |

</details>

<!-- /methods -->

### How the methods are checked

| Tier | Methods | What it means |
| --- | ---: | --- |
| `certified` | 36 | Matches reference results from papers or other packages and passes simulations with a known effect |
| `validated` | 70 | Passes simulations with a known effect |
| `experimental` | 17 | Not checked well enough yet. Use it to explore |

The [evidence pages](docs/evidence/index.md) list every reference value, its source and how often the intervals contain the truth. No check can prove that an assumption holds in your data. A study states its assumptions, tests what can be tested and warns when a test is too weak to notice a problem.

<a id="extras"></a>

## Extras

| Install | Adds |
| --- | --- |
| `prodlift[ml]` | scikit-learn models for double machine learning, CUPAC and uplift |
| `prodlift[plot]` | Charts in Matplotlib |
| `prodlift[forest]` | Causal forests from EconML |
| `prodlift[graph]` | Checks and explanations from DoWhy |
| `prodlift[bayes]` | Bayesian synthetic control from CausalPy |
| `prodlift[mcp]` | A local MCP server, so that an AI assistant can run a study on your files |
| `prodlift[all]` | All of the above except `bayes` |

## Learn more

- Eight [tutorials](docs/tutorials) in English and Russian: a first study, several cities, one region, ClickHouse, a shared budget, self-selection, discounts and a falling metric.
- [Recipes](docs/recipes.md) for cannibalization, shared budgets and delayed results.
- [When to use another package](docs/comparison.md).
- `lift.guide()` prints the steps of a study in the console.

## Contributing

Read the [project plan](agent-plan/README.md) and the [API compatibility policy](docs/api-stability.md). The API can change before 1.0. To run the examples from a checkout with uv:

```sh
uv sync --locked --no-default-groups
uv run --no-sync python examples/quickstart.py
uv run --no-sync python examples/geo_launch.py
```

After changing a method or an example, run `uv run --locked python tools/update_readme.py`. It refreshes the tables and the printed results on both pages.
