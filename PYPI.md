# prodlift

**Did the launch work, and was it worth the money?**

[По-русски](https://github.com/klipbn/causal_inference_prodlift/blob/v0.12.0/README.ru.md) · [Documentation](https://klipbn.github.io/causal_inference_prodlift/) · [Examples](https://klipbn.github.io/causal_inference_prodlift/guide.html) · [All methods](https://klipbn.github.io/causal_inference_prodlift/methods/index.html) · [Changelog](https://github.com/klipbn/causal_inference_prodlift/blob/v0.12.0/CHANGELOG.md)

![After delivery launches, weekly orders per city rise from about 12 to about 20, while the estimate without delivery stays near 12. The effect is 7.66 orders with a 95% interval from 7.15 to 8.18. Breaking even takes 9.62, so the verdict is stop.](https://raw.githubusercontent.com/klipbn/causal_inference_prodlift/v0.12.0/docs/_static/readme/cover-en-light.svg)

You tell prodlift who got a change and when. It finds the comparisons your data allow, estimates the effect with an interval, tries to break the result and works out whether the change pays for itself. Use it for A/B tests and for changes that nobody randomized: staged launches, regional campaigns, price cutoffs, features that people switch on themselves.

- 123 methods in one registry, 106 of them checked against reference results or simulations with a known effect.
- Every result says whether you may speak of a cause, a cause under stated assumptions, or only of a difference.
- Results, warnings and reports come in English and Russian.
- The core needs only NumPy, pandas and SciPy, and your data stay on your machine.

## Install

```sh
python -m pip install prodlift
```

You need Python 3.11 or later. `prodlift[plot]` adds charts, `prodlift[ml]` adds scikit-learn models, and `prodlift[mcp]` lets an AI assistant run a study on your files.

## Quick start

Delivery came to 20 of 40 cities, in different weeks. Did orders grow enough to launch it in 300 more? The example simulates the table with a true effect of 8 orders, so you can run it offline and see how close the estimate gets.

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

Delivery added **7.66 orders per city per week**, with a 95% interval from 7.15 to 8.18. An order brings 120 and the launch costs 9 million, so breaking even within 26 weeks takes 9.62 orders. The whole interval is below that, and the verdict is `stop`. Open `report.html` for the other two estimates, the checks and the assumptions.

To use your own data, replace the first three lines with a table that has one row per city and week, and pass its column names to `lift.Panel`.

## Choose a method

| Your data | Start with | Example |
| --- | --- | --- |
| Users were split at random | `experiment.mean`, `experiment.cuped` | [A/B test](https://klipbn.github.io/causal_inference_prodlift/guide.html#ab) |
| Cities or stores launched on different dates | `did.att_gt`, `did.honest` | [Staged launch](https://klipbn.github.io/causal_inference_prodlift/guide.html#staged) |
| One place changed, similar places did not | `synth.sdid`, `synth.sc` | [One region](https://klipbn.github.io/causal_inference_prodlift/guide.html#region) |
| You choose where the ads will run | `geo.design`, `geo.lift` | [Regional campaign](https://klipbn.github.io/causal_inference_prodlift/guide.html#geo) |
| One market, a schedule switches the change | `switchback.design`, `switchback.effect` | [On and off](https://klipbn.github.io/causal_inference_prodlift/guide.html#switchback) |
| Everyone got the change on the same day | `series.its`, `series.structural` | [One time series](https://klipbn.github.io/causal_inference_prodlift/guide.html#series) |
| Free delivery from 50, a loan from a score of 600 | `rdd.sharp`, `rdd.density` | [A cutoff](https://klipbn.github.io/causal_inference_prodlift/guide.html#cutoff) |
| The invitation was random, joining was not | `iv.tsls`, `iv.effective_f` | [A random invitation](https://klipbn.github.io/causal_inference_prodlift/guide.html#invitation) |
| Users switched the feature on themselves | `obs.aipw`, `sens.tipping_point` | [People chose](https://klipbn.github.io/causal_inference_prodlift/guide.html#choice) |

There are also examples for sample size, sales that moved between products, late conversions, targeting, a metric that fell and tables too large for memory. Call any method directly, for example `lift.did.att_gt(panel)`, or let a study compare several.

## How far to trust a result

Every result has a `claim`. It is `causal` after random assignment, `causal_if` when the comparison rests on an assumption, `association` when people chose for themselves and `forecast` when there is nothing to compare with.

Every method has a tier. The 36 `certified` methods match reference results and pass simulations with a known effect, the 70 `validated` ones pass the simulations, and the 17 `experimental` ones are for exploring. The [evidence pages](https://klipbn.github.io/causal_inference_prodlift/evidence/index.html) list every check.

The API can change before 1.0. See the [compatibility policy](https://klipbn.github.io/causal_inference_prodlift/api-stability.html).
