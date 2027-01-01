# prodlift

[Documentation](https://klipbn.github.io/causal_inference_prodlift/) ·
[По-русски](https://klipbn.github.io/causal_inference_prodlift/ru/index.html) ·
[Examples](https://github.com/klipbn/causal_inference_prodlift/tree/v0.10.0/examples) ·
[Method checks](https://klipbn.github.io/causal_inference_prodlift/evidence/index.html)

**Did delivery increase orders enough to pay for the rollout?**
With prodlift you can estimate the effect, see how much uncertainty remains
and compare the result with the cost of expanding to more cities.
The report records your assumptions, diagnostic checks and decision in English or Russian.

## Install

```sh
python -m pip install prodlift
```

The core package runs on Python 3.11 or later with NumPy, pandas and SciPy.
For plots, install `prodlift[plot]`. For scikit-learn models, install `prodlift[ml]`.

## Try a rollout offline

Simulate 40 cities over 20 weeks. Each extra order contributes ₽120.
Expanding to 300 cities for 26 weeks would cost ₽9 million.

```python
import prodlift as lift

panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
study = lift.Study(
    panel,
    question="Did delivery increase orders?",
    assignment="staged",
    decision=lift.Decision(
        unit_value=120,
        scale=300,
        horizon=26,
        cost=9_000_000,
        min_effect=5,
    ),
    lang="en",
)
study.plan()
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
study.run()
study.refute()
study.report("report.html", format="html")

effect = study.result.effect.absolute
print(f"{effect.value:.2f} [{effect.low:.2f}, {effect.high:.2f}]", study.result.verdict.code)
```

**7.66 extra orders per city per week** (95% confidence interval 7.15 to 8.18).
The rollout needs 9.62 to break even. Even the upper end of the interval
falls short. Under the stated assumptions, the estimated chance of a
profit is below 1%, so the decision is `stop`.

Open `report.html` to compare the estimates and inspect placebo checks.
The causal interpretation depends on comparable trends without the rollout,
no response ahead of launch and suitable comparison cities. The financial
projection also assumes the effect will carry over to the new cities.

## Choose a starting point

| Question | Methods to explore |
| --- | --- |
| Did an A/B test move a mean or a ratio? | `experiment.mean`, `experiment.ratio` |
| Did launches at different dates change outcomes? | `did.att_gt`, `did.imputation` |
| What would one region have done without a campaign? | `synth.sc`, `synth.sdid` |
| How sensitive is an observational estimate to hidden bias? | `obs.aipw`, `sens.tipping_point` |
| Who benefits most from an offer? | `uplift.learner`, `uplift.policy` |

Use `lift.methods()` to browse the registry. Each entry has an evidence level.
Treat experimental results as exploratory. The
[design guide](https://klipbn.github.io/causal_inference_prodlift/choose.html)
explains how assignment affects the conclusions you can draw.

[Use your own CSV](https://klipbn.github.io/causal_inference_prodlift/install.html) ·
[API compatibility](https://klipbn.github.io/causal_inference_prodlift/api-stability.html) ·
[Known limitations](https://github.com/klipbn/causal_inference_prodlift/blob/v0.10.0/CHANGELOG.md)
