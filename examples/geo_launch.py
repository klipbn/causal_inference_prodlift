"""A simulated delivery rollout with hypothetical costs in RUB."""

import prodlift as lift

panel = lift.sim.panel(40, 20, start=12, effect=8, seed=42).data
study = lift.Study(
    panel,
    question="Как запуск доставки изменил заказы?",
    assignment="staged",
    decision=lift.Decision(unit_value=120, scale=300, cost=9_000_000, horizon=26, min_effect=5),
    lang="ru",
)
study.plan()
study.declare("did.att_gt", robustness=["did.imputation", "synth.sdid"])
result = study.run()
study.refute()
study.report("geo_launch.html", format="html")
