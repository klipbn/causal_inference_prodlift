# Choose a method

## Can you randomize?

- **Independent users** — compare assigned groups with `experiment.mean`.
- **Shared demand or funds** — isolate spending with `experiment.budget_split`.
  Check displacement with `experiment.cannibalization` on the same units.
- **One market** — alternate time blocks with `switchback.effect` if effects
  wash out, or assign isolated regions with `geo.lift`.

## Who received the rollout?

- **Many cities with unaffected controls and history** — use
  [att_gt](https://arxiv.org/abs/1803.09015) (`did.att_gt`) for staggered starts.
  Would cohorts have followed parallel trends without delivery?
- **One or a few** — try synthetic controls, `synth.sc` for one city and
  `synth.sdid` for several. Keep at least 20 unaffected cities and check
  pre-launch fit. With so few launches, difference-in-differences intervals
  come out too narrow, and the result warns you.
- **Different doses, such as ad spend per city** — use `did.continuous` after
  a common launch or `obs.dml_plr` with one row per unit.
- **Only a time series** — use `series.its` if no other shock coincided.
- **A strict cutoff** — use `rdd.sharp` near the threshold. Check for sorting.
- **External encouragement** — consider `iv.tsls` if it changes uptake and
  has no direct effect on orders. Justify independence.
- **Self-selection** — adjust for pre-treatment differences with `obs.aipw`.
  Check overlap and sensitivity (`sens`) to unmeasured confounding.

Keep immature periods out unless corrected with `longterm.maturity`.
[Run the first report](install.md).
