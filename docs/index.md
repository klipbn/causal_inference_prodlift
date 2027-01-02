# prodlift

[Русский](ru/index.md) · [First report](install.md) · [Examples](guide.md) · [All methods](methods/index.md)

```{image} _static/readme/cover-en-light.svg
:class: only-light
:alt: After delivery launches, weekly orders per city rise from about 12 to about 20, while the estimate without delivery stays near 12. The effect is 7.66 orders with a 95% interval from 7.15 to 8.18. Breaking even takes 9.62, so the verdict is stop.
```

```{image} _static/readme/cover-en-dark.svg
:class: only-dark
:alt: After delivery launches, weekly orders per city rise from about 12 to about 20, while the estimate without delivery stays near 12. The effect is 7.66 orders with a 95% interval from 7.15 to 8.18. Breaking even takes 9.62, so the verdict is stop.
```

You tell prodlift who got a change and when. It finds the comparisons your data
allow, estimates the effect with an interval, tries to break the result and works
out whether the change pays for itself. Use it for A/B tests and for changes that
nobody randomized: staged launches, regional campaigns, price cutoffs, features
that people switch on themselves.

```sh
python -m pip install prodlift
```

You need Python 3.11 or later. The example in the picture generates its own data
and works offline. **[Run the delivery study](install.md)** and get the same report.

## Start with your question

- **Which method fits my data?** [Find a similar picture](guide.md) and copy the
  example, or [answer a few questions](choose.md) about who received the change.
- **What can each method do?** [All methods](methods/index.md) are grouped by the
  question they answer, with their arguments, formulas and sources.
- **Would sales have changed anyway?** [Compare cities](tutorials/02-cities.ipynb)
  when a seasonal downturn affects both groups.
- **Did sales move between channels?** [Check related outcomes](recipes.md)
  before counting every delivery order as a gain.

See the [evidence](evidence/index.md) for reference calculations and simulations,
or review [API compatibility](api-stability.md) before upgrading.

```{toctree}
:hidden:
:maxdepth: 2

install
guide
choose
recipes
comparison
api-stability
evidence/index
Русский <ru/index>
```
