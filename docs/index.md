# prodlift

[Русский](ru/index.md) · [First report](install.md) · [Method reference](methods/index.md)

**Would you roll out delivery to 300 more cities?** The simulated pilot
shows an estimated gain of **7.66 orders per city per week**. Breaking
even takes **9.62**. The entire 95% confidence interval falls below
that threshold.

prodlift is a Python library for evaluating product changes and advertising
campaigns. Estimate what would have happened without a launch, check the
assumptions behind that comparison and project the financial outcome.

```sh
python -m pip install prodlift
```

**[Run the delivery study](install.md)** with Python 3.11 or later.
The example generates its own data and saves an HTML report locally.

## Start with your question

- **Who received the change?** [Choose a method](choose.md) for a randomized
  test, a staged rollout or a feature that users chose for themselves.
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
choose
recipes
comparison
api-stability
evidence/index
Русский <ru/index>
```
