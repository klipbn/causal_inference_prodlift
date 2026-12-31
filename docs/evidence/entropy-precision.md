# Why the NSW entropy ATT misses the reference

`obs.entropy_balance` remains **validated**. The strict expected failure
compares 1340.120434762692 with 1340.120978349967 at absolute tolerance
0.0001. The difference is 0.000543587275. Both estimates describe the
same 185 NSW participants and 15,992 CPS controls.

In `research/golden/make_golden.py`, `section_observational` converts the
feature matrix to double precision. It takes `y = o.re78.to_numpy()` and
evaluates `y[t].mean()` in the original float32 precision. The outer
`float(...)` runs after subtraction. CrossSection uses float64 throughout.

For normalized control weights, ATT = treated mean − weighted control mean.
Subtracting the library ATT from the reference ATT gives

- treated mean difference = 6349.144042968750 − 6349.143502065298
  = 0.000540903452. Summing the original observations with `math.fsum`
  confirms the double precision mean.
- library control mean minus reference control mean = 5009.023067302606
  − 5009.023064618783 = 0.000002683823.

The second term is within tolerance. To isolate it, solve the moment
equations independently of both the library Newton solver and the reference
BFGS optimizer. Center each control feature on the treated mean and divide
by its treated standard deviation to form Z. With w = softmax(Zβ), solve
Zᵀw = 0. This gives control mean 5009.023067297404 and float64 ATT
1340.120434767894. Holding these weights fixed and changing only the mean
accumulator gives 1340.120975671346 with the source default.

## Reproduce from the repository root

Use the locked reference environment. The original generator additionally
requires `causaldata==0.1.4`. Section mode prints the result to stdout.

```sh
.venv/bin/python -I research/golden/make_golden.py --section observational --cache build/data
.venv/bin/python -m pytest -qs tests/golden/test_balance.py
```

The following comparison uses the public datasets directly.

```python
import math
import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import softmax
import prodlift as lift

n = lift.data.load("nsw_mixtape")
o = pd.concat([n[n.treat == 1], lift.data.load("cps_mixtape")], ignore_index=True)
o = o.assign(age2=o.age**2, educ2=o.educ**2)
names = tuple("age age2 educ educ2 marr nodegree black hisp re74 re75".split())
t = o.treat.to_numpy() == 1
y = o.re78.to_numpy()
x = o[list(names)].to_numpy(dtype=float)
z = (x[~t] - x[t].mean(0)) / x[t].std(0)
fit = root(lambda b: z.T @ softmax(z @ b), np.zeros(len(names)), tol=1e-11)
assert fit.success and np.max(np.abs(fit.fun)) < 1e-9
control = softmax(z @ fit.x) @ y[~t]
print(y.dtype, control)
for mean in (y[t].mean(), y[t].mean(dtype=float), math.fsum(y[t]) / t.sum()):
    print(float(mean), mean - control)
cs = lift.CrossSection(o, "re78", "treat", names)
print(lift.obs.entropy_balance(cs).absolute.value)
```

The NSW diagnostic passes with control ESS 400.773468 and maximum absolute
standardized difference below 1e-6. Balance checks concern covariates.
They cannot guarantee identical outcome arithmetic or rule out unmeasured
confounding. The direct ATT comparison remains a failed accuracy criterion.
