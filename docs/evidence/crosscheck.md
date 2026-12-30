# Independent estimates

2026-12-30 · Python 3.13.15, prodlift 0.1.0.dev0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1.

Run from the repository root in a fresh local environment. The script uses
the package loader with SHA-256 verification and overwrites this report.

```sh
uv sync --locked --group reference
uv build --wheel
uv pip install --python .venv/bin/python --reinstall-package prodlift dist/*.whl pyfixest==0.70.1 diff-diff==4.5.0 pysyncon==1.7.1 linearmodels==7.1 DoubleML==0.11.5
.venv/bin/python -I tools/crosscheck_report.py
.venv/bin/python -m pytest -qs tests/bridge/test_crosscheck.py tests/golden/crosscheck.py
```

Use `prodlift.bridge.crosscheck(effect, data)` with the original Panel or
CrossSection in the original row order. Each supported specification has
one independent backend. Install the corresponding package separately.
The diagnostic is experimental. Numerical agreement cannot establish causality.

| Data | Method | Package | prodlift | Own SE | External | External SE or placebo SD | Absolute gap / scale | Review |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| mpdta | did.twfe | pyfixest 0.70.1 | -0.03654894 | 0.01326516 | -0.03654894 | 0.01326516 | 1.569e-14 | — |
| castle | did.att_gt | diff-diff 4.5.0 | 0.01940281 | 0.03838865 | 0.01940281 | 0.03838865 | 3.615e-16 | — |
| prop99 | synth.sc | pysyncon 1.7.1 | -19.51362977 | — | -19.51364098 | 10.77579335 | 1.041e-06 | — |
| nhefs_complete | obs.regression | linearmodels 7.1 | 3.43579903 | 0.48110851 | 3.43579903 | 0.47620870 | 2.576e-11 | — |
| sipp1991 | obs.dml_plr | DoubleML 0.11.5 | 5923.35803134 | 1531.00884974 | 5923.35803134 | 1531.00884974 | 5.94e-16 | — |

Divide the absolute estimate difference by the prodlift SE, with the SC
exception below. Review each gap above 0.1 and investigate any above 0.5
before relying on the result. This compares implementations on shared data.
The gap does not have a standard normal sampling distribution.

## Matched specifications

- **mpdta** · Employment TWFE on treatment status with county and year
  effects. CRV1 clusters by county and excludes nested effects from the
  coefficient count.
- **castle** · Simple Callaway–Sant’Anna ATT on log homicides, first year
  with positive post, never-treated controls, DR without covariates.
  diff-diff warns that singleton cohorts contribute no within-cohort variance
  in 20 cells. Both SEs can understate uncertainty.
- **prop99** · California from 1989. pysyncon solves the simplex problem
  with equal weight on each pre-period. Subtracting the target path and
  rescaling all distances together preserves the optimum. Small residual
  differences reflect numerical optimization. The rank test has no SE.
  The scale is the sample SD of post-period mean placebo gaps from all 38
  donor refits, excluding California and each placebo from its own pool.
- **nhefs_complete** · Weight change by smoking cessation. Separate arm
  regressions equal OLS with treatment interactions centered at sample
  covariate means. linearmodels IV2SLS without instruments gives conditional
  HC0 errors. prodlift also accounts for variation in the target population.
- **sipp1991** · Net financial assets on eligibility. DoubleML PLR uses
  default linear nuisance regressions, float64 inputs and the same five
  folds assigned by zero-based row number modulo five.

Only complete, unweighted inputs with default clustering are supported.
Panel comparisons exclude covariates and denominator weights. PLR requires
explicit splits and two default scikit-learn LinearRegression models.
Refit older PLR effects to record whether both models used defaults.

## CI and installation matrix

Core installations require only NumPy, pandas and SciPy. Crosscheck packages
are standalone installs. The [weekly workflow](../../.github/workflows/weekly.yml)
tests the wheel against the five packages together and tests each extra
in a separate job.

| Extra or standalone install | Check |
| --- | --- |
| ml | scikit-learn outcome model |
| plot | matplotlib contributions plot |
| forest | EconML forest |
| graph | DoWhy refutation and attribution |
| bayes | CausalPy synthetic control |
| mcp | MCP server |
| all | ml, plot, forest, graph and mcp |
| causalml, stochtree | Separate [model jobs](bridges.md) |
| pyfixest, causal-learn | Separate [formula and graph jobs](../../.github/workflows/other-bridges.yml) |
| PyMC-Marketing, Google Meridian | Separate [MMM format jobs](../../.github/workflows/ci.yml) |
| Five packages above | Wheel report and golden checks |
