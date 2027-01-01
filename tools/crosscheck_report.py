"""Rebuild the independent estimates from verified public datasets."""

import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import prodlift as pl


def _nhefs() -> pl.CrossSection:
    df = pl.data.load("nhefs_complete")
    continuous = ["age", "smokeintensity", "smokeyrs", "wt71"]
    categorical = ["sex", "race", "education", "exercise", "active"]
    x = pd.get_dummies(
        df[continuous + categorical], columns=categorical, drop_first=True, dtype=float
    )
    for col in continuous:
        x[col + "2"] = df[col] ** 2
    return pl.CrossSection(
        pd.concat([df[["wt82_71", "qsmk"]], x], axis=1), "wt82_71", "qsmk", tuple(x)
    )


def comparisons() -> pd.DataFrame:
    from sklearn.linear_model import LinearRegression

    frames = []

    def add(name: str, e: pl.Effect, data: pl.Panel | pl.CrossSection) -> None:
        result = pl.bridge.crosscheck(e, data)
        frames.append(
            result.assign(dataset=name, method=e.method, prodlift=e.absolute.value, own_se=e.se)
        )

    p = pl.Panel(pl.data.load("mpdta"), "countyreal", "year", "lemp", cohort="first.treat")
    add("mpdta", pl.did.twfe(p), p)
    df = pl.data.load("castle")
    df["y"] = np.log(df.homicide)
    df["g"] = df.sid.map(df[df.post > 0].groupby("sid").year.min())
    p = pl.Panel(df, "sid", "year", "y", cohort="g")
    add("castle", pl.did.att_gt(p, control="never"), p)
    df = pl.data.load("prop99")
    df["g"] = np.where(df.State == "California", 1989, 0)
    p = pl.Panel(df, "State", "Year", "PacksPerCapita", cohort="g")
    add("prop99", pl.synth.sc(p), p)
    cs = _nhefs()
    add("nhefs_complete", pl.obs.regression(cs), cs)
    cs = pl.CrossSection(
        pl.data.load("sipp1991"),
        "net_tfa",
        "e401",
        ("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"),
    )
    e = pl.obs.dml_plr(
        cs, LinearRegression(), LinearRegression(), folds=np.arange(len(cs.data)) % 5
    )
    add("sipp1991", e, cs)
    return pd.concat(frames, ignore_index=True)


def environment() -> str:
    packages = ["prodlift", "numpy", "pandas", "scipy", "scikit-learn"]
    env = ", ".join(f"{p} {version(p)}" for p in packages)
    return f"Python {platform.python_version()}, {env}."


def report(rows: pd.DataFrame, date: str, env: str) -> str:
    pins = " ".join(f"{r.package}=={r.version}" for r in rows.itertuples())
    lines = [
        f"""# Independent estimates

{date} · {env}

Run from the repository root in a fresh local environment. The script uses
the package loader with SHA-256 verification and overwrites this report.

```sh
uv sync --locked --group reference
uv build --wheel
uv pip install --python .venv/bin/python --reinstall-package prodlift dist/*.whl {pins}
.venv/bin/python -I tools/crosscheck_report.py
.venv/bin/python -m pytest -qs tests/bridge/test_crosscheck.py tests/golden/crosscheck.py
```

Use `prodlift.bridge.crosscheck(effect, data)` with the original Panel or
CrossSection in the original row order. Each supported specification has
one independent backend. Install the corresponding package separately.
The diagnostic is experimental. Numerical agreement cannot establish causality.

| Data | Method | Package | prodlift | Own SE | External | External SE or placebo SD | Absolute gap / scale | Review |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"""
    ]
    for r in rows.itertuples():
        own = "—" if pd.isna(r.own_se) else f"{r.own_se:.8f}"
        lines.append(
            f"| {r.dataset} | {r.method} | {r.package} {r.version} | {r.prodlift:.8f} | {own} | {r.estimate:.8f} | {r.se:.8f} | {r.delta_se:.4g} | {r.explanation or '—'} |"
        )
    lines.append("""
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
""")
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/evidence/crosscheck.md"
    rows = comparisons()
    date = datetime.now(UTC).date().isoformat()
    env = environment()
    page = report(rows, date, env)
    snapshot = Path(__file__).with_name("evidence") / "crosscheck.json"
    data = {
        "date": date,
        "environment": env,
        "rows": json.loads(rows.to_json(orient="records", double_precision=15)),
    }
    snapshot.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    path.write_text(page, encoding="utf-8")
