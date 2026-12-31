"""Public estimands in the order specified by the blind study protocols."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import prodlift as pl
from prodlift.stats.linear import ols

Results = dict[str, list[float]]


def read(root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(root / f"{name}.csv", encoding="utf-8", float_precision="round_trip")


def pair(effect: pl.Effect) -> list[float]:
    return [effect.absolute.value, effect.se]


def employment(d: pd.DataFrame) -> pl.Panel:
    return pl.Panel(d, "countyreal", "year", "lemp", cohort="first.treat")


def cell(root: Path) -> Results:
    d = read(root, "mpdta")
    subset = d[d.year.isin([2005, 2006]) & d["first.treat"].isin([0, 2006])]
    out = {"did.two_by_two": [pl.did.two_by_two(employment(subset)).absolute.value]}
    for prefix, data in [("", d), ("other:", read(root, "other_panel"))]:
        p = employment(data)
        out[prefix + "did.att_gt"] = [pl.did.att_gt(p).absolute.value]
        out[prefix + "did.imputation"] = [pl.did.imputation(p).absolute.value]
        out[prefix + "did.twfe"] = pair(pl.did.twfe(p))
    return out


def regression(root: Path) -> Results:
    p = employment(read(root, "mpdta"))
    d = read(root, "castle")[["sid", "post", "year", "homicide"]].copy()
    d["g"] = d.sid.map(d[d.post > 0].groupby("sid").year.min())
    b = pl.did.bacon(pl.Panel(d.assign(y=np.log(d.homicide)), "sid", "year", "y", cohort="g"))
    rows = [
        b[b.type == kind] for kind in ("treated_vs_never", "earlier_vs_later", "later_vs_earlier")
    ]
    weights = [r.weight.sum() for r in rows]
    estimates = [np.average(r.estimate, weights=r.weight) for r in rows]
    out = {
        "did.bacon": [*weights, *estimates, b.weight @ b.estimate],
        "did.etwfe": [pl.did.etwfe(p).absolute.value],
    }
    for key, e in [
        ("did.interaction_weighted", pl.did.interaction_weighted(p)),
        ("did.stacked", pl.did.stacked(p, pre=1, post=1)),
    ]:
        path = e.tables["event"].sort_values("event")
        # The interaction-weighted study asks for equal horizon weights.
        post = path.loc[path.event >= 0, "att"].mean()
        out[key] = [*path.att, e.absolute.value if key == "did.stacked" else post]
    return out


def honest(root: Path) -> Results:
    d = read(root, "ehec")
    d = d[(d.year < 2016) & (d.yexp2 != 2015)].astype({"year": int, "stfips": str})
    d["g"] = np.where(d.yexp2 == 2014, 2014, 0)
    e = pl.did.twfe(pl.Panel(d, "stfips", "year", "dins", cohort="g"), event=True)
    path = e.tables["event"]
    # State demeaning leaves T-1 time contrasts. TWFE counts T in CR1.
    n = len(d)
    k = d.year.nunique() + len(path)
    scale = (n - k) / (n - k + 1)
    cov = e.tables["event_cov"] * scale
    aligned = replace(e, tables={**e.tables, "event_cov": cov})
    print("CR1", n, k, path.se.iloc[0], path.se.iloc[0] * np.sqrt(scale))
    bounds = pl.did.honest(aligned, kind="smoothness", m=(0.0, 0.01)).table
    return {
        "did.honest": [
            *bounds[["low", "high"]].to_numpy().ravel(),
            *path.att,
            *(path.se * np.sqrt(scale)),
        ]
    }


def experiments(root: Path) -> Results:
    d = read(root, "nsw_mixtape")
    cs = pl.CrossSection(d.assign(y=(d.re78 > 0).astype(int)), "y", "treat", ("re75",))
    q = pl.uplift.qini(cs, -d.re75)
    counts = pd.DataFrame({"z": np.repeat([0, 1], [50000, 50700]), "y": 1.0})
    s = pl.design.srm(pl.Trial(counts, "z", 0, (pl.Mean("m", "y"),)))
    out = {"uplift.qini": [q.qini_auc, q.uplift_auc], "design.srm": [s.statistic]}
    d = d.assign(group=np.arange(len(d)), exposed=d.treat)
    for prefix, data in [("", d), ("other:", read(root, "other_trial"))]:
        t = pl.Trial(
            data,
            "treat",
            0,
            (pl.Mean("m", "re78", ("re75",)), pl.Ratio("r", "re78", "educ")),
            exposed="exposed",
        )
        c = pl.Trial(data, "treat", 0, (pl.Mean("m", "re78"),), cluster="group")
        out[prefix + "experiment.mean"] = pair(pl.experiment.mean(t, metric="m"))
        out[prefix + "experiment.cluster"] = pair(pl.experiment.cluster(c, metric="m"))
        out[prefix + "experiment.ratio"] = [pl.experiment.ratio(t, metric="r").absolute.value]
        out[prefix + "experiment.cace"] = [pl.experiment.cace(t, metric="m").absolute.value]
        out[prefix + "experiment.cuped"] = [pl.experiment.cuped(t, metric="m").absolute.value]
    return out


def instruments(root: Path) -> Results:
    out: Results = {}
    controls = ("exper", "black", "south", "married", "smsa")
    d = read(root, "close_college").dropna(subset=["lwage", "educ", "nearc4", *controls])
    card = pl.CrossSection(d, "lwage", "educ", controls, ("nearc4",))
    other = pl.CrossSection(read(root, "other_iv"), "y", "d", ("x",), ("z",))
    for prefix, cs in [("", card), ("other:", other)]:
        out[prefix + "iv.tsls"] = pair(pl.iv.tsls(cs))
        out[prefix + "iv.liml"] = pair(pl.iv.liml(cs))
        out[prefix + "iv.effective_f"] = [pl.iv.effective_f(cs).statistic]
        (interval,) = pl.iv.anderson_rubin(cs).parts
        out[prefix + "iv.anderson_rubin"] = list(interval)
    return out


def observations(root: Path) -> Results:
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = read(root, "nhefs_complete")
    categorical = ["sex", "race", "education", "exercise", "active"]
    linear = ["age", "smokeintensity", "smokeyrs", "wt71"]
    x = pd.get_dummies(d[categorical + linear], columns=categorical, drop_first=True, dtype=float)
    for name in linear:
        x[name + "2"] = d[name] ** 2
    main = pl.CrossSection(x.assign(y=d.wt82_71, d=d.qsmk), "y", "d", tuple(x))
    other = pl.CrossSection(read(root, "other_obs"), "y", "d", ("x", "v"))
    out: Results = {}
    for prefix, cs in [("", main), ("other:", other)]:
        out[prefix + "obs.aipw"] = pair(
            pl.obs.aipw(
                cs,
                folds=1,
                trim=0,
                outcome_model=LinearRegression(),
                propensity_model=make_pipeline(
                    StandardScaler(), LogisticRegression(C=np.inf, tol=1e-12, max_iter=5000)
                ),
            )
        )
        out[prefix + "obs.regression"] = [pl.obs.regression(cs).absolute.value]
        out[prefix + "obs.ipw"] = [pl.obs.ipw(cs).absolute.value]
    return out


def dml(root: Path) -> Results:
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = read(root, "sipp1991").astype(float)
    cs = pl.CrossSection(
        d,
        "net_tfa",
        "e401",
        ("age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"),
    )
    folds = np.arange(len(d)) % 5
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000, tol=1e-10))
    return {
        "obs.dml_plr": pair(
            pl.obs.dml_plr(cs, LinearRegression(), LinearRegression(), folds=folds)
        ),
        "obs.dml_irm": pair(pl.obs.dml_irm(cs, LinearRegression(), logit, folds=folds)),
    }


def sensitivity(root: Path) -> Results:
    d = read(root, "darfur")
    x = pd.get_dummies(
        d[["age", "farmer_dar", "herder_dar", "pastvoted", "hhsize_darfur", "female", "village"]],
        columns=["village"],
        drop_first=True,
        dtype=float,
    )
    x = x.assign(constant=1.0, directlyharmed=d.directlyharmed)
    r = pl.sens.ovb(ols(d.peacefactor, x, names=list(x)), "female")
    e = pl.sens.evalue(pl.Interval(3.9, 1.8, 5))
    a = {"traffic": 1000, "rate": 0.02, "price": 5.0}
    b = {"traffic": 1200, "rate": 0.018, "price": 5.5}
    before = pd.DataFrame({"g": [0, 1], "w": [0.6, 0.4], "r": [0.1, 0.3]})
    after = before.assign(w=[0.4, 0.6], r=[0.11, 0.29])
    return {
        "sens.ovb": [r.estimate, r.se, r.rv, r.partial_r2],
        "sens.evalue": [e.point, e.limit],
        "explain.kitagawa": pl.explain.kitagawa(before, after, "g", "r", "w")
        .table.contribution.loc[["mix", "rate"]]
        .tolist(),
        "explain.lmdi": pl.explain.lmdi(a, b, list(a)).table.contribution.tolist(),
        "explain.shapley": pl.explain.shapley(
            a, b, lambda z: math.prod(z.values())
        ).table.contribution.tolist(),
    }


def synthetic(root: Path) -> Results:
    out: Results = {}
    for prefix, name, start in [("", "prop99", 1989), ("other:", "other_synth", 32)]:
        d = read(root, name)
        d["g"] = np.where(d.State == "California", start, 0)
        p = pl.Panel(d, "State", "Year", "PacksPerCapita", cohort="g")
        out[prefix + "synth.sc"] = [pl.synth.sc(p).absolute.value]
        out[prefix + "synth.sdid"] = [pl.synth.sdid(p).absolute.value]
    wide = read(root, "prop99").pivot(index="Year", columns="State", values="PacksPerCapita")
    wide["x"] = wide.drop(columns="California").mean(axis=1)
    s = pl.Series(wide.reset_index(), "Year", "California", 1989, ("x",))
    fit = pl.series.its(s, hac_lags=2).tables["coefficients"]
    e = pl.series.structural(s)
    out["series.its"] = [*fit.coef, *fit.se]
    out["series.structural"] = [
        e.absolute.value,
        e.tables["forecast"].se.iloc[-1],
        e.meta["loglike"],
    ]
    return out


def threshold(root: Path) -> Results:
    d = read(root, "senate")
    cs = pl.CrossSection(d[["vote", "margin"]].dropna(), "vote", running="margin")
    e = pl.rdd.sharp(cs, h=17.75439819268528, b=28.028088587700314)
    margins = pl.CrossSection(d[["margin"]].dropna().assign(y=0.0), "y", running="margin")
    return {
        "rdd.sharp": e.tables["estimates"].loc[["conventional", "bias_corrected"], "coef"].tolist(),
        "rdd.density": [pl.rdd.density(margins).statistic],
    }
