"""Контрольные числа для тестов prodlift.

Запуск (около минуты, секции считаются параллельно):
    uv venv --python 3.12 .refenv && uv pip install --python .refenv/bin/python -r research/golden/requirements.txt
    .refenv/bin/python -I research/golden/make_golden.py --cache .golden-cache --out research/golden/golden.json

Числа берутся из независимых реализаций и из таблиц, выложенных авторами методов.
Код prodlift здесь не участвует.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = "https://raw.githubusercontent.com/"
CSDID = RAW + "d2cml-ai/csdid/3e4e274ffd7ba3103a36dbedc7840ccd0dde9311/"
CAUSALDATA = RAW + "NickCH-K/causaldata/94e0c05b394597b65fd7b3722b3fbd62f7a6c113/Python/causaldata/"
DATASETS = {
    "mpdta": (CSDID + "data/mpdta.csv", "2283bea1221a152420f98dfa20f633c5d054ea51d881115c8cd702a97bcd3167"),
    "mpdta_r_attgt": (CSDID + "csdid/test_csdid/r_ref/ref_attgt.csv", "5416087bf3ea61342627184fc29a5d58ae4e48e19ad3a2be403e19bb19932000"),
    "mpdta_r_aggte": (CSDID + "csdid/test_csdid/r_ref/ref_aggte.csv", "680bebd96ea6d5522a09c678a732e2b912afab91f90dfc55f530028df12b556a"),
    "prop99": (RAW + "synth-inference/synthdid/70c1ce3eac58e28c30b67435ca377bb48baa9b8a/data/california_prop99.csv", "550d24c2f743507d097692d181bdbbf36c6168a39a0b6fc831cc89d98082f7de"),
    "basque": (RAW + "sdfordham/pysyncon/f5ce42d14227597aee1715c666eb2be09b4140dd/data/basque.csv", "7f7f90d7a01984a33a2ea3efc311ce826c05b61234a52c27445adacc6f52bf70"),
    "senate": (RAW + "rdpackages/rdrobust/4b26950cd32857235d2468c788557d3a35c10ee5/Python/rdrobust_senate.csv", "def1fc6b8ae5af273f2140aa449c81b3ecfe1d0f325aa80ceccb0d9638a2ad44"),
    "ehec": (RAW + "Mixtape-Sessions/Advanced-DID/45dbaa34141ee426d271fec1c8b4fccf06489244/Exercises/Data/ehec_data.dta", "449ba2e38df82c935c7ce78883c9a8768a90fb2e016990841fd96cd5e1523419"),
    # Эти наборы секции берут из пакетов; здесь те же файлы по ссылке, совпадение проверяет section_datasets.
    "castle": (CAUSALDATA + "castle/castle.dta", "d7c14baa64a7015a5d2d969cc55563922ffd9dccb784084be473230ba0f6a006"),
    "close_college": (CAUSALDATA + "close_college/close_college.dta", "4fdcb18eaa95700e7eb75e769dbabc7f08d1255953597ac5c8fc55df60b2c20a"),
    "nsw_mixtape": (CAUSALDATA + "nsw_mixtape/nsw_mixtape.dta", "e4a64e4436c2c178f47d6c82a371d20f1596b82b44862ce24bf13c71ac797339"),
    "cps_mixtape": (CAUSALDATA + "cps_mixtape/cps_mixtape.dta", "1345a61d4f4f6ab84abd475906a86671b969b278a8ef0e96d8e8ba8e3c3556e1"),
    "nhefs_complete": (CAUSALDATA + "nhefs_complete/nhefs_complete.dta", "cbc225377a719372272dd35251ec3a685ed95daa37f09ab7e96e588a8f6dfcb6"),
    "sipp1991": (RAW + "VC2015/DMLonGitHub/b91cbf96c01eccd73367fbd6601ecdd7aa78403b/sipp1991.dta", "1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2"),
    "darfur": (RAW + "nlapier2/PySensemakr/8f88d017ca2c1d40e9062294e1655f28f83d8e65/data/darfur.csv", "e72476e5dfae734444507ab639f172ead18ceab9c815c956a1f68e3e3b23cac2"),
}


def fetch(name: str, cache: Path) -> Path:
    url, sha = DATASETS[name]
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha:
        raise SystemExit(f"{name}: sha256 {got} не совпадает с {sha}")
    return path


def section_did_mpdta(cache: Path) -> dict:
    import diff_diff as dd
    import numpy as np
    import pandas as pd
    import pyfixest as pf

    out: dict = {}
    agg = pd.read_csv(fetch("mpdta_r_aggte", cache))
    att = pd.read_csv(fetch("mpdta_r_attgt", cache))
    # Сценарии: nev/nyt - контроль «никогда» или «ещё не», dr/ipw/reg - оценщик, cov - с ковариатой lpop.
    for key, frame in {"r_did_aggte": agg, "r_did_attgt": att}.items():
        out[key] = json.loads(frame[frame.scenario.str.startswith("mpdta")].to_json(orient="records", double_precision=15))

    d = pd.read_csv(fetch("mpdta", cache)).rename(columns={"first.treat": "g", "countyreal": "i", "year": "t", "lemp": "y"})
    d = d[["y", "i", "t", "g"]].astype({"i": int, "t": int, "g": int}).sort_values(["i", "t"]).reset_index(drop=True)
    d["D"] = ((d.g > 0) & (d.t >= d.g)).astype(int)
    f = pf.feols("y ~ D | i + t", data=d, vcov={"CRV1": "i"})
    beta, se = float(f.coef().iloc[0]), float(f.se().iloc[0])
    out["twfe"] = [beta, se]

    # Какая поправка на малую выборку даёт этот SE: нужно, чтобы не гадать при реализации.
    def dm(v: np.ndarray) -> np.ndarray:
        m = v.reshape(d.i.nunique(), d.t.nunique())
        return (m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + m.mean()).ravel()

    x, y = dm(d.D.to_numpy(float)), dm(d.y.to_numpy(float))
    b = x @ y / (x @ x)
    score = (x * (y - b * x)).reshape(d.i.nunique(), -1).sum(1)
    raw = float(np.sqrt((score**2).sum()) / (x @ x))
    n, G, T = len(d), d.i.nunique(), d.t.nunique()
    out["twfe_cr1"] = {
        "beta": float(b), "se_raw_sandwich": raw,
        "se_G/(G-1)*(N-1)/(N-K), K=1+T": raw * float(np.sqrt(G / (G - 1) * (n - 1) / (n - (1 + T)))),
        "se_G/(G-1)": raw * float(np.sqrt(G / (G - 1))),
        "se_G/(G-1)*(N-1)/(N-K), K=T": raw * float(np.sqrt(G / (G - 1) * (n - 1) / (n - T))),
        "N": n, "G": G, "T": T,
    }
    kw = dict(outcome="y", unit="i", time="t", first_treat="g")
    for name, est in {
        "sun_abraham": dd.SunAbraham(), "imputation_bjs": dd.ImputationDiD(), "two_stage_gardner": dd.TwoStageDiD(),
        "etwfe_wooldridge": dd.WooldridgeDiD(), "stacked": dd.StackedDiD(),
    }.items():
        out[name] = _fit(est, d, kw)
    # С ковариатой lpop есть строки R только для reg; DR и IPW берём из diff-diff, ATT совпадает с csdid до 1e-6.
    lp = pd.read_csv(fetch("mpdta", cache))[["countyreal", "year", "lpop"]].rename(columns={"countyreal": "i", "year": "t"})
    dl = d.merge(lp, on=["i", "t"], validate="one_to_one")
    for m in ("dr", "ipw"):
        out[f"cs_never_{m}_lpop"] = _fit(dd.CallawaySantAnna(control_group="never_treated", estimation_method=m), dl, {**kw, "covariates": ["lpop"]})
    return out


def _fit(est, d, kw) -> object:
    try:
        r = est.fit(d, **kw)
        att, se = getattr(r, "overall_att", getattr(r, "att", None)), getattr(r, "overall_se", getattr(r, "se", None))
        return [float(att), float(se)]
    except Exception as e:  # noqa: BLE001 - причина попадает в результат
        return f"ошибка: {str(e)[:300]}"


def section_did_castle(cache: Path) -> dict:
    import diff_diff as dd
    import numpy as np
    import pyfixest as pf
    from causaldata import castle

    out: dict = {}
    raw = castle.load_pandas().data
    base = raw.assign(y=np.log(raw.homicide), i=raw.sid.astype(int), t=raw.year.astype(int))
    first = base[base.post > 0].groupby("i").t.min()
    kw = dict(outcome="y", unit="i", time="t", first_treat="g")
    for label, shift in {"cohort_first_post_year": 0, "cohort_one_year_earlier": -1}.items():
        d = base[["y", "i", "t"]].copy()
        d["g"] = (d.i.map(first) + shift).fillna(0).astype(int)
        d["D"] = ((d.g > 0) & (d.t >= d.g)).astype(int)
        d = d.reset_index(drop=True)
        f = pf.feols("y ~ D | i + t", data=d, vcov={"CRV1": "i"})
        b = dd.BaconDecomposition().fit(d, **kw)
        out[label] = {
            "cohorts": {int(k): int(v) for k, v in d.drop_duplicates("i").g.value_counts().sort_index().items()},
            "twfe": [float(f.coef().iloc[0]), float(f.se().iloc[0])],
            "cs_never_dr": _fit(dd.CallawaySantAnna(control_group="never_treated"), d, kw),
            "sun_abraham": _fit(dd.SunAbraham(), d, kw),
            "imputation_bjs": _fit(dd.ImputationDiD(), d, kw),
            "two_stage_gardner": _fit(dd.TwoStageDiD(), d, kw),
            "bacon": {k: float(getattr(b, k)) for k in (
                "total_weight_treated_vs_never", "weighted_avg_treated_vs_never", "total_weight_earlier_vs_later",
                "weighted_avg_earlier_vs_later", "total_weight_later_vs_earlier", "weighted_avg_later_vs_earlier")},
        }
    return out


def section_honest(cache: Path) -> dict:
    import numpy as np
    import pandas as pd
    import pyfixest as pf

    raw = pd.read_stata(fetch("ehec", cache), convert_categoricals=False)
    d = raw[(raw.year < 2016) & (raw.yexp2.isna() | (raw.yexp2 != 2015))].copy()
    d["D"] = (d.yexp2 == 2014).astype(int)
    d = d[["dins", "stfips", "year", "D"]].astype({"stfips": int, "year": int, "dins": float}).reset_index(drop=True)
    years = [y for y in sorted(d.year.unique()) if y != 2013]
    for y in years:
        d[f"e{y}"] = ((d.year == y) & (d.D == 1)).astype(int)
    f = pf.feols("dins ~ " + " + ".join(f"e{y}" for y in years) + " | stfips + year", data=d, vcov={"CRV1": "stfips"})
    V = np.asarray(f._vcov)

    # Для сравнения: интервалы RM из diff-diff не учитывают неопределённость максимума до воздействия и уже по ширине, чем в R.
    import diff_diff as dd

    es = dd.CallawaySantAnna(control_group="never_treated", base_period="universal").fit(
        d.assign(g=np.where(d.D == 1, 2014, 0)), outcome="dins", unit="stfips", time="year", first_treat="g").aggregate("event_study")
    plug = {}
    for mbar in (0.5, 1.0, 1.5, 2.0):
        h = dd.compute_honest_did(es, method="relative_magnitude", M=mbar, l_vec=np.array([1.0, 0.0]))
        plug[f"{mbar:g}"] = [float(h.ci_lb), float(h.ci_ub)]
    return {
        "diff_diff_plug_in_RM_2014": plug,
        "event_years": [int(y) for y in years], "rows": len(d), "states": int(d.stfips.nunique()),
        "betahat": [float(v) for v in f.coef()], "se": [float(v) for v in f.se()], "sigma": V.tolist(),
        "published_R_HonestDiD_2014": {
            "relative_magnitudes_C-LF": {"0.5": [0.0241, 0.0673], "1": [0.0171, 0.0720], "1.5": [0.00859, 0.0796], "2": [-0.00107, 0.0883]},
            "smoothness_FLCI": {"0": [0.0259, 0.0607], "0.01": [0.0132, 0.0787], "0.02": [0.00286, 0.0907], "0.03": [-0.00714, 0.101], "0.04": [-0.0171, 0.111], "0.05": [-0.0271, 0.121]},
        },
    }


def _simplex(A, b):
    """Взвешивание доноров: веса >= 0, сумма 1. NNLS с тяжёлой строкой и точное решение на найденном носителе."""
    import numpy as np
    from scipy.optimize import nnls

    s, M = np.abs(A).max(), 1e3
    w, _ = nnls(np.vstack([A / s, M * np.ones(A.shape[1])]), np.append(b / s, M), maxiter=50 * A.shape[1])
    w = w / w.sum()
    on = w > 1e-10
    k = int(on.sum())
    K = np.block([[2 * A[:, on].T @ A[:, on], np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    z = np.linalg.lstsq(K, np.append(2 * A[:, on].T @ b, 1.0), rcond=None)[0][:k]
    if (z >= -1e-12).all():
        w = np.zeros_like(w)
        w[on] = z
    return w


def section_synth(cache: Path) -> dict:
    import diff_diff as dd
    import numpy as np
    import pandas as pd

    d = pd.read_csv(fetch("prop99", cache), sep=";")
    m = d.pivot(index="Year", columns="State", values="PacksPerCapita")
    c, Y0 = m["California"].to_numpy(), m.drop(columns="California").to_numpy()
    names, pre = list(m.columns.drop("California")), np.asarray(m.index < 1989)
    T0, T = int(pre.sum()), len(c)
    out: dict = {"did_2x2": float((c[~pre].mean() - c[pre].mean()) - (Y0[~pre].mean() - Y0[pre].mean()))}

    w = _simplex(Y0[pre], c[pre])
    gap = c - Y0 @ w
    out["sc_outcomes_only"] = {
        "att": float(gap[~pre].mean()), "pre_rmspe": float(np.sqrt((gap[pre] ** 2).mean())), "effect_2000": float(gap[-1]),
        "weights": {n: round(float(v), 6) for n, v in zip(names, w, strict=True) if v > 1e-6},
    }

    def ratio(y, X):
        h = y - X @ _simplex(X[pre], y[pre])
        return float(np.sqrt((h[~pre] ** 2).mean() / (h[pre] ** 2).mean()))

    r0 = ratio(c, Y0)
    R = np.array([r0] + [ratio(Y0[:, j], np.delete(Y0, j, 1)) for j in range(Y0.shape[1])])
    out["placebo_in_space"] = {"rmspe_ratio": r0, "rank": int((R >= r0 - 1e-9).sum()), "units": len(R), "p": float((R >= r0 - 1e-9).mean())}

    def conformal(theta: float) -> float:
        y = c.copy()
        y[T0:] -= theta
        u = y - Y0 @ _simplex(Y0, y)
        s = [float(np.sqrt((np.roll(u, k)[T0:] ** 2).mean())) for k in range(T)]
        return float(np.mean([v >= s[0] - 1e-10 for v in s]))

    out["conformal_moving_block"] = {"p_theta_0": conformal(0.0), "p_theta_-20": conformal(-20.0)}

    tr = d.groupby("State").treated.max()
    d["tr"] = d.State.map(tr)
    r = dd.SyntheticDiD(variance_method="placebo", n_bootstrap=200, seed=1).fit(
        d, outcome="PacksPerCapita", treatment="tr", unit="State", time="Year", post_periods=[int(y) for y in m.index[~pre]])
    donors = d[d.State != "California"]
    post = [int(y) for y in m.index[~pre]]
    plc = np.array([float(dd.SyntheticDiD(variance_method="placebo", n_bootstrap=2, seed=1).fit(
        donors.assign(tr=(donors.State == s).astype(int)), outcome="PacksPerCapita", treatment="tr", unit="State", time="Year", post_periods=post).att)
        for s in names])
    out["sdid"] = {"att": float(r.att), "se_placebo_200_seed1": float(r.se), "se_placebo_all_38_donors": float(plc.std()),
                   "rank_p_all_38_donors": float((np.sum(np.abs(plc) >= abs(r.att)) + 1) / (len(plc) + 1)),
                   "noise_level": float(r.noise_level), "zeta_omega": float(r.zeta_omega),
                   "unit_weights": {str(k): round(float(v), 6) for k, v in r.unit_weights.items() if v > 1e-3},
                   "time_weights": {str(k): round(float(v), 6) for k, v in r.time_weights.items() if v > 1e-3}}
    out["published_sdid_paper_table1"] = {"SDID": [-15.6, 8.4], "SC": [-19.6, 9.9], "DID": [-27.3, 17.7], "MC": [-20.2, 11.5], "DIFP": [-11.1, 9.5]}

    # Насколько ответ классического SC с подбором V зависит от оптимизатора.
    from pysyncon import Dataprep, Synth

    b = pd.read_csv(fetch("basque", cache))
    b = b[b.regionname != "Spain (Espana)"]
    unit = "Basque Country (Pais Vasco)"
    sec = [f"sec.{s}" for s in ("agriculture", "energy", "industry", "construction", "services.venta", "services.nonventa")]
    dp = Dataprep(
        foo=b, predictors=["school.illit", "school.prim", "school.med", "school.high", "invest"], predictors_op="mean",
        time_predictors_prior=range(1964, 1970),
        special_predictors=[("gdpcap", range(1960, 1970), "mean"), *[(s, range(1961, 1970, 2), "mean") for s in sec], ("popdens", [1969], "mean")],
        dependent="gdpcap", unit_variable="regionname", time_variable="year", treatment_identifier=unit,
        controls_identifier=[r for r in b.regionname.unique() if r != unit], time_optimize_ssr=range(1960, 1970))
    rows = []
    for method, init in (("Nelder-Mead", "equal"), ("Nelder-Mead", "ols"), ("BFGS", "equal"), ("BFGS", "ols")):
        s = Synth()
        s.fit(dataprep=dp, optim_method=method, optim_initial=init)
        ww = s.weights()
        rows.append({"optimizer": method, "start": init, "loss_V": round(float(s.loss_V), 6),
                     "att_1975_1997": round(float(s.att(time_period=range(1975, 1998))["att"]), 4),
                     "weights": {k: round(float(v), 3) for k, v in ww[ww > 0.005].items()}})
    out["basque_predictor_sc_by_optimizer"] = rows
    y = b.pivot(index="year", columns="regionname", values="gdpcap")
    p, q = np.asarray(y.index < 1970), np.asarray((y.index >= 1975) & (y.index <= 1997))
    X, z = y.drop(columns=unit), y[unit]
    wb = _simplex(X[p].to_numpy(), z[p].to_numpy())
    g = z.to_numpy() - X.to_numpy() @ wb
    out["basque_outcomes_only"] = {"pre_years": [int(y.index.min()), 1969], "att_1975_1997": float(g[q].mean()), "pre_rmspe": float(np.sqrt((g[p] ** 2).mean())),
                                   "weights": {n: round(float(v), 6) for n, v in zip(X.columns, wb, strict=True) if v > 1e-6}}
    return out


def section_rd_iv(cache: Path) -> dict:
    import pandas as pd
    import statsmodels.formula.api as smf
    from causaldata import close_college
    from linearmodels.iv import IV2SLS
    from rddensity import rddensity
    from rdrobust import rdrobust
    from scipy import stats
    from scipy.optimize import brentq

    out: dict = {}
    s = pd.read_csv(fetch("senate", cache))
    r = rdrobust(y=s.vote, x=s.margin)
    rows = ("conventional", "bias_corrected", "robust")
    out["rd_senate"] = {
        **{k: {"coef": float(r.coef.iloc[i, 0]), "se": float(r.se.iloc[i, 0]), "ci": [float(v) for v in r.ci.iloc[i]]} for i, k in enumerate(rows)},
        "h": float(r.bws.iloc[0, 0]), "b": float(r.bws.iloc[1, 0]), "n": [int(v) for v in r.N], "n_eff": [int(v) for v in r.N_h],
        "settings": "p=1, q=2, треугольное ядро, bwselect=mserd, vce=nn",
    }
    q = rddensity(X=s.margin.dropna().to_numpy())
    out["rddensity_senate"] = {"t_jackknife": float(q.test["t_jk"]), "p_jackknife": float(q.test["p_jk"])}

    c = close_college.load_pandas().data
    X = "exper + black + south + married + smsa"
    ols = smf.ols(f"lwage ~ educ + {X}", c).fit()
    hom = IV2SLS.from_formula(f"lwage ~ 1 + {X} + [educ ~ nearc4]", c).fit(cov_type="unadjusted", debiased=True)
    rob = IV2SLS.from_formula(f"lwage ~ 1 + {X} + [educ ~ nearc4]", c).fit(cov_type="robust")
    fs = smf.ols(f"educ ~ nearc4 + {X}", c).fit()
    fsr = smf.ols(f"educ ~ nearc4 + {X}", c).fit(cov_type="HC1")

    def ar(beta: float, robust: bool) -> float:
        z = c.assign(_y=c.lwage - beta * c.educ)
        m = smf.ols(f"_y ~ nearc4 + {X}", z).fit(cov_type="HC1") if robust else smf.ols(f"_y ~ nearc4 + {X}", z).fit()
        return float(m.tvalues["nearc4"] ** 2)

    b0, k = float(hom.params.educ), len(ols.params)
    crit = {False: float(stats.f.ppf(0.95, 1, len(c) - k)), True: float(stats.chi2.ppf(0.95, 1))}
    def ar_ci(robust: bool) -> list[float]:
        def gap(beta: float) -> float:
            return ar(beta, robust) - crit[robust]

        return [float(brentq(gap, b0 - 1, b0)), float(brentq(gap, b0, b0 + 1))]
    out["card"] = {
        "n": int(ols.nobs), "controls": X, "ols": [float(ols.params.educ), float(ols.bse.educ)],
        "tsls_classic": [b0, float(hom.std_errors.educ)], "tsls_robust": [float(rob.params.educ), float(rob.std_errors.educ)],
        "first_stage_F_classic": float(fs.tvalues["nearc4"] ** 2), "first_stage_F_HC1": float(fsr.tvalues["nearc4"] ** 2),
        "anderson_rubin_ci_classic": ar_ci(False), "anderson_rubin_ci_HC1": ar_ci(True),
    }
    return out


def section_observational(cache: Path) -> dict:
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from causaldata import cps_mixtape, nhefs_complete, nsw_mixtape
    from scipy.optimize import minimize

    out: dict = {}
    n = nsw_mixtape.load_pandas().data
    X = "age + I(age**2) + educ + I(educ**2) + marr + nodegree + black + hisp + re74 + re75"
    m, h2 = smf.ols("re78 ~ treat", n).fit(), smf.ols("re78 ~ treat", n).fit(cov_type="HC2")
    o = pd.concat([n[n.treat == 1], cps_mixtape.load_pandas().data], ignore_index=True)
    out["nsw"] = {
        "n": len(n), "treated": int(n.treat.sum()), "experiment": [float(m.params.treat), float(m.bse.treat)], "experiment_se_HC2": float(h2.bse.treat),
        "experiment_regression_adjusted": float(smf.ols(f"re78 ~ treat + {X}", n).fit().params.treat),
        "cps_controls": int((o.treat == 0).sum()), "cps_naive": float(smf.ols("re78 ~ treat", o).fit().params.treat),
        "cps_ols": float(smf.ols(f"re78 ~ treat + {X}", o).fit().params.treat), "covariates": X,
    }
    # Энтропийная балансировка: задача выпуклая, решение единственное.
    F = np.column_stack([o.age, o.age**2, o.educ, o.educ**2, o.marr, o.nodegree, o.black, o.hisp, o.re74, o.re75]).astype(float)
    t = o.treat.to_numpy() == 1
    Z = (F[~t] - F[t].mean(0)) / F[t].std(0)

    def dual(lam):
        e = Z @ lam
        mx = e.max()
        p = np.exp(e - mx)
        s = p.sum()
        return mx + np.log(s), Z.T @ (p / s)

    sol = minimize(dual, np.zeros(Z.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
    e = Z @ sol.x
    w = np.exp(e - e.max())
    w /= w.sum()
    y = o.re78.to_numpy()
    out["nsw"]["entropy_balancing_att"] = float(y[t].mean() - w @ y[~t])
    out["nsw"]["entropy_balancing_max_imbalance"] = float(np.abs(w @ Z).max())
    out["nsw"]["entropy_balancing_ess"] = float(1 / (w**2).sum())

    h = nhefs_complete.load_pandas().data
    f = "C(sex) + C(race) + age + I(age**2) + C(education) + smokeintensity + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + C(exercise) + C(active) + wt71 + I(wt71**2)"
    a, y = h.qsmk.astype(int).to_numpy(), h.wt82_71.to_numpy(float)
    h = h.assign(_a=a, _y=y)
    p = smf.logit(f"_a ~ {f}", h).fit(disp=0).predict(h).to_numpy()
    def hajek(w1, w0):
        return float((w1 * a * y).sum() / (w1 * a).sum() - (w0 * (1 - a) * y).sum() / (w0 * (1 - a)).sum())
    m1 = smf.ols(f"_y ~ {f}", h[h._a == 1]).fit().predict(h).to_numpy()
    m0 = smf.ols(f"_y ~ {f}", h[h._a == 0]).fit().predict(h).to_numpy()
    psi = m1 - m0 + a * (y - m1) / p - (1 - a) * (y - m0) / (1 - p)
    out["nhefs"] = {
        "n": len(h), "formula": f, "naive": float(y[a == 1].mean() - y[a == 0].mean()), "ipw_hajek_ate": hajek(1 / p, 1 / (1 - p)),
        "overlap_weights_ato": hajek(1 - p, p), "g_formula_ate": float((m1 - m0).mean()), "aipw_ate": [float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(psi)))],
        "propensity_range": [float(p.min()), float(p.max())],
    }
    return out


def section_dml(cache: Path) -> dict:
    import doubleml as dml
    import numpy as np
    from doubleml.datasets import fetch_401K
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    raw = fetch_401K(return_type="DataFrame")
    d = raw.astype("float64")
    x = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
    data = dml.DoubleMLData(d, "net_tfa", "e401", x)
    fold = np.arange(len(d)) % 5
    split = [[(np.where(fold != j)[0], np.where(fold == j)[0]) for j in range(5)]]
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000, tol=1e-10))
    out: dict = {"n": len(d), "covariates": x, "folds": "номер строки % 5", "learners": "LinearRegression; StandardScaler + LogisticRegression(C=1e6)"}
    for name, est in {"plr": dml.DoubleMLPLR(data, LinearRegression(), LinearRegression(), n_folds=5), "irm_ate": dml.DoubleMLIRM(data, LinearRegression(), logit, n_folds=5)}.items():
        est.set_sample_splitting(split)
        est.fit()
        out[name] = [float(est.coef[0]), float(est.se[0])]
    # Те же данные, фолды и модели, но в исходном float32 и без масштабирования: логит останавливается рано.
    trap = dml.DoubleMLIRM(dml.DoubleMLData(raw, "net_tfa", "e401", x), LinearRegression(), LogisticRegression(C=1e6, max_iter=5000), n_folds=5)
    trap.set_sample_splitting(split)
    trap.fit()
    out["trap_float32_unscaled_irm_ate"] = [float(trap.coef[0]), float(trap.se[0])]
    return out


def section_experiments(cache: Path) -> dict:
    import numpy as np
    import tea_tasting as tt
    from causaldata import nsw_mixtape
    from scipy import stats
    from scipy.optimize import brentq
    from sklift.metrics import qini_auc_score, uplift_auc_score
    from statsmodels.stats.power import NormalIndPower, TTestIndPower

    n = nsw_mixtape.load_pandas().data
    d = n[["re78", "re75", "educ"]].assign(variant=n.treat.astype(int), user=np.arange(len(n))).reset_index(drop=True)
    res = tt.Experiment(mean=tt.Mean("re78"), cuped=tt.Mean("re78", covariate="re75"), ratio=tt.RatioOfMeans("re78", "educ")).analyze(d)
    out: dict = {k: {f: float(v) for f, v in res[k]._asdict().items() if isinstance(v, (int, float))} for k in ("mean", "cuped", "ratio")}
    out["sample_size_per_group_d0.1_a0.05_p0.8"] = {
        "normal": float(NormalIndPower().solve_power(effect_size=0.1, alpha=0.05, power=0.8)), "t": float(TTestIndPower().solve_power(effect_size=0.1, alpha=0.05, power=0.8))}
    # Интервал Филлера для относительного эффекта: все r, при которых |mt - r*mc| <= t * se(r). Welch, границы ищем корнями.
    a, b = d.loc[d.variant == 1, "re78"], d.loc[d.variant == 0, "re78"]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    q = stats.t.ppf(0.975, (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)))
    def gap(r):
        return abs(a.mean() - r * b.mean()) - q * (va + r * r * vb) ** 0.5
    mid = a.mean() / b.mean()
    out["mean_rel_fieller_welch"] = [float(brentq(gap, 0, mid)) - 1, float(brentq(gap, mid, 5 * mid)) - 1]
    out["srm_50000_vs_50700"] = float(stats.chisquare([50000, 50700]).pvalue)
    yb, tr, score = (n.re78 > 0).astype(int).to_numpy(), n.treat.astype(int).to_numpy(), -n.re75.to_numpy(float)
    out["uplift_nsw_score_minus_re75"] = {"qini_auc_sklift": float(qini_auc_score(yb, score, tr)), "uplift_auc_sklift": float(uplift_auc_score(yb, score, tr))}
    return out


def section_sensitivity(cache: Path) -> dict:
    import sensemakr as smkr
    import statsmodels.formula.api as smf

    d = smkr.load_darfur()
    m = smf.ols("peacefactor ~ directlyharmed + age + farmer_dar + herder_dar + pastvoted + hhsize_darfur + female + village", d).fit()
    s = smkr.Sensemakr(m, "directlyharmed")
    # Границы по ковариате female считаем по формулам Cinelli & Hazlett (2020):
    # PySensemakr 0.0.8 на pandas 3 падает с KeyError. Результат сверен с таблицей в README пакета.
    q = smf.ols("directlyharmed ~ age + farmer_dar + herder_dar + pastvoted + hhsize_darfur + female + village", d).fit()
    def pr2(t, df):
        return t * t / (t * t + df)
    est, se, df = m.params.directlyharmed, m.bse.directlyharmed, m.df_resid
    rd, ry = pr2(q.tvalues.female, q.df_resid), pr2(m.tvalues.female, df)
    bounds = []
    for k in (1, 2, 3):
        r2dz = k * rd / (1 - rd)
        r2zx = k * rd**2 / ((1 - k * rd) * (1 - rd))
        r2yz = ((k**0.5 + r2zx**0.5) / (1 - r2zx) ** 0.5) ** 2 * ry / (1 - ry)
        adj = est - se * (r2yz * r2dz / (1 - r2dz) * df) ** 0.5
        adj_se = se * ((1 - r2yz) / (1 - r2dz) * df / (df - 1)) ** 0.5
        bounds.append({"k": k, "r2dz_x": float(r2dz), "r2yz_dx": float(r2yz), "adjusted_estimate": float(adj), "adjusted_se": float(adj_se), "adjusted_t": float(adj / adj_se)})
    def ev(rr):
        return float(rr + (rr * (rr - 1)) ** 0.5)
    return {
        "darfur": {k: float(v) for k, v in s.sensitivity_stats.items() if isinstance(v, (int, float))},
        "darfur_bounds_female": bounds,
        "evalue": {"rr_3.9": ev(3.9), "ci_lower_1.8": ev(1.8)},
    }


def section_timeseries(cache: Path) -> dict:
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm

    d = pd.read_csv(fetch("prop99", cache), sep=";")
    m = d.pivot(index="Year", columns="State", values="PacksPerCapita")
    y, x, pre = m["California"].to_numpy(), m.drop(columns="California").mean(axis=1).to_numpy(), np.asarray(m.index < 1989)
    t = np.arange(len(y), dtype=float)
    X = np.column_stack([np.ones_like(t), t, (~pre).astype(float), np.where(pre, 0.0, t - pre.sum())])
    its = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": True})
    uc = sm.tsa.UnobservedComponents(y[pre], level="llevel", exog=x[pre]).fit(disp=0, maxiter=500)
    fc = uc.get_forecast(int((~pre).sum()), exog=x[~pre][:, None])
    return {
        "segmented_ols_hac2": {"columns": ["const", "t", "level_change", "slope_change"], "coef": its.params.tolist(), "se": its.bse.tolist()},
        "local_level_with_donor_mean": {"params": dict(zip(uc.param_names, [float(v) for v in uc.params], strict=True)), "loglike": float(uc.llf),
                                        "att_mean": float((y[~pre] - fc.predicted_mean).mean()), "forecast_se_last": float(fc.se_mean[-1])},
    }


def section_datasets(cache: Path) -> dict:
    """Файлы по ссылкам и данные из пакетов - одно и то же. Категории Stata сравниваем по меткам, а не по кодам."""
    import causaldata
    import numpy as np
    import pandas as pd
    import sensemakr
    from doubleml.datasets import fetch_401K

    packaged = {n: getattr(causaldata, n).load_pandas().data for n in ("castle", "close_college", "nsw_mixtape", "cps_mixtape", "nhefs_complete")}
    packaged |= {"darfur": sensemakr.load_darfur(), "sipp1991": fetch_401K(return_type="DataFrame")}
    out = {}
    for name, ref in packaged.items():
        path = fetch(name, cache)
        d = pd.read_csv(path) if path.suffix == ".csv" else pd.read_stata(path)
        same = len(d) == len(ref)
        for c in ref.columns:
            a, b = pd.to_numeric(d[c].astype(str), errors="coerce"), pd.to_numeric(ref[c].astype(str), errors="coerce")
            text = a.isna() & b.isna()
            words = [x[c][text].astype(object).where(x[c][text].notna(), "").to_numpy() for x in (d, ref)]
            same &= bool(np.allclose(a[~text], b[~text], rtol=1e-6, atol=1e-9)) and bool((words[0] == words[1]).all())
        out[name] = {"rows": len(d), "columns": len(d.columns), "same_as_package": same}
    for name in ("mpdta", "prop99", "basque", "senate", "ehec"):
        path = fetch(name, cache)
        d = pd.read_stata(path) if path.suffix == ".dta" else pd.read_csv(path, sep=";" if name == "prop99" else ",")
        out[name] = {"rows": len(d), "columns": len(d.columns)}
    return out


def _spending_bounds(spend, looks: int = 5, points: int = 4001) -> list[float]:
    """Групповые границы для равных взглядов: рекурсия по плотности накопленной статистики, выход возможен в обе стороны."""
    import numpy as np
    from scipy import stats
    from scipy.optimize import brentq

    t = np.arange(1, looks + 1) / looks
    step = np.diff(np.r_[0, [spend(x) for x in t]])
    out, grid, mass = [], np.zeros(1), np.ones(1)
    for k in range(looks):
        dt = (t[k] - (t[k - 1] if k else 0)) ** 0.5
        c = brentq(lambda z: (mass * stats.norm.sf((z * t[k] ** 0.5 - grid) / dt)).sum() - step[k], 0.5, 9)  # noqa: B023 - вызывается сразу
        out.append(float(c))
        new = np.linspace(-c * t[k] ** 0.5, c * t[k] ** 0.5, points)
        width = np.full(points, new[1] - new[0])
        width[[0, -1]] /= 2
        mass = (stats.norm.pdf((new[:, None] - grid[None]) / dt) / dt * mass[None]).sum(1) * width
        grid = new
    return out


def section_formulas(cache: Path) -> dict:
    """Числа, которые считаются по формуле из статьи: пакета-эталона для них нет."""
    import itertools
    import math
    from statistics import NormalDist

    # Доверительная последовательность, arXiv:2103.06476: полуширина при sd = 1, alpha = 0.05, настройка на n = 1000.
    alpha, planned = 0.05, 1000
    rho2 = (-2 * math.log(alpha) + math.log(-2 * math.log(alpha) + 1)) / planned
    cs = {str(n): math.sqrt(2 * (n * rho2 + 1) / (n * n * rho2) * math.log(math.sqrt(n * rho2 + 1) / alpha)) for n in (100, 1000, 5000)}

    # Выручка = клики * CTR * CPC, было 1000 * 0.02 * 5, стало 1200 * 0.018 * 5.5.
    v0, v1 = (1000, 0.02, 5.0), (1200, 0.018, 5.5)
    t0, t1 = math.prod(v0), math.prod(v1)
    log_mean = (t1 - t0) / math.log(t1 / t0)
    def total(done):
        return math.prod(v1[i] if i in done else v0[i] for i in range(3))
    perms = list(itertools.permutations(range(3)))
    shapley = [sum(total(set(p[: p.index(i) + 1])) - total(set(p[: p.index(i)])) for p in perms) / len(perms) for i in range(3)]

    # Два сегмента: доли 0.6/0.4 -> 0.4/0.6, уровни 0.10/0.30 -> 0.11/0.29.
    w0, w1, r0, r1 = (0.6, 0.4), (0.4, 0.6), (0.10, 0.30), (0.11, 0.29)
    rate = sum((b - a) * (x + y) / 2 for a, b, x, y in zip(r0, r1, w0, w1, strict=True))
    mix = sum((y - x) * (a + b) / 2 for a, b, x, y in zip(r0, r1, w0, w1, strict=True))
    return {
        "confidence_sequence_half_width": cs,
        # Лан-ДеМетс, 5 равных взглядов, 0.025 на каждую сторону, как в gsDesign.
        "lan_demets_five_looks": {
            "obrien_fleming": _spending_bounds(lambda u: 2 - 2 * NormalDist().cdf(NormalDist().inv_cdf(1 - 0.0125) / u**0.5)),
            "pocock": _spending_bounds(lambda u: 0.025 * math.log(1 + (math.e - 1) * u)),
        },
        "lmdi": {"before": t0, "after": t1, "contributions": [log_mean * math.log(b / a) for a, b in zip(v0, v1, strict=True)]},
        "shapley_product": shapley,
        "kitagawa": {"rate": round(rate, 15), "mix": round(mix, 15)},
    }


SECTIONS = {k.removeprefix("section_"): v for k, v in list(globals().items()) if k.startswith("section_")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(".golden-cache"))
    ap.add_argument("--out", type=Path, default=Path("research/golden/golden.json"))
    ap.add_argument("--section", choices=sorted(SECTIONS))
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.section:
        json.dump(SECTIONS[a.section](a.cache), sys.stdout, ensure_ascii=False)
        return
    for name in DATASETS:
        fetch(name, a.cache)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "NUMBA_NUM_THREADS": "2"}

    def run(name: str) -> tuple[str, object]:
        p = subprocess.run([sys.executable, "-I", __file__, "--section", name, "--cache", str(a.cache)], capture_output=True, text=True, env=env, timeout=170)
        if p.returncode:
            return name, {"ошибка": p.stderr[-1500:]}
        return name, json.loads(p.stdout[p.stdout.index("{"):])

    with ThreadPoolExecutor(5) as ex:
        values = dict(ex.map(run, SECTIONS))
    pk = [line.split("==")[0] for line in (Path(__file__).parent / "requirements.txt").read_text().splitlines() if "==" in line]
    meta = {"python": platform.python_version(), "packages": {p: md.version(p) for p in pk}, "datasets": {k: {"url": u, "sha256": s} for k, (u, s) in DATASETS.items()}}
    a.out.write_text(json.dumps({"meta": meta, "values": values}, ensure_ascii=False, indent=1) + "\n")
    bad = [k for k, v in values.items() if "ошибка" in v]
    print("секции:", ", ".join(values), "| с ошибками:", bad or "нет")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
