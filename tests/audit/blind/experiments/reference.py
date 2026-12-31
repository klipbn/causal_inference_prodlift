"""Direct calculations for the two trial tables."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erfc


def experiments(
    d: pd.DataFrame, t: np.ndarray, exposure: np.ndarray, groups: np.ndarray
) -> dict[str, list[float]]:
    y = d.re78.to_numpy(float)
    x = d.re75.to_numpy(float)
    denominator = d.educ.to_numpy(float)

    def difference(v: np.ndarray) -> float:
        return v[t].mean() - v[~t].mean()

    effect = difference(y)
    welch = np.sqrt(sum(v.var(ddof=1) / len(v) for v in (y[t], y[~t])))
    ratios = [y[m].sum() / denominator[m].sum() for m in (t, ~t)]
    centered = x - x.mean()
    slope = (centered @ (y - y.mean())) / (centered @ centered)

    # Contribution to the treatment coefficient from each OLS residual.
    influence = np.empty_like(y)
    for mask, sign in [(t, 1), (~t, -1)]:
        influence[mask] = sign * (y[mask] - y[mask].mean()) / mask.sum()
    sums = np.bincount(pd.factorize(groups)[0], weights=influence)
    g, n = len(sums), len(y)
    correction = g * (n - 1) / ((g - 1) * (n - 2))
    return {
        "experiment.mean": [effect, welch],
        "experiment.ratio": [ratios[0] - ratios[1]],
        "experiment.cuped": [effect - slope * difference(x)],
        "experiment.cace": [effect / difference(exposure)],
        "experiment.cluster": [effect, np.sqrt(correction * (sums @ sums))],
    }


def uplift(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> list[float]:
    def excess(rank: np.ndarray, qini: bool) -> float:
        order = np.argsort(-rank, kind="stable")
        end = np.r_[np.diff(rank[order]) != 0, True]
        k = np.arange(1, len(y) + 1)[end]
        nt = t[order].cumsum()[end]
        nc = k - nt
        rt = (y & t)[order].cumsum()[end]
        rc = (y & ~t)[order].cumsum()[end]
        rates = rt / np.maximum(nt, 1) - rc / np.maximum(nc, 1)
        gain = rates * (nt if qini else k)
        widths = np.diff(np.r_[0, k])
        area = widths @ (gain + np.r_[0, gain[:-1]]) / 2
        return area - k[-1] * gain[-1] / 2

    ideal_q = y.astype(int) * (2 * t.astype(int) - 1)
    secondary = y if (y & ~t).sum() > (~y & t).sum() else t
    ideal_u = 2 * (y == t) + secondary
    return [excess(score, q) / excess(ideal, q) for q, ideal in [(True, ideal_q), (False, ideal_u)]]


def calculate(folder: Path) -> dict[str, list[float]]:
    d = pd.read_csv(folder / "nsw_mixtape.csv", encoding="utf-8", float_precision="round_trip")
    t = d.treat.to_numpy() != 0
    result = experiments(d, t, t, np.arange(len(d)))
    counts = np.array([50000, 50700])
    statistic = ((counts - counts.mean()) ** 2).sum() / counts.mean()
    result["design.srm"] = [erfc(np.sqrt(statistic / 2))]
    result["uplift.qini"] = uplift(d.re78.to_numpy() > 0, t, -d.re75.to_numpy(float))
    other = pd.read_csv(folder / "other_trial.csv", encoding="utf-8", float_precision="round_trip")
    estimates = experiments(
        other, other.treat.to_numpy() != 0, other.exposed.to_numpy(float), other.group.to_numpy()
    )
    result.update({"other:" + key: values for key, values in estimates.items()})
    return {key: list(map(float, values)) for key, values in result.items()}
