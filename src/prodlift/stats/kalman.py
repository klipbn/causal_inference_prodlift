"""Gaussian structural series with diffuse initial states."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cholesky_banded, solve_banded
from scipy.optimize import minimize

from prodlift.core.errors import invalid_data

_Array = NDArray[np.float64]


def _design(X: ArrayLike | None, n: int) -> _Array:
    if X is None:
        return np.empty((n, 0))
    x = np.asarray(X, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise invalid_data("X")
    return x


@dataclass(frozen=True)
class StateSpaceFit:
    """Likelihood, disturbance variances, regression coefficients and next prior."""

    loglike: float
    params: dict[str, float]
    _state: _Array
    _cov: _Array
    _transition: _Array
    _noise: _Array
    _obs: _Array
    _beta: _Array

    def mean_se(self, h: int) -> float:
        """Conditional SE of the forecast average, including cross-horizon covariance."""
        if not isinstance(h, (int, np.integer)) or h < 1:
            raise invalid_data("h")
        loading = self._obs.copy()
        variance = h * self.params["sigma2.irregular"]
        # Each innovation contributes to all subsequent observations.
        for _ in range(h - 1):
            variance += float(loading @ self._noise @ loading)
            loading = self._obs + loading @ self._transition
        variance += float(loading @ self._cov @ loading)
        return float(np.sqrt(max(variance, 0))) / h

    def forecast(self, h: int, X: ArrayLike | None = None) -> tuple[_Array, _Array]:
        """Return observation means and standard errors conditional on fitted parameters."""
        if not isinstance(h, (int, np.integer)) or h < 1:
            raise invalid_data("h")
        x = _design(X, h)
        if x.shape[1] != len(self._beta):
            raise invalid_data("X")
        a, p, t, z = self._state, self._cov, self._transition, self._obs
        mean = x @ self._beta
        var = np.empty(h)
        for i in range(h):
            mean[i] += z @ a
            var[i] = z @ p @ z + self.params["sigma2.irregular"]
            a, p = t @ a, t @ p @ t.T + self._noise
        return mean, np.sqrt(np.maximum(var, 0))


@dataclass
class _Model:
    t: _Array
    z: _Array
    data: _Array
    indices: list[int]

    def noise(self, v: _Array) -> _Array:
        q = np.zeros_like(self.t)
        q[self.indices, self.indices] = v[1:]
        return q

    def filter(self, v: _Array) -> tuple[_Array, float, _Array, _Array]:
        """Propagate diffuse and finite covariance terms separately."""
        t, z = self.t, self.z
        d = len(z)
        a = np.zeros((d, self.data.shape[1]))
        p = np.zeros_like(t)
        diffuse = np.eye(d)
        rank = d
        q = self.noise(v)
        innovations = []
        logdet = 0.0
        for row in self.data:
            if not np.isnan(row[0]):
                residual = row - z @ a
                u = p @ z
                f = z @ u + v[0]
                if rank and (inf := z @ diffuse @ z) > 1e-9:
                    k = diffuse @ z / inf
                    diffuse -= inf * np.outer(k, k)
                    rank -= 1
                    p += f * np.outer(k, k) - np.outer(k, u) - np.outer(u, k)
                else:
                    if f <= 0:
                        raise np.linalg.LinAlgError
                    k = u / f
                    p -= np.outer(k, u)
                    innovations.append(residual / np.sqrt(f))
                    logdet += np.log(f)
                a += np.outer(k, residual)
            a, p = t @ a, t @ p @ t.T + q
            if rank:
                diffuse = t @ diffuse @ t.T
        if rank:
            raise invalid_data("season")
        return np.asarray(innovations), float(logdet), a, p

    def whiten(self, v: _Array) -> tuple[_Array, float]:
        if len(self.z) > 1:
            e, ld, _, _ = self.filter(v)
            return e, ld
        # Differencing eliminates the initial level. Adjacent differences
        # share one measurement error with opposite signs.
        idx = np.flatnonzero(~np.isnan(self.data[:, 0]))
        gaps = np.diff(idx)
        band = np.full((2, len(gaps)), -v[0])
        band[0] = gaps * v[1] + 2 * v[0]
        chol = cholesky_banded(band, lower=True)
        e = solve_banded((1, 0), chol, np.diff(self.data[idx], axis=0))
        return e, float(2 * np.log(chol[0]).sum())

    def profile(self, v: _Array) -> tuple[float, float, _Array]:
        e, ld = self.whiten(v)
        y, x = e[:, 0], e[:, 1:]
        beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        if rank < x.shape[1]:
            raise invalid_data("X")
        scale = float(np.mean((y - x @ beta) ** 2))
        if scale <= 0:
            raise invalid_data("y")
        return (
            float(0.5 * (len(e) * (1 + np.log(2 * np.pi * scale)) + ld)),
            scale,
            np.asarray(beta, dtype=np.float64),
        )

    def estimate(self) -> _Array:
        """Profile out regression and scale, allowing exact variance boundaries."""
        n = len(self.indices) + 1

        def objective(v: _Array) -> float:
            if not v.any():
                return 1e30
            try:
                return self.profile(v)[0]
            except np.linalg.LinAlgError:
                return 1e30

        starts = [np.ones(n), *[0.1 + row for row in np.eye(n)]]
        candidates = [*np.eye(n), *starts]
        for start in starts:
            result = minimize(objective, start, method="L-BFGS-B", bounds=[(0.0, 1.0)] * n)
            candidates.append(result.x)
        return min(candidates, key=objective)


def fit(
    y: ArrayLike, X: ArrayLike | None = None, *, level: str = "local", season: int | None = None
) -> StateSpaceFit:
    """Fit a local level or local linear trend by Gaussian maximum likelihood.

    The observation adds level, dummy seasonal, X beta and independent noise.
    Level and optional slope follow random walks with independent innovations,
    with lagged slope added to level. Seasonal sums are white noise. Diffuse
    updates initialize unknown states without scoring their observations.
    See Brodersen et al. (2015), arXiv:1506.00356, section 2.

    Parameters
    ----------
    y : array-like
        Equally spaced observations. NaN skips the measurement update.
    X : array-like, optional
        Fixed finite predictors without an intercept.
    level : {"local", "trend", "fixed"}
        Include a stochastic slope with "trend".
    season : int, optional
        Period of the seasonal component, at least two.

    Examples
    --------
    >>> fit([1, 2, 3, 4]).forecast(2)[0].tolist()
    [4.0, 4.0]
    """
    values = np.asarray(y, dtype=float)
    if values.ndim != 1 or np.isinf(values).any() or level not in ("local", "trend", "fixed"):
        raise invalid_data("y, level")
    if season is not None and (not isinstance(season, (int, np.integer)) or season < 2):
        raise invalid_data("season")
    x = _design(X, len(values))
    base = 2 if level == "trend" else 1
    d = base + (season or 1) - 1
    if np.isfinite(values).sum() <= d + x.shape[1]:
        raise invalid_data("y, X, season")
    t, z, names, indices = _state_matrices(d, base, level, season)
    model = _Model(t, z, np.column_stack((values, x)), indices)
    v = np.array([1.0, 0.0]) if level == "fixed" and not season else model.estimate()
    loss, scale, beta = model.profile(v)
    _, _, a, p = model.filter(v)
    params = {k: float(s) for k, s in zip(names, v * scale, strict=True)}
    params.update({f"beta.x{i}": float(b) for i, b in enumerate(beta, 1)})
    return StateSpaceFit(
        -loss, params, a[:, 0] - a[:, 1:] @ beta, p * scale, t, model.noise(v * scale), z, beta
    )


def _state_matrices(
    d: int, base: int, level: str, season: int | None
) -> tuple[_Array, _Array, list[str], list[int]]:
    t = np.eye(d)
    z = np.zeros(d)
    z[0] = 1
    names = ["sigma2.irregular", "sigma2.level"]
    indices = list(range(base))
    if base == 2:
        t[0, 1] = 1
        names.append("sigma2.trend")
    if season:
        t[base:, base:] = np.eye(season - 1, k=-1)
        t[base, base:] = -1
        z[base] = 1
        indices.append(base)
        names.append("sigma2.seasonal")
    if level == "fixed" and season:
        indices.remove(0)
        names.remove("sigma2.level")
    return t, z, names, indices
