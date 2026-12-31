"""Bayesian causal forest adapter."""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.contracts import CrossSection
from ..core.errors import invalid_field
from ..core.registry import method
from ..uplift.model import UpliftModel, Vector
from ._models import fit_model, require


@method(
    id="bridge.stochtree.bcf",
    needs=CrossSection,
    kind="model",
    tier="validated",
    coverage=("test_uplift.py::test_interval",),
    assumptions=("exchangeability", "overlap"),
    references=("arXiv:1706.09523",),
)
def bcf(
    cs: CrossSection, *, seed: int = 0, folds: int = 5, repeats: int = 5, **params: Any
) -> UpliftModel:
    """Fit Y = mu(X,p) + D tau(X) + error assuming exchangeability and overlap.

    Predict posterior mean CATE. Marginal inference uses separate AIPW.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(x=range(200),d=[0,1]*100,y=[1,2]*100))
    >>> bcf(CrossSection(df,"y","d",("x",))).predict(df).shape
    (200,)
    """
    cls = require("stochtree", "stochtree>=0.4.5").BCFModel
    general = dict(params.pop("general_params", {}))
    if "random_seed" in general or "propensity_train" in params:
        raise invalid_field("seed / propensity_train")

    def fit(x: Vector, d: Vector, y: Vector) -> Callable[[Vector], Vector]:
        model = cls()
        model.sample(x, d, y, general_params={**general, "random_seed": seed}, **params)

        def predict(z: Vector) -> Vector:
            tau = model.predict(z, np.ones(len(z)), type="mean", terms="cate")
            return np.asarray(tau, dtype=float).reshape(-1)

        return predict

    return fit_model(cs, "stochtree.bcf", seed, folds, repeats, fit)


__all__ = ["bcf"]
