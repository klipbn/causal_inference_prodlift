"""Honest CausalML tree adapter."""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.contracts import CrossSection
from ..core.errors import invalid_field
from ..core.registry import method
from ..uplift.model import UpliftModel, Vector
from ._models import fit_model, require


@method(
    id="bridge.causalml.tree",
    needs=CrossSection,
    kind="model",
    tier="validated",
    coverage=("test_uplift.py::test_interval",),
    assumptions=("random_assignment", "overlap"),
    references=("doi:10.1073/pnas.1510489113",),
)
def tree(
    cs: CrossSection, *, seed: int = 0, folds: int = 5, repeats: int = 5, **params: Any
) -> UpliftModel:
    """Estimate leaf contrasts on honest splits under exchangeability and overlap.

    Use randomized assignment for unadjusted within-leaf differences.
    Marginal inference uses separate cross-fitted AIPW.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(x=range(800),d=[0,1]*400,y=[1,2]*400))
    >>> tree(CrossSection(df,"y","d",("x",))).predict(df).shape
    (800,)
    """
    require("causalml", "causalml>=0.18")
    cls = require("causalml.inference.tree", "causalml>=0.18").CausalTreeRegressor
    if {"random_state", "control_name", "honesty"} & params.keys():
        raise invalid_field("seed / control_name / honesty")

    def fit(x: Vector, d: Vector, y: Vector) -> Callable[[Vector], Vector]:
        model = cls(random_state=seed, honesty=True, **params)
        model.fit(x, treatment=d, y=y)
        return lambda z: np.asarray(model.predict(z), dtype=float).reshape(-1)

    return fit_model(cs, "causalml.tree", seed, folds, repeats, fit)


__all__ = ["tree"]
