"""Shared prediction and evaluation boundary for uplift estimators."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.i18n import tr
from ..core.registry import MethodSpec

Vector = NDArray[np.float64]


def _rows(cs: CrossSection) -> NDArray[np.uint64]:
    cols = [*sorted(cs.covariates), cs.treatment, cs.outcome]
    if not cs.treatment:
        raise invalid_field("treatment")
    frame = cs.data[cols].astype(float)
    return np.asarray(pd.util.hash_pandas_object(frame, index=False), dtype=np.uint64)


@dataclass(frozen=True)
class UpliftModel:
    """CATE predictor with training-order AIPW scores and marginal inference.

    scores decompose the median AIPW estimate for description only.
    Their mean equals the estimate. A zero contribution from trimming
    does not imply zero treatment effect. effect.meta["score_trimmed"]
    maps central split IDs (strings) to excluded zero-based row positions.
    Use oof_scores for training and as evaluation pseudo-outcomes for
    independently trained policies. They average all splits without
    outcome-based selection. Any trim makes oof_scores NaN for that row. Evaluate predict
    on fresh observations. Row hashes detect exact copies even
    after reindexing, but cannot distinguish identical observations.
    """

    scores: Vector
    oof_scores: Vector
    effect: Effect
    spec: MethodSpec
    covariates: tuple[str, ...]
    _predict: Callable[[Vector], Vector]
    _training: NDArray[np.uint64]

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        return tr("summary.model", lang, n=len(self.scores)) + " " + self.effect.summary(lang)

    @property
    def meta(self) -> Mapping[str, Any]:
        """Metadata of the marginal estimate and its fitted predictor."""
        return self.effect.meta

    @classmethod
    def from_fit(
        cls,
        cs: CrossSection,
        scores: Vector,
        effect: Effect,
        spec: MethodSpec,
        predict: Callable[[Vector], Vector],
        *,
        oof_scores: Vector,
    ) -> "UpliftModel":
        """Wrap a fitted array predictor, including optional bridge models."""

        def snapshot(source: Vector) -> Vector:
            values = np.array(source, dtype=float, copy=True)
            if values.shape != (len(cs.data),):
                raise invalid_field("scores")
            values.setflags(write=False)
            return values

        return cls(
            snapshot(scores), snapshot(oof_scores), effect, spec, cs.covariates, predict, _rows(cs)
        )

    def overlaps(self, cs: CrossSection) -> bool:
        """Check for any shared training row, ignoring the frame index."""
        if set(cs.covariates) != set(self.covariates):
            raise invalid_field("covariates")
        return bool(np.isin(_rows(cs), self._training).any())

    def predict(self, X: ArrayLike | pd.DataFrame) -> Vector:
        """Predict on a frame by name or a matrix in training feature order."""
        try:
            x = np.array(
                X[list(self.covariates)] if isinstance(X, pd.DataFrame) else X,
                dtype=float,
                copy=True,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise invalid_field("X") from exc
        if x.ndim != 2 or x.shape[1] != len(self.covariates) or not np.isfinite(x).all():
            raise invalid_field("X")
        out = np.asarray(self._predict(x), dtype=float)
        if out.shape != (len(x),) or not np.isfinite(out).all():
            raise invalid_field("predict")
        return out
