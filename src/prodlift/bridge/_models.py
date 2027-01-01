"""Lazy package loading and marginal inference shared by CATE adapters."""

from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from importlib.metadata import version
from typing import Any

import numpy as np

from ..core.contracts import CrossSection
from ..core.errors import MissingExtra, invalid_field
from ..core.i18n import tr
from ..core.registry import lookup
from ..uplift.learner import _shared
from ..uplift.model import UpliftModel, Vector


def require(package: str, install: str) -> Any:
    try:
        return import_module(package)
    except (ImportError, OSError) as exc:
        raise MissingExtra(tr("bridge.missing", package=package, install=install)) from exc


def metadata(package: str) -> dict[str, str]:
    return {"package": package, "package_version": version(package)}


def fit_model(
    cs: CrossSection,
    name: str,
    seed: int,
    folds: int,
    repeats: int,
    fit: Callable[[Vector, Vector, Vector], Callable[[Vector], Vector]],
) -> UpliftModel:
    if not cs.covariates or cs.weight or {cs.treatment, cs.outcome}.intersection(cs.covariates):
        raise invalid_field("covariates / weight")
    ate, _, scores, oof = _shared(cs, None, None, folds, repeats, 0.01, seed, 0.95)
    data = cs.data.loc[np.isfinite(oof)]
    x = data[list(cs.covariates)].to_numpy(float, copy=True)
    predict = fit(
        x,
        data[cs.treatment].to_numpy(float, copy=True),
        data[cs.outcome].to_numpy(float, copy=True),
    )
    package, kind = name.split(".")
    spec = lookup("bridge." + name)
    effect = replace(ate, meta={**ate.meta, **metadata(package), "kind": kind, "tier": spec.tier})
    return UpliftModel.from_fit(cs, scores, effect, spec, predict, oof_scores=oof)
