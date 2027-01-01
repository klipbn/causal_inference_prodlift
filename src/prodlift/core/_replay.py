"""Shared panel estimator validation and historical assignment sampling."""

from collections.abc import Mapping
from inspect import signature
from itertools import combinations, product
from math import comb
from typing import Any

import numpy as np

from . import registry
from ._panel import PanelArrays
from .contracts import Panel
from .errors import DataProblem
from .i18n import tr

Units = tuple[int, ...]
Job = tuple[int, Units, int]


def _schedule(n: int, k: int, starts: range, limit: int, seed: int) -> list[Job]:
    rng = np.random.default_rng(seed)
    if len(starts) * comb(n, k) <= limit:
        pairs = list(product(starts, combinations(range(n), k)))
    else:
        # Draw unique assignments without materializing a combinatorial grid.
        seen: dict[tuple[int, Units], None] = {}
        while len(seen) < limit:
            pre = starts[int(rng.integers(len(starts)))]
            ids = tuple(sorted(rng.choice(n, k, replace=False).tolist()))
            seen[pre, ids] = None
        pairs = list(seen)
    return [(p, u, int(rng.integers(2**32))) for p, u in pairs]


def _estimator(method: str, params: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    spec = registry.lookup(method)
    if spec.kind != "estimator" or spec.needs not in (Panel, PanelArrays):
        raise DataProblem(tr("registry.replay", id=method))
    options = dict(params or {})
    sig = signature(registry._functions[method])
    try:
        sig.bind(None, **options)
    except TypeError as exc:
        raise DataProblem(tr("registry.replay", id=method)) from exc
    return options, "seed" in sig.parameters and "seed" not in options
