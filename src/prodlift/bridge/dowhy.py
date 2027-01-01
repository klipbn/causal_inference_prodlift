"""DoWhy permutation diagnostics and graphical change attribution."""

import random
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from ..core.checks import Check
from ..core.contracts import CrossSection
from ..core.effect import Effect
from ..core.errors import invalid_field
from ..core.registry import method, rerun
from ..dag import Graph
from ..explain import Contributions
from ..explain._common import frame
from ..refute import RefutationReport
from ._models import metadata, require

_EXTRA = "prodlift[graph]"


@method(
    id="bridge.dowhy.refute",
    needs=Effect,
    kind="diagnostic",
    assumptions=("exchangeable_assignment",),
    references=("https://www.pywhy.org/dowhy/",),
)
def refute(
    effect: Effect,
    data: CrossSection,
    *,
    seed: int = 0,
    models: Mapping[str, Any] | None = None,
) -> RefutationReport:
    """Compare zero with 100 treatment permutations via DoWhy's percentile test.

    Replay the original estimator, with client models passed again in models.
    Requires exchangeable binary assignment.
    A centered placebo distribution cannot establish identification.

    Examples
    --------
    >>> from prodlift import obs
    >>> df = pd.DataFrame(dict(x=range(200),d=[0,1]*100,y=[1,2]*100))
    >>> cs = CrossSection(df,"y","d",("x",))
    >>> refute(obs.aipw(cs),cs).meta["package"]
    'dowhy'
    """
    require("dowhy", _EXTRA)
    api = require("dowhy.causal_refuter", _EXTRA)
    d = data.treatment
    if not d or data.cluster or effect.outcome != data.outcome or set(data.data[d]) != {0, 1}:
        raise invalid_field("outcome / treatment / cluster")
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(100):
        df = data.data.copy()
        df[d] = rng.permutation(df[d])
        trial = rerun(effect, replace(data, data=df), **(models or {}))
        samples.append(trial.absolute.value)
    if not np.isfinite(samples).all():
        raise invalid_field("placebo")
    null = require("dowhy.causal_estimator", _EXTRA).CausalEstimate(
        data.data, [d], [data.outcome], 0.0, None, effect.method, 0, 1
    )
    result = api.test_significance(null, samples)
    p = float(result["p_value"])
    check = Check("bridge.placebo", "warn" if p < 0.05 else "pass", False, p, 0.05)
    return RefutationReport((check,), metadata("dowhy"))


def _model(gcm: Any, graph: Graph, data: pd.DataFrame) -> Any:
    dag = require("networkx", _EXTRA).DiGraph()
    dag.add_nodes_from(sorted(graph.nodes))
    dag.add_edges_from(graph.edges)
    model = gcm.ProbabilisticCausalModel(dag)
    for node in dag:
        mechanism = (
            gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor())
            if dag.in_degree(node)
            else gcm.EmpiricalDistribution()
        )
        model.set_causal_mechanism(node, mechanism)
    gcm.fit(model, frame(data, [], sorted(graph.nodes)))
    return model


@method(
    id="bridge.dowhy.attribute",
    needs=pd.DataFrame,
    kind="diagnostic",
    assumptions=("linear_additive_noise", "causal_sufficiency"),
    references=("arXiv:2102.04185",),
)
def attribute(
    before: pd.DataFrame, after: pd.DataFrame, graph: Graph, *, seed: int = 0
) -> Contributions:
    """Attribute the mean shift at the unique sink via GCM Shapley values.

    Requires an observed DAG with linear additive mechanisms. Monte Carlo
    contributions need not sum exactly to the observed change.

    Examples
    --------
    >>> df = pd.DataFrame(dict(x=range(50),y=range(50)))
    >>> attribute(df,df.assign(y=df.y+2),Graph("x -> y")).total
    2.0
    """
    require("dowhy", _EXTRA)
    gcm = require("dowhy.gcm", _EXTRA)
    sinks = graph.nodes - {x for x, _ in graph.edges}
    if len(sinks) != 1 or graph.latent:
        raise invalid_field("graph")
    target = next(iter(sinks))
    # DoWhy seeds both process-wide RNGs for its Shapley workers.
    state, py_state = np.random.get_state(), random.getstate()
    config = require("dowhy.gcm.config", _EXTRA)
    progress = config.show_progress_bars
    try:
        np.random.seed(seed)
        random.seed(seed)
        config.disable_progress_bars()
        values = gcm.distribution_change_of_graphs(
            _model(gcm, graph, before),
            _model(gcm, graph, after),
            target,
            num_samples=10000,
            difference_estimation_func=lambda x, y: float(np.mean(y) - np.mean(x)),
            shapley_config=require("dowhy.gcm.shapley", _EXTRA).ShapleyConfig(n_jobs=1),
        )
    finally:
        np.random.set_state(state)
        random.setstate(py_state)
        config.show_progress_bars = progress
    table = pd.DataFrame({"contribution": pd.Series(values, dtype=float)})
    total = float(after[target].astype(float).mean() - before[target].astype(float).mean())
    return Contributions(table, total, metadata("dowhy"))


__all__ = ["attribute", "refute"]
