import os

import numpy as np
import pandas as pd
import pytest

import prodlift as lift

RUNS = int(os.environ.get("PRODLIFT_RUNS", "300"))


def test_shuffled():
    pytest.importorskip("causallearn")
    rng = np.random.default_rng(52)
    base = rng.normal(size=200)
    hits = 0
    for _ in range(RUNS):
        d = pd.DataFrame({c: rng.permutation(base) for c in "abcd"})
        hits += bool(lift.bridge.causal_learn.pc(d, alpha=0.05, bootstrap=2).edges)
    print("PC family size", hits / RUNS)
    assert hits / RUNS <= 0.05


def test_ols():
    pytest.importorskip("pyfixest")
    rng = np.random.default_rng(28)
    effects = []
    for _ in range(RUNS):
        x, y = rng.normal(size=(2, 120))
        effects.append(lift.bridge.pyfixest.feols("y ~ x", pd.DataFrame({"x": x, "y": y})))
    coverage = np.mean([e.absolute.low <= 0 <= e.absolute.high for e in effects])
    size = np.mean([e.p_value < 0.05 for e in effects])
    bias = np.mean([e.absolute.value for e in effects]) / np.mean([e.se for e in effects])
    print("OLS coverage, size, bias/SE", coverage, size, bias)
    assert 0.91 <= coverage <= 0.985 if RUNS == 300 else 0.935 <= coverage <= 0.965
    assert size <= (0.085 if RUNS == 300 else 0.065)
    assert abs(bias) <= (0.2 if RUNS == 300 else 0.1)
