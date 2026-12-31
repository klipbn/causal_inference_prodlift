# Optional model adapters

Use Python 3.12 in a fresh checkout per row. Start with `uv sync --locked`.
The PR matrix uses the lockfile and the two standalone pins below.
Weekly CI resolves current versions in a disposable checkout. Each job
runs `uv pip check --python .venv/bin/python` before testing.

| Adapter | Version tested | Install in this checkout | Example and timer |
| --- | --- | --- | --- |
| CausalML | 0.18.0 | `uv sync --locked --extra ml && uv pip install --python .venv/bin/python causalml==0.18.0` | `.venv/bin/python tools/bench_bridges.py tree` |
| stochtree | 0.4.5 | `uv sync --locked --extra ml && uv pip install --python .venv/bin/python stochtree==0.4.5` | `.venv/bin/python tools/bench_bridges.py bcf` |
| DoWhy | 0.14 | `uv sync --locked --extra graph` | `.venv/bin/python tools/bench_bridges.py refute` |
| DoWhy GCM | 0.14 | `uv sync --locked --extra graph` | `.venv/bin/python tools/bench_bridges.py attribute` |
| CausalPy | 0.9.0 | `uv sync --locked --extra bayes` | `.venv/bin/python tools/bench_bridges.py synthetic_control` |

Run `PRODLIFT_BRIDGE=dowhy .venv/bin/python -m pytest -qs tests/bridge/test_models.py`,
substituting `causalml`, `stochtree` or `causalpy` in its own environment.
The explicit selection fails if the package is absent. Running pytest
directly preserves standalone installs. CausalML and DoWhy require separate
SciPy versions on Python 3.12. On macOS, if the CausalML dependency loader
cannot locate OpenMP, the scikit-learn wheel used here provides it under
`DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs`.
When macOS strips that variable from a Make subprocess, supply it to
`uv run` through a local env file. Point it at the actual wheel directory
for your Python version. Use the following from the isolated CausalML
environment after installation.

```sh
omp=$(find .venv/lib -name libomp.dylib -print -quit)
test -n "$omp" && printf 'DYLD_FALLBACK_LIBRARY_PATH=%s\n' "$PWD/$(dirname "$omp")" > .venv/native.env
UV_ENV_FILE="$PWD/.venv/native.env" UV_NO_SYNC=1 make golden
```

For PyTensor without a working C++ linker, set `PYTENSOR_FLAGS=cxx=`.

## Interpretation

- Both uplift adapters train on unweighted rows retained after overlap trimming.
  Use the honest tree for randomized treatment. BCF assumes conditional
  exchangeability and estimates propensity internally. Evaluate predictions
  on fresh rows. The replayable effect and its interval are marginal AIPW.
  Their coverage says nothing about uncertainty for an individual prediction.
  Both adapters covered zero in 288 of 300 null samples (bias 0.078 SE).
- DoWhy refute requires exchangeable binary treatment and independent rows.
  It replays the supplied estimator on 100 treatment permutations and runs
  DoWhy's two-sided percentile test against zero. A pass alone cannot rule
  out confounding. GCM attributes the change in the unique sink's mean using
  observed linear additive mechanisms. Monte Carlo error can leave a residual.
  Run GCM serially because DoWhy uses process-wide random generators.
- CausalPy requires one treated unit, a balanced unweighted panel and stable
  convex donor weights. The predictive interval integrates posterior
  uncertainty in weights and independent Gaussian post-period noise.
  Serially correlated errors can invalidate it. Conditional coverage holds
  pre-history and donor paths fixed, varying only future treated noise.
  With 200 pre periods and 20 post periods, coverage was 96.67% over
  300 future paths and 95.30% over 2,000. This does not test calibration
  across different fitted histories. Study leaves this optional fit to
  explicit calls. Review sampling warnings and donor diagnostics before use.
  The short timing example uses only 150 draws per chain.

The other locked groups exercise scikit-learn 1.9.1 (`ml`), Matplotlib
3.11.2 (`plot`), EconML 0.17.1 (`forest`) and MCP 2.4.1 (`mcp`).
`all` runs those checks plus DoWhy. Use `uv sync --locked --extra ml`
and `GROUP=ml .venv/bin/python -m pytest tests/bridge/groups.py` for
ml, plot, mcp or all, replacing both group names together. For forest use
`uv sync --locked --extra forest && .venv/bin/python -m pytest tests/bridge/test_econml.py`.
