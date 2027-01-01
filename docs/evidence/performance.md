# Speed and memory

Measured on macOS arm64 with 14 CPU cores and 48 GiB RAM, Python 3.13.15,
NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. Each row uses a fresh interpreter.
The timer covers one public method call after preparing the input and resolving
the function. Peak resident memory includes imports, data generation, panel
validation and estimation. Input bytes count the columns of the validated
DataFrame with deep object sizes and exclude the index.

| Call | Rows | Input bytes | Seconds | Peak RSS bytes | Limit in seconds |
|---|---:|---:|---:|---:|---:|
| DiD | 200,000 | 6,400,000 | 0.0381 | 173,719,552 | — |
| DiD | 2,000,000 | 64,000,000 | 0.4399 | 680,738,816 | 5 |
| DiD | 20,000,000 | 640,000,000 | 4.4108 | 5,158,567,936 | — |
| SC with placebos | 1,209 | 108,252 | 0.0050 | 140,886,016 | 1 |
| SDID backtest | 2,400 | 153,600 | 3.6500 | 146,227,200 | 15 |

The five calls used 22,203,609 input rows (710,661,852 bytes) and took
8.5438 seconds in total. The largest sequential peak was 5.16 GB.
The three DiD samples have ten periods, never-treated controls and launches
at 3, 5 and 7. With a true effect of one, ATT was 0.99400, 1.00507 and
1.00032. SC ranked California third among all 39 states over 31 years
in Prop 99. The 40 × 60 simulated null history yielded 200 distinct
unit and start assignments with six post periods and default SDID inference.

## Capacity planning

**The 20 million row peak was 8.06 times the input, above the fivefold
target.** At 20 million rows and above, a pandas input triggers aggregation
advice before Panel copies and sorts it. The estimator warns again before
building dense arrays. The benchmark continued after both warnings.
On a constrained machine, turn the advice into an exception before constructing
the panel. For example, with a DataFrame called `frame` and English messages,

```python
import warnings
import prodlift as lift

with warnings.catch_warnings():
    warnings.filterwarnings("error", message=r"(Panel|did\.att_gt) may need", category=UserWarning)
    panel = lift.Panel(frame, "i", "t", "y", cohort="g")
    effect = lift.did.att_gt(panel)
```

For an additive outcome, consider summing within unit and week upstream
if all launches align with week boundaries and weekly totals answer the
question. Recode the cohort dates to the same calendar. Keep independent
units separate. If these conditions fail, provision more memory.
Sparse panels can require large dense arrays even below the warning threshold.

## Profiles

The three longest calls by unprofiled time were profiled separately with
cProfile. Cumulative times include nested calls and can overlap.

| Workload | Profile seconds | Main costs in seconds |
|---|---:|---|
| DiD 20M | 4.514 | cells 1.877, dense arrays 1.077, fingerprint 0.749 |
| Backtest | 4.686 | 200 SDID calls 4.025, including 8,000 fits at 3.640 total |
| DiD 2M | 0.421 | cells 0.165, dense arrays 0.114, 27 pair contrasts inside cells 0.097 |

For comparison, SC took 0.007 s under profiling, including 0.005 s for
spatial inference and 0.004 s for the 38 placebo fits.

## Import, fast suite and distribution

Across five fresh interpreters per package, median import time was 1.105 ms
for prodlift and 121.296 ms for pandas (ratio 0.0091, limit 1.3).
The import left scipy.stats, matplotlib and sklearn unloaded.

The clean checkout baseline ran the fast suite in 53.65 s on four workers
(1,398 passed, 14 skipped, limit 120 s). With both new language checks, the suite
took 26.60 s (1,400 passed, 14 skipped). The wheel built from the source
archive weighed 435,094 bytes, below 1,000,000. Archive inspection found
the source manifest and two locale catalogues and no bundled datasets.

## Reproduction

Run from a locked environment with the reference group. Allow several GB
of free memory. Run the commands sequentially, including the slow tests.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for case_id in 200000 2000000 20000000 sc backtest imports
do
    .venv/bin/python -I tests/test_budgets.py "$case_id"
done
for case_id in 20000000 backtest 2000000 sc
do
    .venv/bin/python -I tests/test_budgets.py "$case_id" --profile
done
.venv/bin/python -m pytest -qs tests/test_budgets.py
make check
uv build --out-dir build/packages
.venv/bin/python tests/test_package.py build/packages
unzip -l build/packages/*.whl
wc -c build/packages/*.whl
```
