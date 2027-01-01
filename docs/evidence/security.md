# Security and provenance

Reviewed 2026-12-31 on macOS arm64 with CPython 3.14.6. The baseline was
`04fefc1` plus the local security fixes. This review found **zero applicable
medium or higher findings** in the reviewed library paths. Two upstream
advisories remain in the installed environment. Reassess them before adding
image processing or model import.

## Dependency audit

The local environment included all declared extras and dependency groups.
pip-audit 2.10.1 checked 185 installed third-party distributions against PyPI,
including transitive packages. All versions matched lock entries. None were
skipped. The core closure (NumPy, pandas, SciPy, python-dateutil and tzdata)
had no findings. The full scan returned exit status 1.

| Advisory | Dependency path | Applicability |
| --- | --- | --- |
| CVE-2026-137940 | matplotlib 3.11.2 → Pillow 13.0.0 | Reports render generated plots to PNG. No ImageMath integer division or modulo on supplied images. |
| CVE-2026-92786 | EconML 0.17.1 → LightGBM 4.7.0 | The forest adapter fits on arrays. No text model import or contribution prediction on imported trees. |

Neither advisory listed a fixed release. No exclusions or minimum version
changes were made. The assessment excludes user code, separately installed
adapters outside the lock, audit tooling, other platforms and alternate
resolutions. Run in a fresh project environment to reproduce the package list.

```sh
uv sync --locked --python 3.14 --all-extras --all-groups
mkdir -p build
uv pip freeze --python .venv/bin/python --exclude-editable > build/deps.txt
uv pip install --python .venv/bin/python pip-audit==2.10.1 zizmor==1.34.0
.venv/bin/pip-audit -r build/deps.txt --no-deps --disable-pip
.venv/bin/zizmor --offline --persona auditor .github/workflows
.venv/bin/python tools/check_public.py
.venv/bin/python -m pytest -q tests/audit/test_security_boundaries.py tests/agent/test_server.py tests/test_check_public.py tests/report tests/sql -m 'not slow'
```

## Workflows and publication

All 39 action uses in five workflows are pinned to commit hashes. Checkout
credentials are discarded. Pull requests have read-only repository access.
Pages write and identity permissions are scoped to tag deployment. The PyPI
job uses an identity token in its release environment. No deployment ran.
Offline zizmor 1.34.0 in auditor mode reported 17 informational and 12 low
findings. Five shell interpolations use fixed matrix entries, five workflows
lack concurrency limits and two permissions lack explanations. Offline checks
do not verify upstream repositories or hosted environment protection rules.

The publication check scans tracked text and filenames, staged diffs and
HEAD history (456 baseline commits, including merge changes) for credential
patterns, email addresses, home paths and private domains. A separate local
term search found no internal names in the history. Authors used GitHub
noreply addresses. Diagnostics omit matched content. This is a pattern scan
of text, excluding binary payloads, unreachable objects and unrelated refs.

## Input and output boundaries

The MCP 2.4.1 stdio session pins operator-selected directory handles.
POSIX checks the named root against its open handle before each file access.
Windows denies delete sharing on root handles. Each access walks child components again without following links, checks the
opened regular file and rejects multiple hard links. Reports require exclusive
creation. Tests cover traversal, replaced subdirectories, existing outputs,
external Parquet references and parser failures. Windows uses native handles
and reparse checks and was reviewed statically here. Operator-controlled
directories and a trusted client are required.

Tool failures suppress parser details and chained errors. The server has no
request logger. The Bayesian bridge temporarily changes the PyMC log level
and restores it. Third-party logs and protocol validation are outside this
guarantee. Reports deliberately include analysis details. HTML escapes text,
attributes and journal entries. Chart bytes are generated locally. SQL tests
exercise identifier rejection and dialect quoting. Raw `where` is trusted SQL.

## License review

Installed license metadata was checked for all 185 packages. The inventory
below groups distributions by declared license family. Wheel notices take
precedence over these short labels. The cons and miniKanren licenses were
read from installed license files. Docutils lists GPL for its Emacs editor
file. SciPy notices include the GCC runtime exception. No such components are
vendored. The twelve data sources, including uncertain reuse permissions, are
listed in THIRD_PARTY.md. Downloads verify pinned digests even on cache hits.

- **0BSD OR CC0-1.0** — roman-numerals 4.1.0
- **Apache 2.0** — asttokens 3.0.2, qdldl 0.1.9.post1
- **Apache Software License** — arviz-stats 1.4.0, arviz 0.23.4, CausalPy 0.9.0, chdb-core 26.12.0, chdb 4.6.0, preliz 0.25.0, pymc-extras 0.10.0, pymc 5.28.5, pytensor-distributions 0.1.3, requests 2.34.2, sortedcontainers 2.4.0, tornado 6.6.2, xarray-einstats 0.11.0
- **Apache-2.0** — clarabel 0.11.1, cvxpy 1.10.0, Cython 3.3.2, etuples 0.3.10, importlib_metadata 10.2.0, lazy-importer 0.1.0, opentelemetry-api 1.46.2, osqp 1.1.3, pyarrow 27.0.0, python-multipart 0.0.37, sparsediffpy 0.10.0, tzdata 2026.6, xarray 2026.12.0
- **Apache-2.0 OR BSD-2-Clause** — packaging 26.4
- **Apache-2.0 OR BSD-3-Clause** — cryptography 51.0.1
- **BSD** — multipledispatch 1.0.0
- **BSD License** — accessible-pygments 0.0.5, alabaster 1.0.0, comm 0.2.3, cycler 0.12.1, fastjsonschema 2.22.3, h5netcdf 1.9.0, Jinja2 3.1.6, jupyter_client 8.10.0, kiwisolver 1.5.1, mpmath 1.3.0, nbclient 0.11.0, nbformat 5.11.1, nest-asyncio2 1.7.4, numba 0.68.1, numpydoc 1.11.0, patsy 1.0.3, prompt_toolkit 3.0.53, pydata-sphinx-theme 0.26.0, scipy 1.18.1, seaborn 0.13.2, sparse 0.19.3, sphinxcontrib-applehelp 2.0.0, sphinxcontrib-devhelp 2.0.0, sphinxcontrib-htmlhelp 2.1.0, sphinxcontrib-jsmath 2.0.0, sphinxcontrib-qthelp 2.0.0, sphinxcontrib-serializinghtml 2.0.0, sympy 1.14.0, traitlets 5.16.1
- **BSD-2-Clause** — appnope 1.0.0, Pygments 2.21.1, Sphinx 9.2.0, wrapt 2.5.2
- **BSD-2-Clause AND Apache-2.0 WITH LLVM-exception** — llvmlite 0.50.0
- **BSD-3-Clause** — babel 2.19.0, click 8.5.1, cloudpickle 3.1.3, contourpy 1.4.0, h5py 3.16.0, httpcore2 2.18.3, httpx2 2.18.3, idna 3.22, ipykernel 7.4.0, ipython 9.19.1, ipython_pygments_lexers 1.2.0, joblib 1.6.0, jupyter_core 5.9.1, logical-unification 0.4.7, MarkupSafe 3.0.4, matplotlib-inline 0.2.2, miniKanren 1.0.5, myst-nb 1.4.0, networkx 3.7, pandas 3.1.2, psutil 7.2.2, pycparser 3.12, pytensor 2.38.2, python-dateutil 4.0.0, pyzmq 27.3.0, scikit-learn 1.9.1, snowballstemmer 3.2.1, sse-starlette 5.0.0, starlette 1.11.2, statsmodels 0.15.0, threadpoolctl 3.8.0, toolz 1.2.0, uvicorn 0.58.0
- **BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0** — numpy 2.5.5
- **ISC License (ISCL)** — pexpect 4.9.0, ptyprocess 0.7.0
- **LGPL-3.0** — cons 0.4.7
- **MIT** — annotated-types 0.9.0, anyio 4.16.0, ast_serialize 0.13.1, attrs 26.1.0, cachetools 6.2.6, charset-normalizer 3.5.3, econml 0.17.1, execnet 2.1.2, filelock 4.7.0, fonttools 4.69.1, formulaic 1.2.2, graphviz 0.21, highspy 1.16.1, imagesize 2.0.2, iniconfig 2.3.1, interface_meta 2.0.1, jsonschema-specifications 2025.9.1, jsonschema 4.26.0, librt 0.17.0, lightgbm 4.7.0, mypy 2.5.0, mypy_extensions 1.2.0, narwhals 2.31.0, platformdirs 4.16.0, pydantic 2.14.4, pydantic_core 2.50.5, pydot 4.0.1, PyJWT 2.15.1, pyparsing 3.3.4, pytest-xdist 3.9.0, pytest 9.2.0, referencing 0.37.0, rpds-py 2026.12.2, ruff 0.17.8, setuptools 84.2.1, soupsieve 4.1.6, SQLAlchemy 2.1.10, tabulate 0.10.0, truststore 0.10.5, typing-inspection 0.4.5, urllib3 2.8.1, zipp 4.1.2
- **MIT License** — beautifulsoup4 4.15.0, better_optimize 0.5.1, causal-learn 0.1.4.9, debugpy 1.8.23, dowhy 0.14, duckdb 2.0.1, executing 2.3.0, h11 0.16.0, jedi 0.20.2, jupyter-cache 1.0.1, markdown-it-py 4.4.0, mcp-types 2.4.1, mcp 2.4.1, mdit-py-plugins 0.8.0, mdurl 0.1.2, momentchi2 0.1.8, myst-parser 5.2.1, parso 0.8.8, pluggy 1.7.0, polars-runtime-32 2.2.0, polars 2.2.0, pure_eval 0.2.4, pyhdfe 0.2.1, PyYAML 6.0.5, rich 15.0.0, scs 3.4.0, shap 0.54.1, slicer 0.0.8, stack-data 0.6.3, wcwidth 0.9.6
- **MIT-0** — cffi 2.1.1
- **MIT-CMU** — pillow 13.0.0
- **MPL-2.0** — hypothesis 6.179.0
- **MPL-2.0 AND MIT** — tqdm 4.70.2
- **Mozilla Public License 2.0 (MPL 2.0)** — certifi 2026.11.20, pathspec 1.1.1
- **NCSA** — linearmodels 7.1
- **PSF-2.0** — typing_extensions 4.16.0
- **Public domain, BSD and GPL notices** — docutils 0.23.2
- **Python Software Foundation License** — matplotlib 3.11.2

## Method sources

The table covers all 123 registered methods at the review date. Identifiers refer to papers, books
or implementation specifications. API adapters cite the delegated package
where appropriate. Qini follows Radcliffe (2007) with the linked metric
definitions. The reference audit compared the registry with the project
catalogue and inspected imports, notices and source markers. No copied GPL
or AGPL implementation was identified. Restricted reference packages supply
numerical comparisons only. The Senate source supplies data. Provenance
review cannot independently establish authorship of every line.

| Method | Publication or specification |
| --- | --- |
| `bridge.causal_learn.pc` | `https://www.jmlr.org/papers/v8/kalisch07a.html`, `arXiv:2102.13647` |
| `bridge.causalml.tree` | `doi:10.1073/pnas.1510489113` |
| `bridge.causalpy.synthetic_control` | `https://causalpy.readthedocs.io/en/latest/` |
| `bridge.crosscheck` | `arXiv:1803.09015`, `arXiv:1608.00060`, `arXiv:1208.2301` |
| `bridge.dowhy.attribute` | `arXiv:2102.04185` |
| `bridge.dowhy.refute` | `https://www.pywhy.org/dowhy/` |
| `bridge.mmm.lift_tests` | `https://github.com/pymc-labs/pymc-marketing` |
| `bridge.mmm.roi_prior` | `https://github.com/google/meridian` |
| `bridge.pyfixest.feols` | `https://pyfixest.org/reference/estimation.api.feols.feols.html` |
| `bridge.stochtree.bcf` | `arXiv:1706.09523` |
| `dag.test` | `https://www.jstor.org/stable/4615733`, `doi:10.1007/978-1-4612-4380-9` |
| `decide.money` | `https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm` |
| `decide.verdict` | `https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm` |
| `design.aa` | `https://www.microsoft.com/en-us/research/publication/controlled-experiments-on-the-web-survey-and-practical-guide/` |
| `design.backtest` | `doi:10.2202/1544-6115.1585` |
| `design.mde` | `https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestIndPower.html` |
| `design.sample_size` | `https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestIndPower.html` |
| `design.srm` | `doi:10.1145/3292500.3330722` |
| `did.att_gt` | `arXiv:1803.09015`, `arXiv:2612.31780` |
| `did.bacon` | `doi:10.1016/j.jeconom.2021.03.014` |
| `did.continuous` | `arXiv:2107.02637` |
| `did.etwfe` | `doi:10.1007/s00181-025-02807-z` |
| `did.honest` | `doi:10.1093/restud/rdad018` |
| `did.imputation` | `arXiv:2108.12419`, `arXiv:2207.05943` |
| `did.interaction_weighted` | `arXiv:1804.05785` |
| `did.lp` | `doi:10.1002/jae.70000` |
| `did.pretrend_power` | `doi:10.1257/aeri.20210236` |
| `did.stacked` | `doi:10.3386/w32054` |
| `did.staggered_random` | `arXiv:2102.01291` |
| `did.switchers` | `arXiv:2007.04267` |
| `did.triple` | `arXiv:2505.09942` |
| `did.twfe` | `doi:10.1257/aer.20181169` |
| `did.two_by_two` | `arXiv:1812.01723` |
| `experiment.budget_split` | `arXiv:2012.08724`, `arXiv:1605.09171`, `arXiv:2402.07322` |
| `experiment.cace` | `doi:10.2307/2951620`, `doi:10.1509/jmr.15.0297` |
| `experiment.cannibalization` | `doi:10.1093/biomet/34.1-2.28` |
| `experiment.cluster` | `arXiv:2205.03285`, `arXiv:1710.02926`, `arXiv:1803.06336` |
| `experiment.cupac` | `arXiv:2106.07263` |
| `experiment.cuped` | `doi:10.1145/2433396.2433413` |
| `experiment.holdout` | `doi:10.1093/biomet/34.1-2.28` |
| `experiment.interaction` | `arXiv:1211.2481`, `doi:10.1016/0304-4076(85)90158-7` |
| `experiment.mean` | `doi:10.1093/biomet/34.1-2.28`, `doi:10.1111/j.2517-6161.1954.tb00159.x` |
| `experiment.quantile` | `doi:10.1214/aos/1176344552` |
| `experiment.ratio` | `arXiv:1803.06336` |
| `experiment.sequential` | `arXiv:2103.06476`, `doi:10.1093/biomet/70.3.659` |
| `experiment.shrinkage` | `doi:10.1145/3219819.3219905`, `arXiv:2402.17637` |
| `experiment.stratified` | `doi:10.1111/j.1467-9868.2012.01048.x` |
| `explain.kitagawa` | `doi:10.1080/01621459.1955.10501299` |
| `explain.lmdi` | `doi:10.1016/j.enpol.2003.10.010` |
| `explain.segments` | `https://github.com/transferwise/wise-pizza` |
| `explain.shapley` | `doi:10.1007/s10888-011-9214-z` |
| `geo.design` | `arXiv:2105.07060` |
| `geo.lift` | `arXiv:1812.09970`, `doi:10.1111/j.2517-6161.1954.tb00159.x` |
| `geo.tbr` | `https://research.google/pubs/estimating-ad-effectiveness-using-geo-experiments-in-a-time-based-regression-framework/` |
| `geo.trimmed_match` | `arXiv:1908.02922`, `arXiv:2105.07060` |
| `interference.exposure` | `arXiv:1305.6156` |
| `interference.two_stage` | `doi:10.1198/016214508000000292` |
| `iv.anderson_rubin` | `doi:10.1214/aoms/1177730090` |
| `iv.dml_iivm` | `arXiv:1608.00060` |
| `iv.dml_pliv` | `arXiv:1608.00060` |
| `iv.effective_f` | `doi:10.1080/00401706.2013.806694` |
| `iv.liml` | `doi:10.2307/2951620`, `doi:10.1214/aoms/1177730090` |
| `iv.shift_share` | `arXiv:1806.01221` |
| `iv.tsls` | `doi:10.2307/2951620` |
| `longterm.maturity` | `doi:10.1145/2623330.2623634` |
| `longterm.ppi` | `arXiv:2311.01453`, `arXiv:2609.30528` |
| `longterm.surrogate_index` | `arXiv:1603.09326`, `arXiv:2603.00580` |
| `mediation.natural` | `arXiv:1011.1079` |
| `meta.pool` | `doi:10.1016/0197-2456(86)90046-2`, `doi:10.1002/sim.791` |
| `obs.aipw` | `arXiv:1608.00060` |
| `obs.cbps` | `doi:10.1111/rssb.12027` |
| `obs.dml_irm` | `arXiv:1608.00060` |
| `obs.dml_plr` | `arXiv:1608.00060` |
| `obs.entropy_balance` | `doi:10.1093/pan/mpr025` |
| `obs.ipw` | `arXiv:1404.1785` |
| `obs.match` | `doi:10.1111/j.1468-0262.2006.00655.x`, `doi:10.1198/jbes.2009.07333` |
| `obs.negative_control` | `doi:10.1097/EDE.0b013e3181d61eeb` |
| `obs.regression` | `arXiv:1208.2301` |
| `obs.tmle` | `doi:10.2202/1557-4679.1043` |
| `qte.changes_in_changes` | `doi:10.1111/j.1468-0262.2006.00668.x` |
| `qte.effect` | `doi:10.1111/j.1468-0262.2007.00738.x` |
| `rdd.density` | `arXiv:1811.11512` |
| `rdd.fuzzy` | `arXiv:1911.09511`, `arXiv:2301.08958` |
| `rdd.kink` | `doi:10.3982/ECTA11224` |
| `rdd.local_randomization` | `doi:10.1515/jci-2013-0010` |
| `rdd.placebo_cutoffs` | `doi:10.3982/ECTA11757` |
| `rdd.sharp` | `doi:10.3982/ECTA11757`, `arXiv:1809.00236` |
| `refute.run` | `doi:10.1198/jasa.2009.ap08746`, `doi:10.1097/EDE.0b013e3181d61eeb` |
| `sens.dml_ovb` | `arXiv:2112.13398` |
| `sens.evalue` | `doi:10.7326/M16-2607` |
| `sens.ovb` | `doi:10.1111/rssb.12348` |
| `sens.rosenbaum` | `doi:10.1007/978-1-4757-3692-2` |
| `sens.tipping_point` | `doi:10.1111/rssb.12348` |
| `series.counterfactual` | `https://otexts.com/fpp3/tscv.html` |
| `series.its` | `doi:10.1093/ije/dyw098` |
| `series.structural` | `arXiv:1506.00356` |
| `sim.coverage` | `doi:10.1002/sim.8086` |
| `sim.cross_section` | `doi:10.1080/01621459.1986.10478354` |
| `sim.market` | `arXiv:2012.08724` |
| `sim.panel` | `arXiv:1803.09015`, `arXiv:2007.04267` |
| `sim.series` | `doi:10.1080/01621459.1986.10478354` |
| `sim.threshold` | `doi:10.1080/01621459.1986.10478354` |
| `sim.trial` | `doi:10.1080/01621459.1986.10478354` |
| `switchback.design` | `arXiv:2009.00148`, `arXiv:2606.03012` |
| `switchback.effect` | `arXiv:2009.00148`, `arXiv:2209.00197`, `arXiv:2510.22864`, `arXiv:2608.24038` |
| `switchback.randomization_test` | `arXiv:2602.23257` |
| `synth.augmented` | `arXiv:1811.04170`, `arXiv:1812.09970` |
| `synth.factor` | `doi:10.1017/pan.2016.2` |
| `synth.forward` | `doi:10.1287/mksc.2022.0212` |
| `synth.matrix_completion` | `arXiv:1710.10251`, `arXiv:1812.09970` |
| `synth.multi_outcome` | `arXiv:2311.16260`, `arXiv:1812.09970` |
| `synth.penalized` | `doi:10.1080/01621459.2021.1971535`, `arXiv:1812.09970` |
| `synth.robust` | `arXiv:1711.06940`, `doi:10.1109/TIT.2014.2323359`, `arXiv:1812.09970` |
| `synth.sc` | `doi:10.1198/jasa.2009.ap08746`, `doi:10.1257/jel.20191450`, `arXiv:1712.09089`, `arXiv:1812.10820`, `arXiv:2610.32383` |
| `synth.sdid` | `arXiv:1812.09970` |
| `synth.staggered` | `arXiv:1912.03290`, `arXiv:1812.09970` |
| `synth.trop` | `arXiv:2508.21536`, `arXiv:1812.09970` |
| `uplift.gates` | `doi:10.1093/biomet/38.3-4.330`, `arXiv:1712.04802` |
| `uplift.learner` | `arXiv:1706.03461`, `arXiv:1712.04912`, `arXiv:2004.14497` |
| `uplift.policy` | `arXiv:1702.02896`, `arXiv:1905.05389` |
| `uplift.qini` | `https://www.scikit-uplift.org/en/latest/api/metrics/qini_auc_score.html`, `https://www.scikit-uplift.org/en/latest/api/metrics/uplift_auc_score.html` |
| `uplift.rate` | `arXiv:2111.07966` |
| `uplift.segments` | `doi:10.1093/biomet/38.3-4.330`, `doi:10.1111/j.2517-6161.1995.tb02031.x`, `doi:10.1145/3219819.3219905` |

Additional sources for unregistered helpers include the following.

| Helper | Publication |
| --- | --- |
| `bridge.econml.forest` | `arXiv:1610.01271`, `arXiv:1712.04912` |
| `uplift.select` | `arXiv:2211.01939` |
| `stats.resample.wild_cluster` | `arXiv:2205.03285` |
| `stats.kalman.fit` | `arXiv:1506.00356` |
| `stats.sequential.confidence_sequence` | `arXiv:2103.06476` |
