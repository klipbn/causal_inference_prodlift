"""Exercise the Sphinx source generator without requiring the docs extras."""

import re
import runpy
from pathlib import Path

import prodlift as lift
from docs._ext.catalog import purpose
from docs._ext.registry import CONTRASTS, generate
from prodlift.core.i18n import messages


def test_method_pages(tmp_path: Path) -> None:
    generate(tmp_path)
    folder = tmp_path / "methods"
    index = (folder / "index.md").read_text(encoding="utf-8")
    methods = lift.methods()
    assert len(methods) >= 100
    assert {p.stem for p in folder.glob("*.md")} == {"index", *methods.id}
    for row in methods.itertuples():
        spec = lift.method(row.id)
        page = (folder / f"{row.id}.md").read_text(encoding="utf-8")
        assert row.id in index.splitlines()
        intro, use = page.split("## When")[:2]
        assert f"**{row.tier}**" in intro
        assert messages("en")[f"method.{row.id}"] in intro
        assert purpose(row.id, "en") in use
        if row.tier == "experimental":
            assert "```{warning}" in intro and len(intro.split("experimental**")[1]) > 50
        for title in (
            "When to use",
            "Assumptions",
            "Formula",
            "Example",
            "Evidence",
            "When to avoid",
            "Sources",
        ):
            assert f"## {title}" in page
        calculation = page.split("```text\n")[1].split("```")[0].strip()
        assert calculation and "\n" in calculation, row.id
        if row.id in CONTRASTS or row.id.startswith("bridge."):
            assert CONTRASTS[row.id] in calculation
        for token in (*spec.references, *spec.golden, *spec.coverage):
            assert token in page
        example = re.findall(r"^```python\n(.*?)^```", page, re.MULTILINE | re.DOTALL)[0]
        assert "{reason}" not in page
        script = tmp_path / f"{row.id}.py"
        script.write_text(example, encoding="utf-8")
        try:
            namespace = runpy.run_path(str(script))
            if row.id == "experiment.mean":
                trial = namespace["t"]
                means = trial.data.groupby(trial.variant)["y"].mean()
                treated, control = means[1], means[trial.control]
                effect = lift.experiment.mean(trial, metric="m").absolute.value
                assert effect == treated - control
                assert (
                    f"Δ = mean(Y treated) − mean(Y control) = {treated:g} − {control:g} = {effect:g}"
                    in page
                )
        except lift.MissingExtra as exc:
            assert row.id in {
                "bridge.causal_learn.pc",
                "bridge.causalml.tree",
                "bridge.causalpy.synthetic_control",
                "bridge.dowhy.attribute",
                "bridge.dowhy.refute",
                "bridge.pyfixest.feols",
                "bridge.stochtree.bcf",
            } and str(exc)


def test_evidence_refresh(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    generate(tmp_path)
    page = tmp_path / "methods/did.att_gt.md"
    assert "did_mpdta.r_did_attgt" in page.read_text(encoding="utf-8")
    (evidence / "coverage.md").write_text(
        "| Method | Coverage |\n|---|---|\n| `did.att_gt` | 94.1% |\n| did.twfe | 88% |\n",
        encoding="utf-8",
    )
    generate(tmp_path)
    updated = page.read_text(encoding="utf-8")
    assert "../evidence/coverage.md" in updated
    assert "94.1%" in updated and "88%" not in updated


def test_design_formulas(tmp_path: Path) -> None:
    generate(tmp_path)

    def calculation(name: str) -> str:
        page = (tmp_path / f"methods/design.{name}.md").read_text(encoding="utf-8")
        return page.split("## Formula and calculation")[1].split("## Example")[0]

    for name in ("sample_size", "mde"):
        formula = calculation(name)
        assert "λ = |Δ| √n / S" in formula
        assert "Φ(λ − z) + Φ(−λ − z)" in formula
        assert "n (1 + r) / m − 2" in formula
    assert "n = (λ S / |Δ|)²" in calculation("sample_size")
    assert "MDE = λ S / √n" in calculation("mde")
    srm = calculation("srm")
    assert "χ² = Σᵢ (Oᵢ − Eᵢ)² / Eᵢ" in srm
    assert "Eᵢ = N πᵢ" in srm and "K − 1" in srm


def test_diagnostic_formulas(tmp_path: Path) -> None:
    generate(tmp_path)

    def calculation(key: str) -> str:
        page = (tmp_path / f"methods/{key}.md").read_text(encoding="utf-8")
        return page.split("## Formula and calculation")[1].split("## Example")[0]

    strength = calculation("iv.effective_f")
    assert "F = ‖P d‖² / ((n / ν) Σᵢ Pᵢᵢ vᵢ²)" in strength
    assert "ν = n − rank(X) − K" in strength
    assert "F = 475.2" in strength
    sensitivity = calculation("sens.ovb")
    assert "f = |β / SE| / √ν" in sensitivity
    assert "RV(f) = 2f / (√(f² + 4) + f)" in sensitivity
    assert "RV(max(0, f − c))" in sensitivity


def test_graph_example(tmp_path: Path) -> None:
    generate(tmp_path)
    page = (tmp_path / "methods/dag.test.md").read_text(encoding="utf-8")
    script = tmp_path / "chain.py"
    script.write_text(page.split("```python\n")[1].split("```")[0], encoding="utf-8")
    (check,) = runpy.run_path(str(script))["checks"]
    assert check.id == "dag.independence"
    assert 0 < check.params["p"] == check.statistic < 1


def test_graph_calculation(tmp_path: Path) -> None:
    generate(tmp_path)
    page = (tmp_path / "methods/dag.test.md").read_text(encoding="utf-8")
    assert "t = |r|√((n−k−2)/(1−r²))" in page.split("## Example")[0]


def test_tipping_calculation(tmp_path: Path) -> None:
    generate(tmp_path)
    page = (tmp_path / "methods/sens.tipping_point.md").read_text(encoding="utf-8")
    assert "max(0, effect − minimum)" in page.split("## Example")[0]
    assert lift.sens.tipping_point(4, 1).shift == 3
    assert lift.sens.tipping_point(1, 4).shift == 0


def test_quantile_and_series_calculations(tmp_path: Path) -> None:
    generate(tmp_path)
    folder = tmp_path / "methods"
    quantile = (folder / "experiment.quantile.md").read_text(encoding="utf-8")
    series = (folder / "sim.series.md").read_text(encoding="utf-8")
    assert "7.5 − 4.5 = 3" in quantile
    assert "control = (10 + x) (1 + violation × D)" in series


def test_dml_bias_example(tmp_path: Path) -> None:
    generate(tmp_path)
    page = (tmp_path / "methods/sens.dml_ovb.md").read_text(encoding="utf-8")
    calculation = page.split("## Formula and calculation")[1].split("## Example")[0]
    assert "√(s·cf_y·cf_d/(1−cf_d))" in calculation
    assert "s = mean(residual²) × mean(Riesz score)" in calculation
    script = tmp_path / "bound.py"
    script.write_text(page.split("```python\n")[1].split("```")[0], encoding="utf-8")
    result = runpy.run_path(str(script))
    products = result["fit"].tables["splits"]["sensitivity_product"]
    expected = (products / 90).pow(0.5).median()
    assert f"{result['bound'].bias:.8f}" == f"{expected:.8f}" == "0.08798444"
    assert f"{expected:.8f}" in calculation


def test_operational_definitions(tmp_path: Path) -> None:
    generate(tmp_path)
    for key, expression in {
        "sens.rosenbaum": "Γ/(1+Γ)",
        "explain.segments": "maxima ≥ score",
        "explain.shapley": "v(S ∪ {j}) − v(S)",
        "explain.lmdi": "(a − b)/(log a − log b)",
        "explain.kitagawa": "Σ (p₁ − p₀)(r₁ + r₀)/2",
        "design.aa": "10%",
        "design.backtest": "(1 + exceedances)/(1 + trials)",
        "sens.evalue": "RR + √",
    }.items():
        page = (tmp_path / f"methods/{key}.md").read_text(encoding="utf-8")
        assert expression in page.split("## Formula and calculation")[1].split("## Example")[0]


def test_published_scenarios(tmp_path: Path) -> None:
    from shutil import copytree

    evidence = copytree(Path("docs/evidence"), tmp_path / "evidence")
    main = (evidence / "coverage.md").read_text(encoding="utf-8")
    extra = "| Scenario | Outcome | Measurements |\n|---|---|---|\n"
    extra += "| `test_uplift.py::test_interval[tree]` | passed | extra run |\n"
    (evidence / "coverage-extra.md").write_text(extra, encoding="utf-8")
    generate(tmp_path)

    def proof(key: str) -> str:
        text = (tmp_path / f"methods/{key}.md").read_text(encoding="utf-8")
        return text.split("## Evidence")[1].split("## When to avoid")[0]

    for key in ("bridge.causalml.tree", "bridge.stochtree.bcf", "uplift.learner"):
        name = key.split(".")[-1]
        rows = proof(key)
        assert f"test_interval[{name}]" in rows
        assert rows.count("test_random_assignment[") == 3
        assert set(re.findall(r"test_(?:interval|accuracy|random_assignment)\[([a-z]+)", rows)) == {
            name
        }
        interval = next(line for line in main.splitlines() if f"test_interval[{name}]" in line)
        assert interval in rows and "extra run" not in rows
    assert (evidence / "coverage.md").read_text(encoding="utf-8") == main
    assert "test_qte[False]" not in proof("qte.changes_in_changes")
    assert "test_qte[True]" in proof("qte.changes_in_changes")
    assert "test_iv[True-liml]" in proof("iv.liml")
    assert "test_iv[True-tsls]" not in proof("iv.liml")
    assert proof("obs.entropy_balance").count("**FAIL (expected)**") == 1
    assert "entropy_balance]" not in proof("obs.cbps")
    assert proof("switchback.randomization_test").count("**FAIL (expected)**") == 2
    att = proof("did.att_gt")
    assert att.count("did.att_gt · hit=") == 5 and "did.twfe ·" not in att


def test_exact_scenario_parameters() -> None:
    from docs._ext.registry import matching_rows

    header = "| Scenario | Outcome | Measurements |"
    own = "| `test_uplift.py::test_interval[tree]` | **SKIP** | — |"
    table = f"""{header}
{own}
| `test_uplift.py::test_interval[forest-tree]` | passed | — |
| `test_uplift.py::test_interval[tree2]` | passed | — |
| `test_uplift.py::test_interval[forest]` | passed | bridge.causalml.tree |
| `test_uplift.py::test_random_assignment[forest-tree]` | passed | — |
| `test_policy.py::test_policy_value[tree]` | passed | — |"""
    assert matching_rows(table, lift.method("bridge.causalml.tree")) == [f"{header}\n{own}"]
