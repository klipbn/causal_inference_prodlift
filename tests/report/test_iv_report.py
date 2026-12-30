import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as pl


@pytest.mark.parametrize(
    "lang,weak,wrong,rays",
    [
        ("ru", "Слабый инструмент", "Разница между группами", "(-∞; 0,550443] ∪ [1,93014; ∞)"),
        ("en", "Weak instrument", "Group difference", "(-∞, 0.550443] ∪ [1.93014, ∞)"),
    ],
)
def test_disjoint_report(lang, weak, wrong, rays):
    rng = np.random.default_rng(4)
    z, d = rng.binomial(1, 0.5, (2, 500))
    df = pd.DataFrame({"z": z, "d": d, "y": d + rng.normal(size=500)})
    s = pl.Study(
        pl.CrossSection(df, "y", "d", instruments=("z",)),
        question="Outcome?",
        assignment="instrument",
        decision=pl.Decision(1, 1),
    )
    s.declare("iv.tsls")
    r = s.run()
    assert r.verdict.code == "no_claim"
    summary = pl.Effect.from_json(r.effect.to_json()).summary(lang)
    doc = json.loads(s.report(format="json", lang=lang))
    md = s.report(format="md", lang=lang)
    html = s.report(format="html", lang=lang)
    for title in (
        summary.splitlines()[0],
        doc["summary"],
        md.splitlines()[0],
        html.split("</h1>")[0],
    ):
        assert weak in title and rays in title
    for text in (summary, str(doc), md, html):
        assert wrong not in text and not re.search(r"\bnan\b", text, re.IGNORECASE)


@pytest.mark.parametrize(
    "parts,label",
    [
        ((), "∅"),
        (((-np.inf, 2.0),), "(-∞, 2]"),
        (((1.0, np.inf),), "[1, ∞)"),
        (((-np.inf, np.inf),), "(-∞, ∞)"),
    ],
)
def test_fuzzy_set(parts, label):
    e = pl.Effect(
        "rdd.fuzzy",
        "y",
        "LATE",
        pl.Interval(50, np.nan, np.nan),
        se=0.1,
        meta={"ar": parts},
        claim=pl.Claim.CAUSAL_IF,
    )
    decision = pl.Decision(1, 1)
    money = pl.decide.money(e, decision)
    assert pl.decide.verdict(e, money, decision).code == "more_data"
    summary = replace(e, absolute=pl.Interval(np.nan, np.nan, np.nan)).summary("en")
    assert label in summary.splitlines()[0] and "nan" not in summary.lower()


@pytest.mark.parametrize("limits", [(-np.inf, 1), (1, np.inf), (np.nan, np.nan)])
def test_unknown_limits_override_finite_se(limits):
    e = pl.Effect("did", "y", "ATT", pl.Interval(1, *limits), se=0.01, claim=pl.Claim.CAUSAL)
    decision = pl.Decision(1, 1)
    money = pl.decide.money(e, decision)
    assert pl.decide.verdict(e, money, decision).code == "more_data"
