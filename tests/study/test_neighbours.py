from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prodlift as lift


def test_report() -> None:
    i = np.arange(100)
    pre = pd.DataFrame({"i": i, "t": 1, "g": 2 * (i < 50), "y": 100 + i, "other": 200 - i})
    shock = np.tile(np.arange(5) - 2, 20)
    post = pre.assign(
        t=2, y=pre.y + 10 * (i < 50) + shock, other=pre.other - 6 * (i < 50) - shock / 2
    )
    panel = lift.Panel(
        pd.concat([pre, post], ignore_index=True), "i", "t", "y", cohort="g", related=("other",)
    )
    s = lift.Study(panel, question="Change?", assignment="staged")
    s.declare("did.two_by_two", level=0.9)
    rows = s.run().neighbours
    assert [e.absolute.value for e in rows] == pytest.approx([10, -6, 4])
    assert all(e.level == 0.9 for e in rows)
    assert rows[-1].absolute.low < 4 < rows[-1].absolute.high
    for fmt in ("md", "html", "json"):
        report = s.report(format=fmt, lang="ru")
        assert "Чистый итог" in report and "other" in report and "не проверена" not in report
        assert "Net effect" in s.report(format=fmt, lang="en")
    s.data = replace(panel, related=())
    assert not s.run().neighbours
    assert "Каннибализация не проверена" in s.report(lang="ru")


@pytest.mark.parametrize(
    ("method", "k"),
    [
        ("did.att_gt", 10),
        ("did.imputation", 10),
        ("synth.sc", 1),
        ("synth.sdid", 1),
        ("series.its", 21),
    ],
)
def test_joint_refit(method: str, k: int) -> None:
    p = lift.sim.panel(
        21, 10, start=6 if method.startswith("series") else 5, treated=k, staggered=False
    ).data
    df = p.data.assign(other=np.random.default_rng(14).normal(size=len(p.data)))
    p = replace(p, data=df, related=("other",))
    s = lift.Study(
        p, question="Change?", assignment="staged" if method.startswith("did") else "single_event"
    )
    s.declare(method)
    main, other, net = s.run().neighbours
    assert main.method == other.method == net.method == method
    combined = replace(p, data=df.assign(net=df[p.outcome] + df.other), outcome="net", related=())
    direct = (
        lift.Study(combined, question="Net?", assignment=s.assignment, primary=method).run().effect
    )
    assert net.absolute.value == pytest.approx(direct.absolute.value)
    assert net.se == pytest.approx(direct.se)
    if not method.startswith("synth"):
        assert net.absolute.value == pytest.approx(main.absolute.value + other.absolute.value)
