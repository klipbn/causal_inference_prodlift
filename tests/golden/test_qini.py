import pytest

from prodlift import CrossSection, uplift


def test_qini(dataset, golden):
    df = dataset("nsw_mixtape")
    cs = CrossSection(df.assign(y=(df.re78 > 0).astype(int)), "y", "treat", ("re75",))
    curve = uplift.qini(cs, -df.re75)
    ref = golden("experiments.uplift_nsw_score_minus_re75")
    print(curve.qini_auc, curve.uplift_auc)
    assert curve.qini_auc == pytest.approx(ref["qini_auc_sklift"], rel=1e-6, abs=0)
    assert curve.uplift_auc == pytest.approx(ref["uplift_auc_sklift"], rel=1e-6, abs=0)
