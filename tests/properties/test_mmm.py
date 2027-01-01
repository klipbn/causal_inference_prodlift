import pytest

from prodlift import Effect, Interval, bridge


def test_currency() -> None:
    def export(scale: float) -> tuple[float, float]:
        effect = Effect(
            "experiment.mean", "sales", "total", Interval(3 * scale, 0, 6 * scale), se=scale
        )
        return bridge.mmm.roi_prior(effect, 5 * scale)

    assert export(100) == pytest.approx(export(1))


def test_roi_independent_of_decimal_precision() -> None:
    from decimal import localcontext

    effect = Effect("experiment.mean", "sales", "total", Interval(48, 38, 58), se=4.8)
    expected = bridge.mmm.roi_prior(effect, 1)
    with localcontext() as ctx:
        ctx.prec = 6
        assert bridge.mmm.roi_prior(effect, 1) == expected
        assert ctx.prec == 6
