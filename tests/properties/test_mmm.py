import pytest

from prodlift import Effect, Interval, bridge


def test_currency() -> None:
    def export(scale: float) -> tuple[float, float]:
        effect = Effect(
            "experiment.mean", "sales", "total", Interval(3 * scale, 0, 6 * scale), se=scale
        )
        return bridge.mmm.roi_prior(effect, 5 * scale)

    assert export(100) == pytest.approx(export(1))
