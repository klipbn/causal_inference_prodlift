"""Power is evaluated against a violation half the size of the estimate."""

import pytest

from prodlift.core.checks import power_check


@pytest.mark.parametrize("power,status", [(0.49, "warn"), (0.50, "pass"), (None, "warn")])
def test_power(power: float | None, status: str) -> None:
    check = power_check("pretrend", violated=False, power=power)
    assert check.status == status
    if status == "warn":
        assert "проверка слабая" in check.text("ru").lower()
        assert "low power" in check.text("en").lower()
    assert power_check("pretrend", violated=True, power=power).status == "fail"
