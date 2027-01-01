"""Scalar quadratic test inversion shared by IV and fuzzy RD."""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from math import inf, isfinite

from ..core.errors import _stats_message


@dataclass(frozen=True)
class IntervalSet:
    """Union of closed finite endpoints and possibly unbounded tails."""

    parts: tuple[tuple[float, float], ...]

    def summary(self, lang: str | None = None) -> str:
        """Describe the result in the requested language."""
        segments = []
        for low, high in self.parts:
            left = "(-∞" if low == -inf else f"[{low}"
            right = "∞)" if high == inf else f"{high}]"
            segments.append(f"{left}, {right}")
        return _stats_message("set", lang) + " " + (" ∪ ".join(segments) or "∅")

    def __contains__(self, value: float) -> bool:
        return isfinite(value) and any(lo <= value <= hi for lo, hi in self.parts)


_ALL = IntervalSet(((-inf, inf),))
_EMPTY = IntervalSet(())


def _quadratic(a: float, b: float, c: float) -> IntervalSet:
    """Solve a t² + b t + c <= 0, including linear and repeated roots."""
    if a == 0:
        if b == 0:
            return _ALL if c <= 0 else _EMPTY
        return IntervalSet(((-inf, -c / b),) if b > 0 else ((-c / b, inf),))
    # Binary64 inputs have at most 767 significant decimal digits. Keep both
    # products exact so cancellation cannot change the discriminant's sign.
    with localcontext(Context(prec=1600)) as ctx:
        x, y, z = (Decimal.from_float(float(v)) for v in (a, b, c))
        disc = y * y - 4 * x * z
        if disc < 0:
            return _ALL if a < 0 else _EMPTY
        ctx.prec = 50
        if disc == 0:
            root = float(-y / (2 * x))
            return _ALL if a < 0 else IntervalSet(((root, root),))
        q = -(y + disc.sqrt().copy_sign(y)) / 2
        lo, hi = sorted((float(q / x), float(z / q)))
    return IntervalSet(((lo, hi),) if a > 0 else ((-inf, lo), (hi, inf)))
