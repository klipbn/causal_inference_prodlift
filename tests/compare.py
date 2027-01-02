"""Compare repeated calculations.

Matrix products on Intel Macs can change the last digit between two identical
calls. Exact comparisons of repeated results then fail at random.
"""

import json
import math
from dataclasses import fields, is_dataclass
from typing import Any


def same(a: Any, b: Any) -> bool:
    """Require equal structure and text, and floats that differ only by rounding."""
    if hasattr(a, "to_json"):
        return type(a) is type(b) and same(json.loads(a.to_json()), json.loads(b.to_json()))
    if is_dataclass(a):
        names = [f.name for f in fields(a)]
        return type(a) is type(b) and all(same(getattr(a, x), getattr(b, x)) for x in names)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return bool(a == b)
