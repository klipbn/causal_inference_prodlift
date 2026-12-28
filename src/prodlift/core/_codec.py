"""Strict JSON support for scientific values. No pickle or dynamic imports."""

from collections.abc import Mapping
from datetime import date, datetime
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd


def encode(value: Any) -> Any:
    """Tag values that JSON cannot represent natively."""
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not isfinite(value):
        return {"$float": str(value)}
    if value is pd.NA:
        return {"$na": True}
    if value is pd.NaT:
        return {"$nat": True}
    if isinstance(value, pd.Timestamp):
        return {"$timestamp": value.isoformat()}
    if isinstance(value, (datetime, date)):
        return {"$" + type(value).__name__: value.isoformat()}
    if isinstance(value, np.ndarray):
        return {
            "$array": encode(value.tolist()),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    if isinstance(value, pd.DataFrame):
        return {"$frame": encode(value.to_dict("tight")), "types": [str(t) for t in value.dtypes]}
    if isinstance(value, tuple):
        return {"$tuple": [encode(x) for x in value]}
    if isinstance(value, list):
        return [encode(x) for x in value]
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) or k.startswith("$") for k in value):
            return {"$items": [[encode(k), encode(v)] for k, v in value.items()]}
        return {k: encode(v) for k, v in value.items()}
    return value


def decode(item: dict[str, Any]) -> Any:
    """Decode a single object after its children have been decoded."""
    if "$array" in item:
        return np.asarray(item["$array"], dtype=item["dtype"]).reshape(item["shape"])
    if "$frame" in item:
        df = pd.DataFrame.from_dict(item["$frame"], orient="tight")
        for i, dtype in enumerate(item["types"]):
            # Inference can turn None into NaN or round large integers.
            values = [row[i] for row in item["$frame"]["data"]]
            df.isetitem(i, pd.Series(values, index=df.index, dtype=dtype))
        return df
    if len(item) != 1:
        return item
    key, value = next(iter(item.items()))
    if key == "$na":
        return pd.NA
    if key == "$nat":
        return pd.NaT
    constructors = {
        "$float": float,
        "$tuple": tuple,
        "$items": dict,
        "$timestamp": pd.Timestamp,
        "$datetime": datetime.fromisoformat,
        "$date": date.fromisoformat,
    }
    if key in constructors:
        return constructors[key](value)
    return item
