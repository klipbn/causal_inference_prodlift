"""Strict JSON support for scientific values. No pickle or dynamic imports."""

from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from math import isfinite
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd


def encode(value: Any) -> Any:
    """Tag values that JSON cannot represent natively."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        # item() loses resolution and maps NaT to None. Keep steps such as 15m.
        unit, step = np.datetime_data(value.dtype)
        tag = "$npdatetime" if isinstance(value, np.datetime64) else "$npdelta"
        return {tag: [int(value.view("i8")), unit if step == 1 else f"{step}{unit}"]}
    if isinstance(value, pd.Period):
        return {"$period": [value.ordinal, value.freqstr]}
    if type(value) is timedelta:
        return {"$duration": [value.days, value.seconds, value.microseconds]}
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not isfinite(value):
        return {"$float": str(value)}
    if value is pd.NA:
        return {"$na": True}
    if value is pd.NaT:
        return {"$nat": True}
    if isinstance(value, complex):
        return {"$complex": encode([value.real, value.imag])}
    if isinstance(value, pd.Timedelta):
        return {"$timedelta": int(value.asm8.view("i8")), "unit": value.unit}
    if isinstance(value, pd.Interval):
        return {"$interval": encode([value.left, value.right, value.closed])}
    if isinstance(value, pd.Timestamp):
        stamp = {"$timestamp": value.isoformat(), "unit": value.unit}
        zone = getattr(value.tz, "key", None) or getattr(value.tz, "zone", None)
        if zone:
            stamp["zone"] = zone
        return stamp
    if isinstance(value, pd.CategoricalDtype):
        return {"$category": encode(value.categories), "ordered": value.ordered}
    if isinstance(value, pd.Categorical):
        return {"$codes": encode(value.codes), "dtype": encode(value.dtype)}
    if isinstance(value, pd.Index):
        return _encode_index(value)
    if isinstance(value, (datetime, date, time)):
        return {"$" + type(value).__name__: value.isoformat()}
    if isinstance(value, (UUID, Decimal)):
        return {"$" + type(value).__name__.lower(): str(value)}
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, (set, frozenset)):
        # Iteration order of strings changes between processes.
        return {"$" + type(value).__name__: sorted(map(encode, value), key=repr)}
    if isinstance(value, np.ndarray):
        return {
            "$array": encode(value.tolist()),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    if isinstance(value, pd.DataFrame):
        return _encode_frame(value)
    if isinstance(value, tuple):
        return {"$tuple": [encode(x) for x in value]}
    if isinstance(value, list):
        return [encode(x) for x in value]
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) or k.startswith("$") for k in value):
            return {"$items": [[encode(k), encode(v)] for k, v in value.items()]}
        return {k: encode(v) for k, v in value.items()}
    return value


def _encode_frame(value: pd.DataFrame) -> dict[str, Any]:
    frame = value.to_dict("tight")
    # pandas converts object-dtype NA to None in to_dict.
    frame["data"] = [list(row) for row in value.itertuples(index=False, name=None)]
    return {
        "$frame": encode(frame),
        "types": [
            encode(t) if isinstance(t, pd.CategoricalDtype) else str(t) for t in value.dtypes
        ],
        "index": encode(value.index),
        "columns": encode(value.columns),
    }


def _encode_index(value: pd.Index) -> dict[str, Any]:
    if isinstance(value, pd.RangeIndex):
        return {"$range": [value.start, value.stop, value.step], "name": encode(value.name)}
    if isinstance(value, pd.MultiIndex):
        return {
            "$multi": encode(list(value.levels)),
            "codes": encode([c.tolist() for c in value.codes]),
            "names": encode(list(value.names)),
            "sortorder": value.sortorder,
        }
    axis = {
        "$index": encode(value.tolist()),
        "name": encode(value.name),
        "dtype": encode(value.dtype)
        if isinstance(value, pd.CategoricalIndex)
        else str(value.dtype),
    }
    if isinstance(value, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        axis["freq"] = value.freqstr
    return axis


def decode(item: dict[str, Any]) -> Any:
    """Decode a single object after its children have been decoded."""
    if "$timedelta" in item:
        return pd.Timedelta(item["$timedelta"], unit=item["unit"]).as_unit(item["unit"])
    if "$multi" in item:
        return pd.MultiIndex(
            levels=item["$multi"],
            codes=item["codes"],
            names=item["names"],
            sortorder=item["sortorder"],
        )
    if "$timestamp" in item and "unit" in item:
        stamp = pd.Timestamp(item["$timestamp"])
        if "zone" in item:
            stamp = stamp.tz_convert(item["zone"])
        return stamp.as_unit(item["unit"])
    if "$category" in item:
        return pd.CategoricalDtype(item["$category"], ordered=item["ordered"])
    if "$codes" in item:
        return pd.Categorical.from_codes(item["$codes"], dtype=item["dtype"])
    if "$range" in item:
        return pd.RangeIndex(*item["$range"], name=item["name"])
    if "$index" in item:
        if "freq" in item:
            constructor = (
                pd.TimedeltaIndex if item["dtype"].startswith("timedelta64") else pd.DatetimeIndex
            )
            return constructor(
                item["$index"], dtype=item["dtype"], name=item["name"], freq=item["freq"]
            )
        return pd.Index(item["$index"], dtype=item["dtype"], name=item["name"], tupleize_cols=False)
    if "$array" in item:
        return np.asarray(item["$array"], dtype=item["dtype"]).reshape(item["shape"])
    if "$frame" in item:
        df = pd.DataFrame.from_dict(item["$frame"], orient="tight")
        for key in ("index", "columns"):
            if key in item:
                setattr(df, key, item[key])
        for i, dtype in enumerate(item["types"]):
            # Inference can turn None into NaN or round large integers.
            values = [row[i] for row in item["$frame"]["data"]]
            df.isetitem(i, pd.Series(values, index=df.index, dtype=dtype))
        return df
    return _decode_scalar(item)


def _decode_scalar(item: dict[str, Any]) -> Any:
    if len(item) != 1:
        return item
    key, value = next(iter(item.items()))
    if key == "$period":
        return pd.Period(ordinal=value[0], freq=value[1])
    if key == "$duration":
        return timedelta(*value)
    if key == "$npdatetime":
        return np.datetime64("NaT") if value[1] == "generic" else np.datetime64(*value)
    if key == "$npdelta":
        return np.timedelta64(*value)
    if key == "$na":
        return pd.NA
    if key == "$nat":
        return pd.NaT
    if key == "$complex":
        return complex(*value)
    if key == "$interval":
        return pd.Interval(*value)
    constructors = {
        "$float": float,
        "$tuple": tuple,
        "$items": dict,
        "$timestamp": pd.Timestamp,
        "$datetime": datetime.fromisoformat,
        "$date": date.fromisoformat,
        "$time": time.fromisoformat,
        "$uuid": UUID,
        "$decimal": Decimal,
        "$bytes": bytes.fromhex,
        "$set": set,
        "$frozenset": frozenset,
    }
    if key in constructors:
        return constructors[key](value)
    return item
