"""Print the live API with python -m tools.api_snapshot."""

import ast
import dataclasses
import enum
import inspect
import json
from importlib import import_module
from pathlib import Path
from textwrap import dedent
from types import ModuleType, UnionType
from typing import Any, Union, get_args, get_origin

from numpy.typing import ArrayLike

import prodlift

BASE = Path(__file__).resolve().parents[1] / "tests" / "api.txt"


def literal(value: Any) -> str:
    if value is dataclasses._HAS_DEFAULT_FACTORY:
        return "<factory>"
    if isinstance(value, enum.Enum):
        return type(value).__name__ + "." + value.name
    if isinstance(value, tuple):
        return "(" + ",".join(map(literal, value)) + ")"
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def annotation(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return ""
    if isinstance(value, str):
        return value
    if value is None:
        return "None"
    if value is type(None):
        return "None"
    if value is Ellipsis:
        return "..."
    if isinstance(value, list):
        return "[" + ",".join(map(annotation, value)) + "]"
    if origin := get_origin(value):
        parts = get_args(value)
        # NumPy on 3.11 expands ArrayLike inside unions. Later versions retain the alias.
        array = get_args(ArrayLike)
        if origin in (Union, UnionType) and array:
            for i in range(len(parts) - len(array) + 1):
                if parts[i : i + len(array)] == array:
                    parts = (*parts[:i], "ArrayLike", *parts[i + len(array) :])
                    break
        args = list(map(annotation, parts))
        # NumPy 2.0 used Any for the unspecialized shape of NDArray.
        if (
            origin.__name__ == "ndarray"
            and args[0] in ("Any", "tuple[Any,...]")
            and args[1].startswith("dtype[")
        ):
            return "NDArray[" + args[1].removeprefix("dtype[").removesuffix("]") + "]"
        if origin in (Union, UnionType):
            return " | ".join(args)
        return annotation(origin) + "[" + ",".join(args) + "]"
    if hasattr(value, "__forward_arg__"):
        return value.__forward_arg__
    return value.__name__


def instance_fields(cls: type) -> str:
    """Include public assignments in handwritten constructors without running them."""
    init = cls.__init__
    if not inspect.isfunction(init) or not init.__module__.startswith("prodlift"):
        return ""
    # Generated dataclass constructors already expose their fields as annotations.
    if init.__code__.co_filename.startswith("<"):
        return ""
    tree = ast.parse(dedent(inspect.getsource(init)))
    names = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and not node.attr.startswith("_")
        and not isinstance(getattr(cls, node.attr, None), property)
    }
    return " fields " + ",".join(sorted(names)) if names else ""


def signature(obj: Any) -> str:
    if (
        inspect.isclass(obj)
        and issubclass(obj, BaseException)
        and not inspect.isfunction(obj.__init__)
    ):
        return "(*args)"
    sig = inspect.signature(obj)
    args = []
    for p in sig.parameters.values():
        arg = p.kind.name + " " + p.name
        if hint := annotation(p.annotation):
            arg += ":" + hint
        if p.default is not p.empty:
            arg += "=" + literal(p.default)
        args.append(arg)
    return "(" + ", ".join(args) + ") -> " + (annotation(sig.return_annotation) or "?")


def members(cls: type, path: str, out: dict[str, str]) -> None:
    for parent in reversed(cls.__mro__):
        if not parent.__module__.startswith("prodlift"):
            continue
        for key, hint in inspect.get_annotations(parent).items():
            if not key.startswith("_"):
                out[path + "." + key] = "field " + annotation(hint)
        for key, raw in vars(parent).items():
            if key.startswith("_") and key not in {
                "__getitem__",
                "__len__",
                "__contains__",
                "__add__",
                "__call__",
            }:
                continue
            name = path + "." + key
            if isinstance(raw, property):
                out[name] = "property " + signature(raw.fget)
                if raw.fset is not None:
                    out[name] += " setter " + signature(raw.fset)
            elif isinstance(raw, (classmethod, staticmethod)) or inspect.isfunction(raw):
                out[name] = type(raw).__name__ + signature(getattr(cls, key))
            elif isinstance(raw, enum.Enum):
                out[name] = literal(raw.value)


def walk(module: ModuleType, out: dict[str, str]) -> None:
    exports = getattr(module, "__all__", None)
    if exports is None:
        exports = [
            k
            for k, v in vars(module).items()
            if not k.startswith("_")
            and getattr(v, "__module__", None) == module.__name__
            and (inspect.isclass(v) or inspect.isfunction(v))
        ]
    for key in exports:
        obj = getattr(module, key)
        path = module.__name__ + "." + key
        if isinstance(obj, ModuleType):
            out[path] = "module"
            walk(obj, out)
        elif inspect.isclass(obj):
            out[path] = "class" if issubclass(obj, enum.Enum) else "class" + signature(obj)
            out[path] += instance_fields(obj)
            members(obj, path, out)
        elif callable(obj):
            out[path] = signature(obj)
        else:
            out[path] = type(obj).__name__
            members(type(obj), path, out)


def snapshot() -> dict[str, str]:
    out: dict[str, str] = {}
    walk(prodlift, out)
    # Also monitor low-level imports, even though they have no stability guarantee.
    for layer in ("core", "stats"):
        for file in (Path(prodlift.__file__).parent / layer).glob("[a-z]*.py"):
            module = import_module(f"prodlift.{layer}.{file.stem}")
            out[module.__name__] = "module"
            walk(module, out)
    return dict(sorted(out.items()))


def verify(actual: dict[str, str]) -> None:
    expected = dict(line.split(" ", 1) for line in BASE.read_text(encoding="utf-8").splitlines())
    changes = [
        f"{k} was {expected.get(k)} now {actual.get(k)}"
        for k in sorted(expected.keys() | actual.keys())
        if expected.get(k) != actual.get(k)
    ]
    if changes:
        raise AssertionError(
            "Public API changed. Review before updating tests/api.txt.\n" + "\n".join(changes)
        )


if __name__ == "__main__":
    for name, contract in snapshot().items():
        print(name, contract)
