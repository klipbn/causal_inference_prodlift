"""Local Windows drives only. Resolve one name at a time against a pinned handle."""

import ctypes as ct
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any


def _dlls() -> Any:
    return vars(ct)["windll"]


_HANDLE = ct.c_void_p
_DIRECTORY = 1
_NON_DIRECTORY = 64
_OPEN_REPARSE_POINT = 0x200000
_SYNCHRONOUS = 0x20
_OPEN, _CREATE, _OPEN_IF = 1, 2, 3


class _Unicode(ct.Structure):
    _fields_ = [("length", ct.c_ushort), ("capacity", ct.c_ushort), ("data", ct.c_wchar_p)]


class _Attributes(ct.Structure):
    _fields_ = [
        ("size", ct.c_ulong),
        ("parent", _HANDLE),
        ("name", ct.POINTER(_Unicode)),
        ("flags", ct.c_ulong),
        ("security", _HANDLE),
        ("qos", _HANDLE),
    ]


def _reserved(name: str) -> bool:
    if hasattr(os.path, "isreserved"):
        return bool(os.path.isreserved(name))
    return Path(name).is_reserved()


def _open(parent: int | None, name: str, directory: bool, create: bool) -> int:
    """Use FILE_OPEN_REPARSE_POINT and inspect the opened object before reuse."""
    if parent is not None and (
        not name
        or name in (".", "..")
        or any(c in name for c in ":/\\")
        or name.endswith((" ", "."))
        or _reserved(name)
    ):
        raise ValueError
    length = len(name.encode("utf-16-le"))
    if length > 65532 or "\0" in name:
        raise ValueError
    string = _Unicode(length, length + 2, name)
    attrs = _Attributes(ct.sizeof(_Attributes), parent, ct.pointer(string), 0x40, None, None)
    handle = _HANDLE()
    status = (ct.c_size_t * 2)()
    # SYNCHRONIZE | FILE_READ_ATTRIBUTES plus traverse, write or read.
    access = 0x100080 | (0x20 if directory else 2 if create else 1)
    disposition = (_OPEN_IF if directory else _CREATE) if create else _OPEN
    options = _OPEN_REPARSE_POINT | _SYNCHRONOUS | (_DIRECTORY if directory else _NON_DIRECTORY)
    result = _dlls().ntdll.NtCreateFile(
        ct.byref(handle),
        access,
        ct.byref(attrs),
        ct.byref(status),
        None,
        0,
        3,
        disposition,
        options,
        None,
        0,
    )
    if result < 0 or handle.value is None:
        raise OSError
    # FileAttributeTagInfo contains two DWORDs. Reject every kind of reparse point.
    info = (ct.c_ulong * 2)()
    if not _dlls().kernel32.GetFileInformationByHandleEx(
        handle, 9, ct.byref(info), ct.sizeof(info)
    ) or (info[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        _dlls().kernel32.CloseHandle(handle)
        raise OSError
    return handle.value


@contextmanager
def directory(root: Path | int, parts: tuple[str, ...], *, create: bool = False) -> Iterator[int]:
    """Borrow session handles and close only handles opened by this walk."""
    if isinstance(root, int):
        current = root
    else:
        if root.anchor and not root.is_absolute():
            raise ValueError
        absolute = root if root.anchor else Path.cwd() / root
        if len(absolute.drive) != 2 or not absolute.drive[0].isascii():
            raise ValueError
        parts = absolute.parts[1:]
        current = _open(None, "\\??\\" + absolute.anchor, True, False)
    try:
        for part in parts:
            child = _open(current, part, True, create)
            if current != root:
                _dlls().kernel32.CloseHandle(_HANDLE(current))
            current = child
        yield current
    finally:
        if current != root:
            _dlls().kernel32.CloseHandle(_HANDLE(current))


def file_fd(parent: int, name: str, *, write: bool) -> int:
    """Transfer ownership to the CRT only after a successful conversion."""
    crt = import_module("msvcrt")
    handle = _open(parent, name, False, write)
    try:
        flags = os.O_WRONLY if write else os.O_RDONLY
        return int(crt.open_osfhandle(handle, flags | vars(os)["O_BINARY"]))
    except Exception:
        _dlls().kernel32.CloseHandle(_HANDLE(handle))
        raise
