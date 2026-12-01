"""Boundary checks for local scan inputs and atomic outputs."""
from __future__ import annotations

import os
import secrets
import stat
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path


def is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def checked_directory(path: Path, *, create: bool = False) -> Path:
    path = Path(os.path.abspath(path))
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if not create:
                raise
            part.mkdir(exist_ok=True)
            info = part.lstat()
        if is_link(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"expected a directory without links: {part}")
    return path


def _open_directory(path: Path, stack: ExitStack) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path.anchor, flags)
    stack.callback(os.close, fd)
    for name in path.parts[1:]:
        fd = os.open(name, flags, dir_fd=fd)
        stack.callback(os.close, fd)
    return fd


def _windows_final_path(fd: int) -> str:
    if sys.platform != "win32":
        raise OSError("final handle paths require Windows")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    final_path = kernel.GetFinalPathNameByHandleW
    final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    final_path.restype = wintypes.DWORD
    handle = msvcrt.get_osfhandle(fd)  # type: ignore[attr-defined]
    size = final_path(handle, None, 0, 0)
    if not size:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_unicode_buffer(size)
    result = final_path(handle, buffer, size, 0)
    if not result or result >= size:
        raise OSError("cannot verify opened file path")
    return buffer.value


def read_local(root: Path, relative: Path, limit: int) -> str | None:
    """Read a regular file within root, enforcing the limit at read time."""
    if relative.anchor or ".." in relative.parts or not relative.parts:
        raise ValueError("expected a relative path within the scan root")
    path = root / relative
    try:
        info = path.lstat()
        if is_link(info) or not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with ExitStack() as stack:
            if os.name == "posix":
                parent = _open_directory(path.parent, stack)
                fd = os.open(path.name, os.O_RDONLY | getattr(os, "O_NOFOLLOW") | getattr(os, "O_NONBLOCK"), dir_fd=parent)
            else:
                checked_directory(path.parent)
                fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            handle = stack.enter_context(os.fdopen(fd, "rb"))
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or opened.st_size > limit:
                return None
            if os.name == "nt":
                final = Path(_windows_final_path(handle.fileno()))
                if final != Path("\\\\?\\" + ("UNC\\" + str(path)[2:] if str(path).startswith("\\\\") else str(path))):
                    return None
            raw = handle.read(limit + 1)
    except (OSError, ValueError):
        return None
    if len(raw) > limit or b"\x00" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


def atomic_text(path: Path, content: str) -> None:
    atomic_bytes(path, content.encode("utf-8"))


def atomic_bytes(path: Path, content: bytes) -> None:
    """Replace a report entry without opening its previous target for writing."""
    directory = checked_directory(path.parent, create=True)
    if os.name == "posix":
        with ExitStack() as stack:
            parent = _open_directory(directory, stack)
            entry = f".qailab-{secrets.token_hex(16)}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW")
            fd = os.open(entry, flags, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(content)
                os.replace(entry, path.name, src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                try:
                    os.unlink(entry, dir_fd=parent)
                except FileNotFoundError:
                    pass
        return
    fd, temp = tempfile.mkstemp(prefix=".qailab-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.replace(temp, directory / path.name)
    finally:
        Path(temp).unlink(missing_ok=True)
