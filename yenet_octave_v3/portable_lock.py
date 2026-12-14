"""Nonblocking advisory lock; released by OS when the process exits."""
from contextlib import contextmanager
import os

@contextmanager
def file_lock(path):
    # Keep the file; removing a live lock file could allow two writers.
    with open(path, "a+b") as fp:
        fp.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                # Windows supports locking bytes beyond EOF.
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process holds {path}") from exc
            try:
                yield
            finally:
                fp.seek(0)
                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"Another process holds {path}") from exc
            try:
                yield
            finally:
                fcntl.flock(fp, fcntl.LOCK_UN)
