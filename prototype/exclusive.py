"""Prevent two processes from continuing the same saved OpenFOAM case."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path


@contextmanager
def study_lock(work):
    folder=Path(work).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    # A directory lock avoids carrying lockfiles into released data.
    fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another study is active in {folder}") from exc
        yield
    finally:
        os.close(fd)
