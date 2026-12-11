"""A job's directory under the runner root, and its deletion.

Everything a job writes or reads lives in `<root>/jobs/<job id>-<lease id>/` (mode 0700): `out/` (the
launcher's output directory), `scratch/` (its scratch) and `home/`. Nothing is shared between jobs,
and the whole directory is deleted when the job ends, whatever happened (`discard`), and every
leftover is deleted when the runner starts (`sweep_leftovers`).

The runner's disk for products (`capacity`, sent as the claim's `free_disk_bytes`) is the free bytes
of the root's volume, plus what the live jobs it holds have written of the parts the Worker counts in
each job's `disk_bytes`, less the `max_scratch_gb` reserve, never below zero. Those parts are the
product, `out/`, and the files its launch staged, which no runner job has today (nemar-cli's claim
never hands a disk claim a job whose launch stages any); never `scratch/` or `home/`. The Worker
subtracts each held job's whole `disk_bytes`, so what a job has written of it is added back here and
never counted twice; the runner itself never subtracts a held job (`ProductReadings`).
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from collections.abc import Callable
from typing import NamedTuple

from .logs import Log


class JobDirs(NamedTuple):
    job: str
    out: str
    scratch: str
    home: str


def jobs_dir(root: str) -> str:
    return os.path.join(root, "jobs")


def pids_dir(root: str) -> str:
    return os.path.join(root, "pids")


def ensure_jobs_dir(root: str) -> str:
    path = jobs_dir(root)
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def job_path(root: str, job_id: str, lease_id: str) -> str:
    """`<root>/jobs/<job id>-<lease id>`: named by the lease too, so a run that is over (or a claim of
    the same job again) can never delete the directory of another."""
    return os.path.join(jobs_dir(root), "{}-{}".format(job_id, lease_id))


def make_job_dirs(root: str, job_id: str, lease_id: str) -> JobDirs:
    """Create the job's directories, 0700 (the mode is set after `mkdir`, so the umask never matters)."""
    ensure_jobs_dir(root)
    job = job_path(root, job_id, lease_id)
    if os.path.lexists(job):  # the same lease again: start from nothing
        discard(job)
    dirs = JobDirs(
        job, os.path.join(job, "out"), os.path.join(job, "scratch"), os.path.join(job, "home")
    )
    os.mkdir(dirs.job, 0o700)
    for path in (dirs.out, dirs.scratch, dirs.home):
        os.mkdir(path, 0o700)
    for path in dirs:
        os.chmod(path, 0o700)
    return dirs


_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_MAX_DEPTH = 200  # directories deeper than this keep their mode: `discard` then reports a failure


def _open_dir(name: str, parent: int) -> int:
    """A descriptor for the directory ``name`` under ``parent``, never through a link. A directory the
    entry left with no permission at all cannot be opened, so it is loosened first: through an
    `O_PATH` descriptor on Linux (the `chmod` lands on that very inode), by name elsewhere (a window
    the size of one call, on a tree whose owner is the runner's own user)."""
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=parent)
    except PermissionError:
        pass
    loosened = False
    o_path = getattr(os, "O_PATH", None)
    if o_path is not None:
        try:
            held = os.open(name, o_path | _DIR_FLAGS, dir_fd=parent)
            try:
                os.chmod("/proc/self/fd/{}".format(held), 0o700)
                loosened = True
            finally:
                os.close(held)
        except OSError:
            loosened = False
    if not loosened:
        if not stat.S_ISDIR(os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode):
            raise NotADirectoryError(name)
        try:
            os.chmod(name, 0o700, dir_fd=parent, follow_symlinks=False)
        except (
            NotImplementedError
        ):  # Linux has no `lchmod`; the O_PATH route above is the safe one there
            os.chmod(name, 0o700, dir_fd=parent)
    return os.open(name, _DIR_FLAGS, dir_fd=parent)


def _open_up_fd(fd: int, depth: int) -> int:
    """Make the directory open as ``fd`` and everything under it owner-readable, writable and
    searchable, and return the bytes its regular files hold. Every step is by descriptor and never
    follows a link, so something that swaps a directory for a link while this runs cannot steer the
    `chmod` outside the tree."""
    total = 0
    os.fchmod(fd, 0o700)
    with os.scandir(fd) as entries:
        listed = [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries]
        for name, is_dir in listed:
            if not is_dir:
                try:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
    if depth >= _MAX_DEPTH:
        return total
    for name, is_dir in listed:
        if not is_dir:
            continue
        try:
            child = _open_dir(name, fd)
        except OSError:
            continue  # gone, or swapped for a link: not ours to open
        try:
            total += _open_up_fd(child, depth + 1)
        except OSError:
            pass
        finally:
            os.close(child)
    return total


def _open_up(path: str) -> int:
    try:
        fd = os.open(path, _DIR_FLAGS)
    except OSError:
        return 0
    try:
        return _open_up_fd(fd, 0)
    except OSError:
        return 0
    finally:
        os.close(fd)


def discard(path: str) -> tuple[bool, int]:
    """Delete a job directory. ``(gone, bytes)``: whether nothing is left, and how much it held."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return True, 0
    except OSError:
        return False, 0
    if not stat.S_ISDIR(info.st_mode):  # a file or a link, never a directory of ours
        try:
            os.unlink(path)
        except OSError:
            return False, 0
        return True, info.st_size if stat.S_ISREG(info.st_mode) else 0
    held = _open_up(path)
    for _ in range(2):
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.lexists(path):
            return True, held
        _open_up(path)
    return False, held


def sweep_leftovers(root: str, log: Log) -> int:
    """Delete everything under `<root>/jobs/` and `<root>/pids/` (a crash left it) and log each job
    directory. The number of job directories removed. The caller has already stopped any recorded
    process and removed the containers (`Agent.prepare`)."""
    for name in os.listdir(pids_dir(root)) if os.path.isdir(pids_dir(root)) else []:
        discard(os.path.join(pids_dir(root), name))
    base = ensure_jobs_dir(root)
    removed = 0
    for name in sorted(os.listdir(base)):
        path = os.path.join(base, name)
        gone, held = discard(path)
        if gone:
            removed += 1
            log.info("leftover_deleted", job=name, bytes=held)
        else:
            log.error("leftover_not_deleted", job=name)
    return removed


def free_bytes(root: str) -> int:
    usage = shutil.disk_usage(root)
    return usage.free


def occupied_bytes(path: str) -> int:
    """The bytes the files under ``path`` take on its volume (`st_blocks` of 512 bytes, each inode
    once), read without changing anything: never a `chmod`, never through a link. What cannot be
    listed or read (a directory the entry closed, a file a container's user owns) is not counted, so
    the figure can only be low. 0 when ``path`` is gone."""
    total = 0
    seen: set[tuple[int, int]] = set()
    for directory, names, files in os.walk(path, followlinks=False):
        for name in names + files:
            try:
                info = os.lstat(os.path.join(directory, name))
            except OSError:
                continue
            key = (info.st_dev, info.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += getattr(info, "st_blocks", 0) * 512
    return total


def capacity(free: int, held: int, reserve: int) -> int:
    """The runner's disk for products from its three terms: the volume's ``free`` bytes plus the
    ``held`` bytes its live jobs' directories take, less the ``reserve``; never below zero."""
    return max(0, free + held - reserve)


class ProductReadings:
    """What each live job this runner holds has written of its product (`occupied_bytes` of its
    `out/`), by lease, each read again at most every ``refresh_seconds``. This assumes the launcher only
    adds to a job's `out/` while the job runs, so a reading older than the last write is lower and
    the capacity it adds to stays conservative. A job's directory is deleted before its lease is let
    go, so every call first checks `out/` with `lstat`: one that is gone, or is not a directory (a
    link included), counts 0 and its reading is dropped. A lease that is no longer held is forgotten.
    ``clock`` is `time.monotonic`; only a test passes another."""

    def __init__(self, refresh_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._refresh = refresh_seconds
        self._clock = clock
        self._read: dict[str, tuple[float, int]] = {}

    def total(self, held: dict[str, str]) -> int:
        """The bytes of every held job's product: ``held`` maps each live lease to its job directory."""
        now = self._clock()
        for lease in [lease for lease in self._read if lease not in held]:
            del self._read[lease]
        total = 0
        for lease, directory in held.items():
            out = os.path.join(directory, "out")
            try:
                is_dir = stat.S_ISDIR(os.lstat(out).st_mode)
            except OSError:
                is_dir = False
            if not is_dir:  # deleted (the job ended) or not a real directory: nothing is added back
                self._read.pop(lease, None)
                continue
            cached = self._read.get(lease)
            if cached is None or now - cached[0] >= self._refresh:
                cached = (now, occupied_bytes(out))
                self._read[lease] = cached
            total += cached[1]
        return total
