"""What a recipe's width rule reads: the cores and memory the job was granted, each recording's
size before any sample is read, and what was asked on the command line (``Recipe.width``;
docs/recipes.md, "Recordings at once").

The job learns its cores and its memory from the kernel, not from a variable: the launcher keeps
``NEMAR_CPUS`` and ``NEMAR_MEMORY_MB`` outside the container (docs/launcher.md, "Limits") and gives
them to the container runtime as ``--cpus`` and ``--memory``, which become the container's control
group limits (``cpu.max`` and ``memory.max`` on cgroup v2), and a scheduler's allocation is a CPU set
and a control group too. So:

* ``job_cores``: the CPUs this process may run on (``os.sched_getaffinity``, where the platform has
  it, else ``os.cpu_count``), at most the whole CPUs of the tightest CPU quota of the process's own
  control group and every group above it (``cpu.max``; ``cpu.cfs_quota_us`` over ``cpu.cfs_period_us``
  on cgroup v1), and at least one; None when neither a quota nor the CPU set grants fewer than the
  machine's CPUs;
* ``job_memory_mib``: the tightest memory limit of the same groups (``memory.max``;
  ``memory.limit_in_bytes`` on cgroup v1), at most the machine's physical memory; None when no group
  sets one.

None is a job that was given no limit (a runner that did not enforce limits, a manual run), and a
width rule then runs one recording at a time rather than size itself against the whole machine.

The control group is the one ``/proc/self/cgroup`` names, looked up under ``/sys/fs/cgroup``: with a
private cgroup namespace (Docker, Podman) that is ``/`` and the mount is the container's own group;
without one (Apptainer) it is the group's full path on the host's hierarchy. A level that cannot be
read limits nothing. Both read under ``ROOT``, ``/`` in a run; a test points it, or passes ``root``,
at a directory of real files laid out the same way.
"""

from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nemar_process.common import headers, io

MIB = 1 << 20
# What a recipe's ``--<recipe>-parallel`` option takes: ``auto`` or a width from 1 to MAX_REQUESTED.
AUTO = "auto"
MAX_REQUESTED = 8
WHOLE = re.compile(r"[1-9][0-9]{0,2}")
# The header check's own limit: a recording above it fails at its load, and does not size a rule.
MAX_VALUES = io.MAX_CHANNEL_SAMPLES
# Where ``/proc`` and ``/sys`` are read from.
ROOT = Path("/")
# cgroup v1 writes a number near 2**63 (rounded to a page) for "no limit".
V1_UNLIMITED = 1 << 62


def requested_width(text: str) -> str | int:
    """``auto``, or a whole number from 1 to ``MAX_REQUESTED`` (``ValueError`` is a usage error)."""
    if text == AUTO:
        return AUTO
    if not WHOLE.fullmatch(text) or not 1 <= int(text) <= MAX_REQUESTED:
        raise ValueError("auto or a whole number from 1 to {}".format(MAX_REQUESTED))
    return int(text)


# ---- the job's cores and memory ----------------------------------------------------------------


def _groups(root: Path) -> list[tuple[str, str]]:
    """``(controllers, path)`` of each line of ``/proc/self/cgroup``; none when it cannot be read.
    cgroup v2's one line has empty controllers."""
    try:
        text = (root / "proc" / "self" / "cgroup").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    found = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[2].startswith("/"):
            found.append((parts[1], parts[2]))
    return found


def _levels(mount: Path, path: str) -> list[Path]:
    """The directories of a control group and of every group above it, up to the mount's root."""
    relative = [part for part in path.split("/") if part]
    return [mount.joinpath(*relative[:depth]) for depth in range(len(relative), -1, -1)]


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None


def _tightest(
    root: Path, v1_controller: str, read_level: Callable[[Path, bool], float | None]
) -> float | None:
    """The smallest limit any level states, cgroup v2's hierarchy and the v1 controller's alike;
    None when no level states one."""
    limits: list[float] = []
    for controllers, path in _groups(root):
        if controllers == "":
            mount, v1 = root / "sys" / "fs" / "cgroup", False
        elif v1_controller in controllers.split(","):
            mount, v1 = root / "sys" / "fs" / "cgroup" / controllers, True
            if not mount.is_dir():
                mount = root / "sys" / "fs" / "cgroup" / v1_controller
        else:
            continue
        for level in _levels(mount, path):
            found = read_level(level, v1)
            if found is not None:
                limits.append(found)
    return min(limits) if limits else None


def _cpu_limit(level: Path, v1: bool) -> float | None:
    """The CPUs a level's quota allows, or None when it sets none or cannot be read."""
    if v1:
        quota, period = _read(level / "cpu.cfs_quota_us"), _read(level / "cpu.cfs_period_us")
    else:
        text = _read(level / "cpu.max")
        if text is None:
            return None
        quota, _, period = text.partition(" ")
    try:
        allowed, length = int(quota or ""), int(period or "")
    except ValueError:
        return None  # "max", or nothing readable
    if allowed <= 0 or length <= 0:
        return None  # v1's -1 is no quota
    return allowed / length


def _memory_limit(level: Path, v1: bool) -> float | None:
    """A level's memory limit in bytes, or None when it sets none or cannot be read."""
    text = _read(level / ("memory.limit_in_bytes" if v1 else "memory.max"))
    try:
        limit = int(text or "")
    except ValueError:
        return None  # "max", or nothing readable
    if limit <= 0 or (v1 and limit >= V1_UNLIMITED):
        return None
    return float(limit)


def cpu_quota(root: Path | None = None) -> float | None:
    """The CPUs the tightest quota of the process's control group and the groups above it allows,
    or None when no group sets one."""
    return _tightest(ROOT if root is None else root, "cpu", _cpu_limit)


def memory_limit_bytes(root: Path | None = None) -> int | None:
    """The tightest memory limit of the process's control group and the groups above it, in bytes,
    or None when no group sets one."""
    found = _tightest(ROOT if root is None else root, "memory", _memory_limit)
    return None if found is None else int(found)


def job_cores(root: Path | None = None) -> int | None:
    """The whole CPUs the job was granted, at least one: its CPU set, at most the whole CPUs of its
    control groups' tightest quota. None when nothing grants it fewer than the machine's (no quota,
    and a CPU set of every CPU): the job was given no limit, and a rule never sizes itself against
    the whole machine."""
    affinity = getattr(os, "sched_getaffinity", None)
    machine = os.cpu_count() or 1
    allowed = len(affinity(0)) if affinity is not None else machine
    quota = cpu_quota(root)
    if quota is None:
        return allowed if allowed < machine else None
    return max(1, min(allowed, math.floor(quota)))


def physical_memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None


def job_memory_mib(root: Path | None = None, physical: int | None = None) -> int | None:
    """The job's memory limit in whole mebibytes (rounded down): its control groups' tightest limit,
    at most ``physical`` bytes (the machine's memory by default). None when no group sets one: the
    job was given no limit, and a rule never sizes itself against the whole machine."""
    limit = memory_limit_bytes(root)
    if limit is None:
        return None
    physical = physical_memory_bytes() if physical is None else physical
    return min(limit, physical or limit) // MIB


# ---- each recording's size ---------------------------------------------------------------------


def _channels(recording: io.Recording) -> int:
    """The channel count a recording's header declares (``ValueError`` when it declares none)."""
    path = recording.abs_path
    extension = recording.extension.lower()
    if extension in (".edf", ".bdf"):
        with path.open("rb") as handle:
            fixed = handle.read(256)
        if len(fixed) < 256:
            raise ValueError("an EDF or BDF file starts with a header of 256 bytes")
        return int(fixed[252:256].decode("ascii").strip())
    if extension == ".vhdr":
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
        section = None
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().casefold()
            elif section == "common infos" and "=" in line:
                key, value = line.split("=", 1)
                if key.strip().casefold() == "numberofchannels":
                    return int(value.strip())
        raise ValueError("a BrainVision header declares NumberOfChannels")
    if extension == ".set":
        import numpy as np
        import scipy.io

        found = scipy.io.loadmat(str(path), variable_names=["nbchan"], appendmat=False)
        if "nbchan" not in found:
            eeg = scipy.io.loadmat(
                str(path), variable_names=["EEG"], struct_as_record=False, appendmat=False
            )["EEG"][0, 0]
            found = {"nbchan": eeg.nbchan}
        return int(np.asarray(found["nbchan"]).reshape(-1)[0])
    raise ValueError("no header reader for this format")


def store_dimensions(store: Any) -> tuple[int, int] | None:
    """A store of the serving copy's index: the channel and sample counts its one EEG group lists, or
    None when it lists no EEG group or more than one (the Zarr input reads only such a store)."""
    groups = [group for group in store.groups if group.modality.upper() == "EEG"]
    if len(groups) != 1:
        return None
    return int(groups[0].n_channels), int(groups[0].n_samples)


def dimensions(recording: Any, max_values: int = MAX_VALUES) -> tuple[int, int] | None:
    """A recording's channel count and sample count before any sample is read, or None when they are
    not known: for a store of the serving copy's index, what the index lists (``store_dimensions``);
    for a recording of a dataset directory, the count of values the header check works out
    (``headers.read``) divided by the channels its header declares, read only from a regular file
    inside the dataset directory whose header names only its own companions inside it (the loader's
    own check, ``headers.vetted``), so a link out of the directory, a pipe or a device is never
    opened and sizes nothing. Its size is not judged: a recording above the loader's limit
    (``max_values``) still states its size, and a width rule leaves out a recording its loader will
    refuse, so one such recording does not keep the run at width one."""
    if not isinstance(recording, io.Recording):
        return store_dimensions(recording)
    path = recording.abs_path
    try:
        # nothing is opened before the recording is known to be a regular file inside the dataset
        # directory; its header must name only its own companions inside it (the loader's check)
        if not headers.inside(path, recording.root) or not stat.S_ISREG(path.stat().st_mode):
            return None
        values = headers.vetted(path, max_values, recording.root).values
        channels = _channels(recording)
    except Exception:  # noqa: BLE001  an unread size only keeps the run at width one
        return None
    if values is None or channels < 1:
        return None
    return channels, values // channels
