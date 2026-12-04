"""How many recordings a ``nemar-ica`` job decomposes at once on its GPU: the width rule
(docs/recipes.md, "Recordings at once").

A job whose device is ``cuda`` runs up to ``K`` fits at the same time, each in its own worker process
holding a share of the job's GPU memory (``cli.py`` runs them; ``common/device.py`` holds the share and
the events). The width ``W`` is the largest ``w`` at most ``K`` with ``w * (R + C) <= M + C``:

* ``M`` is the job's GPU memory, ``NEMAR_GPU_MEMORY_MB``, or the GPU's memory less
  ``GPU_RESERVE_MIB`` when the launcher passed no cap;
* ``C`` is one fit's CUDA context and libraries outside its allocator (``device.CONTEXT_MIB``);
* ``R`` is one fit's allocator peak, bounded before any fit from the headers:
  ``R = MARGIN * (R_TABLE[r] + 2 * r_b * max(0, n_max - TABLE_SAMPLES) * 8 bytes)``, where
  ``r_b = min(max_channels - 1, MAX_RANK)`` bounds every recording's rank (the largest channel count
  among the run's recordings), ``R_TABLE[r]`` is the measured peak at the smallest rank of the table
  at least ``r_b``, and ``n_max`` is the largest sample count among them: a recording longer than
  the table's adds about one copy of its data per extra sample.

Each fit's allocator is then limited to ``L = floor((M - (W - 1) * C) / W)``
(``device.share_limit_mb``). The values are measurements of one GPU (float64, block 131072): ``K``
is the best of one to five fits at once there, and ``R_TABLE`` one fit's allocator peak at
150,000 samples by rank.

On the CPU, and whenever the rule gives one, the run is today's run of one recording at a time.
``--ica-parallel N`` (1 to 8) takes ``N`` as asked, on the CPU too, for tests and manual runs; the
registry never passes it. The width is the job's at its start; an out-of-memory error lowers it, and
contention moves the job to the CPU (``tally.py``). The serving copy's input (``--input zarr``)
runs at width W too: its recordings are the index's stores, whose channel and sample counts the
index lists, and each worker reads through a source of its own (``zarr_input.ZarrSource.adopt``).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nemar_process.common import device
from nemar_process.common import width as width_rules
from nemar_process.common.recipe import Option

# The most recordings a job decomposes at once on one GPU.
K = 5
# One fit's allocator peak in mebibytes at TABLE_SAMPLES samples, by rank (float64, block 131072).
R_TABLE = ((16, 606), (32, 1184), (48, 1762), (64, 2340))
TABLE_SAMPLES = 150_000
MAX_RANK = 64
MARGIN = 1.25
BYTES_PER_VALUE = 8
# What a job leaves of the GPU's memory when the launcher passed no cap.
GPU_RESERVE_MIB = 1024
# What ``--ica-parallel`` takes (``width.requested_width``): ``auto`` or a width from 1 to 8.
AUTO = width_rules.AUTO
MAX_REQUESTED = width_rules.MAX_REQUESTED
requested_width = width_rules.requested_width
# A recording's size before any sample is read is the common reader's (``common/width.py``).
dimensions = width_rules.dimensions
store_dimensions = width_rules.store_dimensions


PARALLEL = Option(
    "ica_parallel",
    "--ica-parallel",
    requested_width,
    AUTO,
    "recordings decomposed at once, recorded: auto (on the GPU, as many as its memory holds, at most "
    "{}; on the CPU one) or a number from 1 to {}, taken as asked".format(K, MAX_REQUESTED),
)


def r_bound(max_channels: int) -> int:
    """The rank bound of a run: one less than its largest channel count, at most ``MAX_RANK``."""
    return max(0, min(max_channels - 1, MAX_RANK))


def table_mib(rank: int) -> int:
    """The table's allocator peak at the smallest measured rank at least ``rank``."""
    for measured, mib in R_TABLE:
        if measured >= rank:
            return mib
    raise ValueError("the table ends at rank {}".format(R_TABLE[-1][0]))


def r_mib(rank: int, n_max: int) -> int:
    """One fit's allocator bound in whole mebibytes (rounded up), from the run's rank bound and its
    longest recording's sample count."""
    extra = 2 * rank * max(0, n_max - TABLE_SAMPLES) * BYTES_PER_VALUE
    return math.ceil(MARGIN * (table_mib(rank) + extra / device.MIB))


def width_for(r: int, cap_mb: int) -> int:
    """The largest width at most ``K`` whose fits fit the job's memory, ``w * (R + C) <= M + C``;
    one when not even one fit does (the run is then today's)."""
    for width in range(K, 1, -1):
        if width * (r + device.CONTEXT_MIB) <= cap_mb + device.CONTEXT_MIB:
            return width
    return 1


@dataclass(frozen=True)
class Plan:
    """What the run decided about its width, as the dataset record states it (``facts``)."""

    requested: str | int
    width: int
    allocator_limit_mb: int | None = None
    r_bound: int | None = None
    r_mib: int | None = None

    def facts(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "width": self.width,
            "k": K,
            "allocator_limit_mb": self.allocator_limit_mb,
            "context_mib": device.CONTEXT_MIB,
            "r_bound": self.r_bound,
            "r_mib": self.r_mib,
        }


def plan_for(
    requested: str | int,
    on_gpu: bool,
    cap_mb: int | None,
    dimensions: Sequence[tuple[int, int] | None],
    count: int | None = None,
) -> Plan:
    """The run's plan from what was asked, the device, the job's GPU memory ``M`` (None: not known)
    and each recording's (channels, samples).

    On the CPU ``auto`` is one and a number is taken as asked. On the GPU ``auto`` is the rule
    (``width_for``), and one when a recording's size or the GPU's memory is not known; a number is
    taken as asked. Either way the width is at most ``count``, the recordings the run will run
    (at least one), so that a run of fewer recordings than the width gives each fit the larger
    share and states the width it ran at. The allocator limit is stated when the run splits the GPU
    between fits and its memory is known (each worker works out its own share,
    ``tally.allocator_cap_mb``)."""
    most = max(1, len(dimensions) if count is None else count)
    known = [found for found in dimensions if found is not None]
    rank = n_max = r = None
    if known and len(known) == len(dimensions):
        rank = r_bound(max(channels for channels, _ in known))
        n_max = max(samples for _, samples in known)
        r = r_mib(rank, n_max)
    if not on_gpu:
        return Plan(requested, min(most, 1 if requested == AUTO else int(requested)), None, rank, r)
    if requested == AUTO:
        chosen = 1 if r is None or cap_mb is None else width_for(r, cap_mb)
    else:
        chosen = int(requested)
    chosen = min(most, chosen)
    limit = device.share_limit_mb(cap_mb, chosen) if chosen > 1 and cap_mb is not None else None
    return Plan(requested, chosen, limit, rank, r)


# The probe: the GPU's memory, printed by a process of this interpreter that exits at once.
PROBE_CODE = "from nemar_process.common import device; print(device.gpu_memory_mib())"
PROBE_TIMEOUT_S = 120


def probed_gpu_memory_mib() -> int | None:
    """The GPU's memory in mebibytes, read in a process of its own (the parent of a job's workers
    never initializes CUDA), or None when it cannot be read."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
    try:
        done = subprocess.run(
            [sys.executable, "-c", PROBE_CODE],
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=True,
        )
        return int(done.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


# ---- the run's plan --------------------------------------------------------------------------

_PLAN: Plan | None = None


def width(options: Mapping[str, Any], environ: Mapping[str, str], recordings: Sequence[Any]) -> int:
    """The recipe's ``width`` hook: the run's width from ``--ica-parallel``, the device the run
    resolves to and its recordings' headers; the plan is kept for the dataset record (``facts``)."""
    from nemar_process.nemar_ica.options import Settings

    global _PLAN
    settings = Settings.from_options(options)
    requested = options.get(PARALLEL.name) or AUTO
    resolution = device.resolve("cpu" if settings.native else settings.device, environ)
    on_gpu = resolution.device == "cuda"
    cap = None
    found: list[tuple[int, int] | None] = []
    if on_gpu:
        cap = device.memory_cap_mb(environ)
        if cap is None:
            total = probed_gpu_memory_mib()
            cap = None if total is None else max(1, total - GPU_RESERVE_MIB)
    if on_gpu or requested != AUTO:
        found = [dimensions(recording) for recording in recordings]
    _PLAN = plan_for(requested, on_gpu, cap, found, count=len(recordings))
    return _PLAN.width


def facts() -> dict[str, Any] | None:
    """The run's plan as the dataset record states it, or None before a run decided one."""
    return None if _PLAN is None else _PLAN.facts()


def reset() -> None:
    global _PLAN
    _PLAN = None
