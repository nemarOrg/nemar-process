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

The job's own memory bounds the width too (``host_width``). Each worker holds a whole recording on
the host while the floor's steps, ASR and the labels run on it, so under ``auto`` on the GPU the
width is the smallest of the GPU rule above, the number of recordings, and the largest ``w`` with
``P + w * H <= M_job``, in mebibytes:

* ``M_job`` is the job's memory limit, read once from the kernel (``width.job_memory_mib``: the
  tightest ``memory.max`` of the process's control group and the groups above it, which is the
  container runtime's ``--memory`` under Docker, Podman and Apptainer alike);
* ``H = ceil(MARGIN * (HOST_BASE_MIB + HOST_BYTES_PER_CHANNEL_SAMPLE * c / 2**20)) + S`` is one
  worker's estimated peak for ``c``, the most channel-samples of any recording the input will load
  (a recording above ``nemar_floor.parallel.largest`` is refused by its loader before it is read and
  sizes nothing). ``HOST_BYTES_PER_CHANNEL_SAMPLE`` is the floor's own figure, because a worker runs
  the floor's steps on the whole recording; ``HOST_BASE_MIB``, the part of a worker that does not
  grow with the recording (the interpreter, eegprep, torch with its CUDA libraries, the labeling
  runtime), is measured on a 24 GiB GPU workstation, 2026-12-05: the smallest whole value at which
  ``H``, before rounding up, is at least 1.10 times the peak of every run measured there (six
  peaks, the ``memory.peak`` of the job's control group: five fits, one at a time, on recordings
  of 3,852,750 to 77,040,000 channel-samples, and one load of 86,087,500 channel-samples that
  ended before any fit; nothing larger has been measured). The bound counts every worker at one
  fit's whole peak on purpose:
  five fits at once peaked at 8503 MiB where it counts 14,306, and one measurement does not show
  how much of that difference is held once per job;
* ``P = PARENT_MIB + S`` is the command's own process, which holds the table and the index and never
  imports torch;
* ``S = ceil(STORED_FLOOR_PERCENT * b / (100 * 2**20))`` is the stored floor (``--floor-decisions``)
  each process holds, from the file's ``b`` bytes, and zero without one.

``H`` is rounded up and ``M_job`` and the width down, so every rounding is toward fewer fits. A job
whose limit cannot be read (no control group sets one) runs one recording at a time, and so does a
run with a recording, or a stored floor, whose size is not known; none of them is refused. When
the limit and every size are known and not even one fit is held, the run is refused before
anything is fit
(``RunRefused(REFUSAL)``: ``run_refused: job_memory_short``, exit 2), never left to the kernel's
out-of-memory kill. The bound does not model a fit moved to the CPU, whose working arrays (at most
``R``) are then on the host: the margin holds that at the sizes measured so far.

On the CPU, and whenever the rule gives one, the run is today's run of one recording at a time: no
size and no limit is read there, and nothing is refused. ``--ica-parallel N`` (1 to 8) takes ``N``
as asked, on the CPU too, with no memory bound and no refusal, for tests and manual runs; the
registry never passes it. Every run states its plan in one line on standard error (``Plan.line``).
The width is the job's at its start; an out-of-memory error lowers it, and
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

from nemar_process.common import device, io
from nemar_process.common import width as width_rules
from nemar_process.common.recipe import Option, RunRefused
from nemar_process.nemar_floor import parallel as floor_parallel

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
# One worker's peak on the host: the part that does not grow with the recording (measured on a
# 24 GiB GPU workstation, 2026-12-05: the smallest whole value at which H, before rounding up, is
# at least 1.10 times every peak measured there), and the bytes per channel-sample of the largest
# recording the run will load (the floor's figure: a worker runs the floor's steps on the whole
# recording), under MARGIN.
HOST_BASE_MIB = 1521
HOST_BYTES_PER_CHANNEL_SAMPLE = 88
# The command's own process while the workers run (the floor's figure).
PARENT_MIB = 256
# What each process holds of a stored floor, in hundredths of the file's size.
STORED_FLOOR_PERCENT = 420
# The word of a run whose job memory cannot hold one fit (``run_refused: <word>``, exit 2).
REFUSAL = "job_memory_short"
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


def stored_mib(stored_bytes: int) -> int:
    """What one process holds of a stored floor of ``stored_bytes`` bytes, in whole mebibytes
    (rounded up, in whole-number arithmetic); zero without one."""
    return -(-STORED_FLOOR_PERCENT * max(0, stored_bytes) // (100 * width_rules.MIB))


def host_mib(channel_samples: int, stored_bytes: int = 0) -> int:
    """One worker's estimated peak on the host in whole mebibytes (rounded up) for a recording of
    ``channel_samples``, with the stored floor it holds: ``H``."""
    data = HOST_BYTES_PER_CHANNEL_SAMPLE * channel_samples / width_rules.MIB
    return math.ceil(MARGIN * (HOST_BASE_MIB + data)) + stored_mib(stored_bytes)


def host_width(memory_mib: int, channel_samples: int, stored_bytes: int = 0) -> int:
    """The fits a job memory of ``memory_mib`` holds beside the command's own process,
    ``floor((M - P) / H)``: zero when not even one is held, and not capped at ``K``."""
    parent = PARENT_MIB + stored_mib(stored_bytes)
    return max(0, (memory_mib - parent) // host_mib(channel_samples, stored_bytes))


def unknown(value: int | None) -> str:
    return "unknown" if value is None else str(value)


@dataclass(frozen=True)
class Plan:
    """What the run decided about its width, as the dataset record states it (``facts``) and as its
    line on standard error does (``line``). The fields after ``r_mib`` are the line's alone."""

    requested: str | int
    width: int
    allocator_limit_mb: int | None = None
    r_bound: int | None = None
    r_mib: int | None = None
    device: str = "cpu"
    gpu_width: int | None = None
    memory_width: int | None = None
    memory_mib: int | None = None
    worker_mib: int | None = None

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

    def line(self) -> str:
        """The plan on standard error: the GPU rule's width and the memory bound before the
        minimum, the job's memory and one worker's estimated peak, ``unknown`` for a value that
        was not read."""
        return (
            "parallel width={} requested={} device={} gpu_width={} memory_width={} "
            "memory_mib={} worker_mib={}"
        ).format(
            self.width,
            self.requested,
            self.device,
            unknown(self.gpu_width),
            unknown(self.memory_width),
            unknown(self.memory_mib),
            unknown(self.worker_mib),
        )


class JobMemoryShort(RunRefused):
    """The refusal of a run whose job memory cannot hold one fit, with the plan it was refused at
    (width zero), so that the hook states its numbers before the command reports the word."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(REFUSAL)
        self.plan = plan


def plan_for(
    requested: str | int,
    on_gpu: bool,
    cap_mb: int | None,
    dimensions: Sequence[tuple[int, int] | None],
    count: int | None = None,
    *,
    memory_mib: int | None = None,
    input_kind: str = "bids",
    stored_bytes: int | None = 0,
) -> Plan:
    """The run's plan from what was asked, the device, the job's GPU memory ``M`` (None: not known)
    and each recording's (channels, samples); and, for ``auto`` on the GPU, the job's memory limit
    ``memory_mib`` (None: no limit could be read), the input (``bids`` or ``zarr``) and the size of
    the stored floor's file (zero without one, None when its size is not known).

    On the CPU ``auto`` is one and a number is taken as asked. On the GPU a number is taken as
    asked, and ``auto`` is the smaller of the GPU rule (``width_for``; one when the GPU's memory is
    not known) and the memory bound (``host_width`` for the largest recording the input will load;
    not applied when it will load none). ``auto`` is one when a recording's size, the job's
    memory limit or the stored floor's size is not known, and nothing is refused then. When all
    are known and the memory holds not even one fit, the run is refused (``JobMemoryShort``, a
    ``RunRefused``). Either way
    the width is at most ``count``, the recordings the run will run (at least one), so that a run
    of fewer recordings than the width gives each fit the larger share and states the width it ran
    at. The allocator limit is stated when the run splits the GPU between fits and its memory is
    known (each worker works out its own share, ``tally.allocator_cap_mb``)."""
    most = max(1, len(dimensions) if count is None else count)
    known = [found for found in dimensions if found is not None]
    rank = n_max = r = None
    if known and len(known) == len(dimensions):
        rank = r_bound(max(channels for channels, _ in known))
        n_max = max(samples for _, samples in known)
        r = r_mib(rank, n_max)
    if not on_gpu:
        return Plan(requested, min(most, 1 if requested == AUTO else int(requested)), None, rank, r)
    gpu = fits = worker = None
    if requested != AUTO:
        chosen = int(requested)
    else:
        gpu = None if r is None or cap_mb is None else width_for(r, cap_mb)
        most_loaded = floor_parallel.largest(input_kind)
        sizes = (channels * samples for channels, samples in known)
        loaded = [size for size in sizes if size <= most_loaded]
        if r is not None and loaded and stored_bytes is not None:
            worker = host_mib(max(loaded), stored_bytes)
            if memory_mib is not None:
                fits = host_width(memory_mib, max(loaded), stored_bytes)
        if r is None or memory_mib is None or stored_bytes is None:
            chosen = 1  # a size or the job's limit is not known: one at a time, never refused
        elif fits is None:
            chosen = gpu or 1  # the input will load no recording: nothing to hold
        elif fits < 1:
            raise JobMemoryShort(
                Plan(requested, 0, None, rank, r, "cuda", gpu, fits, memory_mib, worker)
            )
        else:
            chosen = min(gpu or 1, fits)
    chosen = min(most, chosen)
    limit = device.share_limit_mb(cap_mb, chosen) if chosen > 1 and cap_mb is not None else None
    return Plan(requested, chosen, limit, rank, r, "cuda", gpu, fits, memory_mib, worker)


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
    resolves to, its recordings' headers and, for ``auto`` on the GPU, the job's memory limit (read
    once, here, in the command's own process, which shares its control group with its workers) and
    the stored floor's size. The plan is stated on standard error and kept for the dataset record
    (``facts``); a run whose memory cannot hold one fit states its plan and is refused
    (``RunRefused``)."""
    from nemar_process.nemar_ica.options import FLOOR_DECISIONS, Settings

    global _PLAN
    _PLAN = None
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
    memory = None
    stored: int | None = 0
    if on_gpu and requested == AUTO:
        memory = width_rules.job_memory_mib()
        floor = options.get(FLOOR_DECISIONS.name)
        if floor is not None:
            stored = floor.size  # None for a file that could not be read: the run is one at a time
    zarr = bool(recordings) and not isinstance(recordings[0], io.Recording)
    try:
        plan = plan_for(
            requested,
            on_gpu,
            cap,
            found,
            count=len(recordings),
            memory_mib=memory,
            input_kind="zarr" if zarr else "bids",
            stored_bytes=stored,
        )
    except JobMemoryShort as refusal:
        state(refusal.plan)
        raise
    state(plan)
    _PLAN = plan
    return plan.width


def state(plan: Plan) -> None:
    """The plan's one line on standard error."""
    sys.stderr.write(plan.line() + "\n")
    sys.stderr.flush()


def facts() -> dict[str, Any] | None:
    """The run's plan as the dataset record states it, or None before a run decided one."""
    return None if _PLAN is None else _PLAN.facts()


def reset() -> None:
    global _PLAN
    _PLAN = None
