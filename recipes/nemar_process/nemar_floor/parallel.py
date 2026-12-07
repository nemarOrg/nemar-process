"""How many recordings a ``nemar-floor`` job runs at once on the CPU: the width rule
(docs/recipes.md, "Recordings at once on the CPU").

The floor is bound by its reads, not its arithmetic: a production job of 72 recordings on the Zarr
input, one at a time, took 311 s of wall time and 97 s of CPU time on a CPU runner that granted it 4
cores, so one recording kept about 0.31 of a core busy and the other cores waited on the network.
Running several recordings at once, each in a worker process of its own (``cli.run_at_once``),
overlaps one recording's reads with another's arithmetic. The width ``W`` is the smallest of:

* ``MAX_WIDTH`` (8), the job's read budget: a worker of a run of ``W`` reads with
  ``zarr_input.reads_per_worker(W) = max(1, 8 // W)`` requests in flight, so at ``W <= 8`` the job never
  has more than ``zarr_input.MAX_CONCURRENT_READS`` (8) in flight, as one recording at a time has;
  above 8 every worker would still take one and the job's total would grow past the budget;
* ``floor(C / F)``, the workers the job's cores keep busy: ``C`` is the job's whole CPUs
  (``width.job_cores``: its CPU set and its control group's quota, which is the container runtime's
  ``--cpus``), and ``F`` the share of a core one recording keeps busy on the run's input
  (``CPU_PERCENT``): 0.31 on the Zarr input, the measurement above (about 12 workers at 4 cores), and
  1 on a dataset directory, whose reads are local (one recording of 64 channels by 450,000 samples
  took 33.4 s of CPU over 33.6 s of wall time), so there the width is the cores; more workers than
  that would only queue on the quota;
* the memory fit, the largest ``w`` with ``PARENT_MIB + w * R <= M``: ``M`` is the job's memory limit
  (``width.job_memory_mib``: the control group's, at most the machine's), and ``R`` one worker's peak,
  bounded before any read from the largest recording the run will read,
  ``R = MARGIN * (BASE_MIB + BYTES_PER_CHANNEL_SAMPLE * channels * samples)`` in mebibytes (rounded
  up); a recording whose size is not known gives one;
* the number of recordings the run will run (at least one).

A job whose cores or memory were not limited (no control group sets a CPU quota and its CPU set is
every CPU, or no control group sets a memory limit: a runner that did not enforce limits, a manual
run) runs one recording at a time: the rule never sizes itself against the whole machine. A runner
that enforces limits gives the container both, so its jobs widen. The recordings are sized (their
headers read, on a dataset directory) only when the other bounds leave more than one.

``BASE_MIB`` and ``BYTES_PER_CHANNEL_SAMPLE`` are a measurement of one recording run by the floor at
width one on a dataset directory: a peak memory footprint of 370 MiB at 32 channels by 75,000
samples and of 2,510 MiB at 64 by 450,000 (arm64), a slope of about 85 bytes per channel-sample
(about ten float64 copies of the data at the peak) and about 200 MiB of interpreter and libraries;
the production job's resident peak of 354 MB sits under the rule. The command's own process holds
the table and the serving copy's index, and before the first recording reads every recording once
for the survey of the dataset's mains (``Recipe.prepare``); it then releases that memory
(``release_memory``: the garbage collector, then glibc's ``malloc_trim``), as each recording does
when it starts, and is counted as one more ``BASE_MIB`` (``PARENT_MIB``). ``malloc_trim`` shrinks
only the main heap, and the survey's reads run on threads whose heaps glibc shrinks only by a free
past its trim threshold, which a large free raises; so before the survey, and in each worker before
its first recording, ``fix_malloc_thresholds`` fixes glibc's trim and mmap thresholds (``mallopt``)
and the thread heaps return what they free. Both settings apply under glibc only, as in the image.

Each worker pins its threads to the recipe's one, as a run of one recording at a time does
(``determinism.pinned_threads``), so the width is also the number of busy threads. A width-1 run
and a wider run write the same bytes, the clock aside: the rows of the recordings table are written
in discovery order, the dataset record's input block is merged from the workers' reads as a width-1
run states it, and the decisions file is built from the table after the last recording. The width is
not written into the product (no record of ``nemar-floor`` 1.0.0-b3 states one, so stating it would
be a new recipe version); it is the one line ``parallel width=...`` on standard error.

``--floor-parallel N`` (1 to 8) takes ``N`` as asked, at most ``MAX_WIDTH`` and the recordings the
run will run, for tests and manual runs; the registry never passes it.
"""

from __future__ import annotations

import ctypes
import gc
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nemar_process.common import io, zarr_input
from nemar_process.common import width as width_rules
from nemar_process.common.recipe import Option

# The job's read budget: the most recordings at once whose workers' reads stay within it.
MAX_WIDTH = zarr_input.MAX_CONCURRENT_READS
# The share of a core one recording keeps busy, in hundredths, by input: on the Zarr input 97 s of
# CPU over 311 s of wall time (a production job of 72 recordings), on a dataset directory all of it.
CPU_PERCENT = {"zarr": 31, "bids": 100}
# One worker's peak: the interpreter and libraries, and the bytes per channel-sample of the largest
# recording, with a margin.
BASE_MIB = 256
BYTES_PER_CHANNEL_SAMPLE = 88
MARGIN = 1.25
# The command's own process while the workers run.
PARENT_MIB = BASE_MIB

PARALLEL = Option(
    "floor_parallel",
    "--floor-parallel",
    width_rules.requested_width,
    width_rules.AUTO,
    "recordings run at once: auto (as many as the job's cores keep busy and its memory holds, at "
    "most {}) or a number from 1 to {}, taken as asked".format(
        MAX_WIDTH, width_rules.MAX_REQUESTED
    ),
)


def cpu_width(cores: int, input_kind: str) -> int:
    """The workers ``cores`` whole CPUs keep busy on the input: ``floor(cores / F)``, at least one."""
    return max(1, cores * 100 // CPU_PERCENT[input_kind])


def worker_mib(channel_samples: int) -> int:
    """One worker's peak in whole mebibytes (rounded up) for a recording of ``channel_samples``."""
    return math.ceil(
        MARGIN * (BASE_MIB + BYTES_PER_CHANNEL_SAMPLE * channel_samples / width_rules.MIB)
    )


def largest(input_kind: str) -> int:
    """The most channel-samples the input loads: a larger recording is refused before its samples are
    read (the header check's limit on a dataset directory; on the Zarr input the read's bound over
    eegprep-lean's own peak bytes per channel-sample), so it sizes nothing."""
    if input_kind == "zarr":
        from eegprep_lean.recording import PEAK_BYTES_PER_SAMPLE

        return zarr_input.DEFAULT_MAX_BYTES // PEAK_BYTES_PER_SAMPLE
    return io.MAX_CHANNEL_SAMPLES


def memory_width(memory_mib: int | None, r_mib: int | None) -> int:
    """The largest ``w`` with ``PARENT_MIB + w * R <= M``, at least one; one when either is unknown."""
    if memory_mib is None or r_mib is None:
        return 1
    return max(1, (memory_mib - PARENT_MIB) // r_mib)


def release_memory() -> bool:
    """Return to the system what the process no longer holds: the garbage collector, then glibc's
    ``malloc_trim(0)``. Where the C library has no ``malloc_trim`` (macOS, musl) only the collector
    runs. True when the trim ran."""
    gc.collect()
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError):  # no C library, or one without the symbol
        return False
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    trim(0)
    return True


def fix_malloc_thresholds() -> bool:
    """Fix glibc's trim and mmap thresholds at 128 KiB (``mallopt``), which also stops the C library
    from raising them after a large free. Raised, the trim threshold is past anything a thread's heap
    frees at its top, and ``malloc_trim`` reaches only the main heap's, so the heaps of the survey's
    reader threads kept what they had freed; fixed, a thread's heap returns its freed top as glibc's
    main heap does. Where the C library has no ``mallopt`` (macOS) or does not take the setting
    (musl) nothing changes. True when both settings took."""
    try:
        mallopt = ctypes.CDLL(None).mallopt
    except (AttributeError, OSError):  # no C library, or one without the symbol
        return False
    mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
    mallopt.restype = ctypes.c_int
    trim = mallopt(-1, 131072)  # M_TRIM_THRESHOLD
    mmap = mallopt(-3, 131072)  # M_MMAP_THRESHOLD
    return trim == 1 and mmap == 1


def unknown(value: int | None) -> str:
    return "unknown" if value is None else str(value)


@dataclass(frozen=True)
class Plan:
    """What the run decided about its width, as its line on standard error states it."""

    requested: str | int
    width: int
    cores: int | None
    memory_mib: int | None
    r_mib: int | None

    def line(self) -> str:
        return "parallel width={} requested={} cores={} memory_mib={} worker_mib={}".format(
            self.width,
            self.requested,
            unknown(self.cores),
            unknown(self.memory_mib),
            unknown(self.r_mib),
        )


def plan_for(
    requested: str | int,
    cores: int | None,
    memory_mib: int | None,
    sizes: Callable[[], Sequence[tuple[int, int] | None]],
    input_kind: str,
    count: int,
) -> Plan:
    """The run's plan from what was asked, the job's cores and memory (None: not limited), the
    recordings' (channels, samples) as ``sizes`` reads them, the input (``bids`` or ``zarr``) and the
    recordings the run will run. A number is taken as asked, at most ``MAX_WIDTH`` and ``count``.
    ``auto`` is the rule of the module's docstring; ``sizes`` is called only when the read budget,
    the cores and the count leave more than one and the memory is known, and a recording above
    ``largest`` sizes nothing."""
    most = max(1, count)
    if requested != width_rules.AUTO:
        return Plan(requested, min(MAX_WIDTH, int(requested), most), cores, memory_mib, None)
    if cores is None or memory_mib is None:
        return Plan(requested, 1, cores, memory_mib, None)
    bound = min(MAX_WIDTH, cpu_width(cores, input_kind), most)
    if bound == 1:
        return Plan(requested, 1, cores, memory_mib, None)
    limit = largest(input_kind)
    loaded = [
        None if found is None else found[0] * found[1]
        for found in sizes()
        if found is None or found[0] * found[1] <= limit
    ]
    r = None
    if loaded and all(size is not None for size in loaded):
        r = worker_mib(max(size for size in loaded if size is not None))
    return Plan(requested, min(bound, memory_width(memory_mib, r)), cores, memory_mib, r)


def width(options: Mapping[str, Any], environ: Mapping[str, str], recordings: Sequence[Any]) -> int:
    """The recipe's ``width`` hook: the run's width from ``--floor-parallel``, the job's cores and
    memory and its recordings' sizes (the index's for the serving copy, the headers' for a dataset
    directory), stated on standard error."""
    requested = options.get(PARALLEL.name) or width_rules.AUTO
    zarr = bool(recordings) and not isinstance(recordings[0], io.Recording)
    plan = plan_for(
        requested,
        width_rules.job_cores(),
        width_rules.job_memory_mib(),
        lambda: [width_rules.dimensions(recording) for recording in recordings],
        "zarr" if zarr else "bids",
        len(recordings),
    )
    sys.stderr.write(plan.line() + "\n")
    sys.stderr.flush()
    return plan.width
