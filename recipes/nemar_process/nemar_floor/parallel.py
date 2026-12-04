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
  up); a recording whose size is not known, or a job whose memory is not known, gives one;
* the number of recordings the run will run (at least one).

``BASE_MIB`` and ``BYTES_PER_CHANNEL_SAMPLE`` are a measurement of one recording run by the floor at
width one on a dataset directory: a peak memory footprint of 370 MiB at 32 channels by 75,000
samples and of 2,510 MiB at 64 by 450,000 (arm64), a slope of about 85 bytes per channel-sample
(about ten float64 copies of the data at the peak) and about 200 MiB of interpreter and libraries;
the production job's resident peak of 354 MB sits under the rule. The command's own process, which
holds the table and the serving copy's index and loads no recording, is counted as one more
``BASE_MIB`` (``PARENT_MIB``).

Each worker pins its threads to the recipe's one, as a run of one recording at a time does
(``determinism.pinned_threads``), so the width is also the number of busy threads. A width-1 run
and a wider run write the same bytes, the clock aside: the rows of the recordings table are written
in discovery order, the dataset record's input block is merged from the workers' reads as a width-1
run states it, and the decisions file is built from the table after the last recording. The width is
not written into the product (no record of ``nemar-floor`` 1.0.0-b3 states one, so stating it would
be a new recipe version); it is the one line ``parallel width=...`` on standard error.

``--floor-parallel N`` (1 to 8) takes ``N`` as asked, at most the recordings the run will run, for
tests and manual runs; the registry never passes it.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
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
# eegprep-lean's peak bytes per channel-sample of a read (``PEAK_BYTES_PER_SAMPLE``): a store above
# the Zarr input's bound is skipped before any read, and does not size the rule.
ZARR_READ_PEAK_BYTES = 24
LARGEST = {
    "bids": io.MAX_CHANNEL_SAMPLES,
    "zarr": zarr_input.DEFAULT_MAX_BYTES // ZARR_READ_PEAK_BYTES,
}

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


def memory_width(memory_mib: int | None, r_mib: int | None) -> int:
    """The largest ``w`` with ``PARENT_MIB + w * R <= M``, at least one; one when either is unknown."""
    if memory_mib is None or r_mib is None:
        return 1
    return max(1, (memory_mib - PARENT_MIB) // r_mib)


@dataclass(frozen=True)
class Plan:
    """What the run decided about its width, as its line on standard error states it."""

    requested: str | int
    width: int
    cores: int
    memory_mib: int | None
    r_mib: int | None

    def line(self) -> str:
        return "parallel width={} requested={} cores={} memory_mib={} worker_mib={}".format(
            self.width,
            self.requested,
            self.cores,
            "unknown" if self.memory_mib is None else self.memory_mib,
            "unknown" if self.r_mib is None else self.r_mib,
        )


def plan_for(
    requested: str | int,
    cores: int,
    memory_mib: int | None,
    dimensions: Sequence[tuple[int, int] | None],
    input_kind: str,
    count: int,
) -> Plan:
    """The run's plan from what was asked, the job's cores and memory (None: not known), each
    recording's (channels, samples) and the input (``bids`` or ``zarr``), whose loader refuses a
    recording above ``LARGEST`` channel-samples before its samples are read, so such a recording sizes
    nothing. A number is taken as asked; ``auto`` is the rule of the module's docstring. Either way the
    width is at most ``count``."""
    largest = LARGEST[input_kind]
    most = max(1, count)
    sizes = [None if found is None else found[0] * found[1] for found in dimensions]
    loaded = [size for size in sizes if size is None or size <= largest]
    r = None
    if all(size is not None for size in loaded):
        r = worker_mib(max((size for size in loaded if size is not None), default=0))
    if requested == width_rules.AUTO:
        chosen = min(MAX_WIDTH, cpu_width(cores, input_kind), memory_width(memory_mib, r))
    else:
        chosen = int(requested)
    return Plan(requested, min(most, chosen), cores, memory_mib, r)


def width(options: Mapping[str, Any], environ: Mapping[str, str], recordings: Sequence[Any]) -> int:
    """The recipe's ``width`` hook: the run's width from ``--floor-parallel``, the job's cores and
    memory and its recordings' sizes (the index's for the serving copy, the headers' for a dataset
    directory), stated on standard error."""
    requested = options.get(PARALLEL.name) or width_rules.AUTO
    zarr = bool(recordings) and not isinstance(recordings[0], io.Recording)
    found = (
        [width_rules.dimensions(recording) for recording in recordings]
        if requested == width_rules.AUTO and len(recordings) > 1
        else []
    )
    plan = plan_for(
        requested,
        width_rules.job_cores(),
        width_rules.job_memory_mib(),
        found,
        "zarr" if zarr else "bids",
        len(recordings),
    )
    sys.stderr.write(plan.line() + "\n")
    sys.stderr.flush()
    return plan.width
