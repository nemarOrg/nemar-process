"""``nemar-floor`` runs several recordings at once on the CPU (docs/recipes.md, "Recordings at once
on the CPU"; ``nemar_floor/parallel.py``).

The job's cores and memory are read from real files laid out as ``/proc/self/cgroup`` and
``/sys/fs/cgroup`` are, for cgroup v2 and v1. The rule is a pure function, tested at its boundaries:
the read budget, the cores over the measured CPU share, the memory fit and its floor of one. The hook
is the recipe's own, on a job whose control group grants four CPUs. The runs are the command in
processes of its own, on a dataset directory and on the local stand-in for NEMAR's Zarr hosts, at width
three (``--floor-parallel 3``, the first recording held until the other two are placed, so it ends
last) and at width one: every file is the same bytes, the records and the dataQuality document but for
the clock, and the table and the decisions file are in discovery order.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import platform
import subprocess
import sys
import threading
import weakref
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import zarr_support as z
from nemar_process.common import width as width_rules
from nemar_process.common import zarr_input
from nemar_process.nemar_floor import RECIPE, parallel
from parallel_support import hooked
from recipe_support import ROOT, correlated_channels, edf_bytes, sphere_positions, write_set
from zarr_support import served  # noqa: F401  fixture

GIB = 1 << 30
LABEL = "nemarfloor"
NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
SUBJECTS = ("sub-01", "sub-02", "sub-03")
STORES = (z.EEG_ONE, z.EEG_TWO, z.EEG_MU)


def machine_cores() -> int:
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)


# ---- the job's cores and memory, from the control groups ----------------------------------------


def lay_out(root: Path, cgroup: str, files: dict[str, str]) -> Path:
    """``root`` as ``/``: ``/proc/self/cgroup`` with ``cgroup``, and each file under
    ``/sys/fs/cgroup``."""
    (root / "proc" / "self").mkdir(parents=True)
    (root / "proc" / "self" / "cgroup").write_text(cgroup, encoding="utf-8")
    for name, text in files.items():
        path = root / "sys" / "fs" / "cgroup" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="ascii")
    return root


def test_cgroup_v2_the_tightest_quota_and_limit_of_the_group_and_those_above_it(tmp_path):
    root = lay_out(
        tmp_path,
        "0::/user.slice/job.scope\n",
        {
            "cpu.max": "max 100000",  # the root of the mount: no quota
            "user.slice/cpu.max": "800000 100000",
            "user.slice/memory.max": str(64 * GIB),
            "user.slice/job.scope/cpu.max": "400000 100000",  # --cpus 4
            "user.slice/job.scope/memory.max": str(16 * GIB),  # --memory 16384m
        },
    )
    assert width_rules.cpu_quota(root) == 4.0
    assert width_rules.memory_limit_bytes(root) == 16 * GIB
    assert width_rules.job_cores(root) == min(machine_cores(), 4)
    assert width_rules.job_memory_mib(root, physical=128 * GIB) == 16 * 1024
    # the machine's memory bounds a limit above it
    assert width_rules.job_memory_mib(root, physical=8 * GIB) == 8 * 1024


def test_cgroup_v2_a_group_above_the_jobs_own_can_be_the_tighter(tmp_path):
    root = lay_out(
        tmp_path,
        "0::/user.slice/runner.slice/job.scope\n",
        {
            "user.slice/cpu.max": "200000 100000",  # two CPUs for everything under it
            "user.slice/memory.max": str(3 * GIB),
            "user.slice/runner.slice/cpu.max": "max 100000",
            "user.slice/runner.slice/memory.max": "max",
            "user.slice/runner.slice/job.scope/cpu.max": "600000 100000",
            "user.slice/runner.slice/job.scope/memory.max": str(16 * GIB),
        },
    )
    assert width_rules.cpu_quota(root) == 2.0
    assert width_rules.memory_limit_bytes(root) == 3 * GIB
    assert width_rules.job_memory_mib(root, physical=128 * GIB) == 3 * 1024


def test_a_private_namespace_reads_the_mount_root_and_a_fraction_rounds_down(tmp_path):
    root = lay_out(tmp_path, "0::/\n", {"cpu.max": "150000 100000", "memory.max": str(3 * GIB + 5)})
    assert width_rules.cpu_quota(root) == 1.5
    assert width_rules.job_cores(root) == 1  # 1.5 CPUs is one whole CPU
    assert width_rules.job_memory_mib(root, physical=128 * GIB) == 3 * 1024  # rounded down


def test_job_memory_bytes_uses_the_grant_then_physical_memory_then_the_fallback(tmp_path):
    root = lay_out(tmp_path, "0::/job\n", {"job/memory.max": str(3 * GIB + 1000)})
    assert width_rules.job_memory_bytes(root, physical=8 * GIB) == 3 * GIB
    assert width_rules.job_memory_bytes(root, physical=2 * GIB) == 2 * GIB
    (root / "sys/fs/cgroup/job/memory.max").write_text("max")
    assert width_rules.job_memory_bytes(root, physical=8 * GIB + 42) == 8 * GIB + 42
    assert width_rules.job_memory_bytes(root, physical=0) == 2 * GIB


def test_no_limit_anywhere_is_no_limit_and_never_the_machine(tmp_path):
    root = lay_out(tmp_path, "0::/job\n", {"job/cpu.max": "max 100000", "job/memory.max": "max"})
    assert width_rules.cpu_quota(root) is None
    assert width_rules.memory_limit_bytes(root) is None
    assert width_rules.job_memory_mib(root, physical=32 * GIB) is None
    # nothing readable at all
    assert width_rules.cpu_quota(tmp_path / "nothing") is None
    assert width_rules.job_memory_mib(tmp_path / "nothing", physical=2 * GIB) is None
    # with no quota the CPUs are limited only by a CPU set narrower than the machine's
    affinity = getattr(os, "sched_getaffinity", None)
    narrowed = affinity is not None and len(affinity(0)) < (os.cpu_count() or 1)
    assert width_rules.job_cores(root) == (machine_cores() if narrowed else None)


def test_cgroup_v1_quota_and_limit_and_its_unlimited_values(tmp_path):
    root = lay_out(
        tmp_path / "limited",
        "4:memory:/slurm/job_7\n3:cpu,cpuacct:/slurm/job_7\n",
        {
            "cpu,cpuacct/slurm/job_7/cpu.cfs_quota_us": "200000",
            "cpu,cpuacct/slurm/job_7/cpu.cfs_period_us": "100000",
            "memory/slurm/job_7/memory.limit_in_bytes": str(4 * GIB),
        },
    )
    assert width_rules.cpu_quota(root) == 2.0
    assert width_rules.job_cores(root) == min(machine_cores(), 2)
    assert width_rules.job_memory_mib(root, physical=128 * GIB) == 4 * 1024
    unlimited = lay_out(
        tmp_path / "unlimited",
        "4:memory:/\n3:cpu,cpuacct:/\n",
        {
            "cpu,cpuacct/cpu.cfs_quota_us": "-1",
            "cpu,cpuacct/cpu.cfs_period_us": "100000",
            "memory/memory.limit_in_bytes": "9223372036854771712",
        },
    )
    assert width_rules.cpu_quota(unlimited) is None
    assert width_rules.job_memory_mib(unlimited, physical=32 * GIB) is None


def test_cgroup_v1_the_mount_root_applies_where_the_groups_path_is_not_there(tmp_path):
    # the job's path names directories this mount does not show (a namespace that hides them): the
    # mount's own root is the group, and its limits apply
    root = lay_out(
        tmp_path,
        "4:memory:/slurm/job_7\n3:cpu,cpuacct:/slurm/job_7\n",
        {
            "cpu,cpuacct/cpu.cfs_quota_us": "300000",
            "cpu,cpuacct/cpu.cfs_period_us": "100000",
            "memory/memory.limit_in_bytes": str(5 * GIB),
        },
    )
    assert width_rules.cpu_quota(root) == 3.0
    assert width_rules.memory_limit_bytes(root) == 5 * GIB


# ---- what is sized ------------------------------------------------------------------------------


def one_recording(root: Path):
    from nemar_process.common import io

    (recording,) = io.discover(root)
    return recording


def test_a_recording_is_sized_from_its_header_inside_the_dataset(tmp_path):
    data = correlated_channels(np.random.default_rng(1), 8, 700)
    write_set(tmp_path / "d" / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set", data, labels=NAMES)
    assert width_rules.dimensions(one_recording(tmp_path / "d"), z.LARGE_VALUES) == (8, 700)


def test_a_recording_linked_out_of_the_dataset_is_never_read_and_sizes_nothing(tmp_path):
    data = correlated_channels(np.random.default_rng(1), 8, 700)
    outside = write_set(tmp_path / "elsewhere" / "x_eeg.set", data, labels=NAMES)
    linked = tmp_path / "d" / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(outside)
    assert width_rules.dimensions(one_recording(tmp_path / "d"), z.LARGE_VALUES) is None


def edf_dataset(root: Path, records: dict[str, int]) -> list:
    """A dataset directory of 4-channel EDF recordings at 250 samples a record, with the number of
    records each header states (no data written: only headers are read here)."""
    from nemar_process.common import io

    for subject, count in records.items():
        path = root / subject / "eeg" / "{}_task-rest_eeg.edf".format(subject)
        path.parent.mkdir(parents=True)
        path.write_bytes(edf_bytes(4, count, 250, with_data=False))
    return list(io.discover(root))


def test_a_recording_above_the_loaders_limit_still_states_its_size(tmp_path):
    (recording,) = edf_dataset(tmp_path / "d", {"sub-01": 10})
    # 4 channels by 2,500 samples is 10,000 values, over a limit of 100: the loader refuses it, and
    # the size is still the header's
    assert width_rules.dimensions(recording, max_values=100) == (4, 2_500)
    assert width_rules.dimensions(recording, z.LARGE_VALUES) == (4, 2_500)


def test_a_recording_its_loader_refuses_leaves_a_dataset_directory_wide(tmp_path):
    # one recording states 4 x 2.5 billion samples, over the header check's limit (it fails at its
    # load); the other two are small: the run is sized by them and stays wide
    recordings = edf_dataset(tmp_path / "d", {"sub-01": 10_000_000, "sub-02": 70, "sub-03": 70})
    found = [width_rules.dimensions(recording, z.LARGE_VALUES) for recording in recordings]
    assert found[0] == (4, 2_500_000_000)
    assert found[0][0] * found[0][1] > parallel.largest(16384)
    plan = plan_for("auto", 4, 16_384, sized(found), "bids", 3)
    assert (plan.width, plan.r_mib) == (3, parallel.worker_mib(4 * 17_500))


@pytest.mark.parametrize("linked", [False, True])
def test_a_header_that_is_a_pipe_is_never_opened_and_sizes_nothing(tmp_path, linked):
    from nemar_process.common import io

    # discovery hands over regular files only; the sizing holds to it on its own
    root = tmp_path / "d"
    header = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.vhdr"
    header.parent.mkdir(parents=True)
    pipe = header.parent / "pipe" if linked else header
    os.mkfifo(pipe)  # opening it for reading would wait for a writer forever
    if linked:
        header.symlink_to(pipe)  # a header inside the dataset that leads to the pipe
    recording = io.Recording(root, "sub-01/eeg/sub-01_task-rest_eeg.vhdr", ".vhdr", {}, ())
    found: list = []
    worker = threading.Thread(
        target=lambda: found.append(width_rules.dimensions(recording, z.LARGE_VALUES))
    )
    worker.daemon = True
    worker.start()
    worker.join(timeout=20)
    assert not worker.is_alive(), "sizing a pipe hung"
    assert found == [None]


# ---- the rule ------------------------------------------------------------------------------------


def test_the_measured_values_are_the_rule():
    from eegprep_lean.recording import PEAK_BYTES_PER_SAMPLE
    from nemar_process.common import io

    assert parallel.MAX_WIDTH == zarr_input.MAX_CONCURRENT_READS == 8
    assert parallel.CPU_PERCENT == {"zarr": 31, "bids": 100}
    assert (parallel.BASE_MIB, parallel.BYTES_PER_CHANNEL_SAMPLE) == (256, 88)
    assert (parallel.MARGIN, parallel.PARENT_MIB) == (1.25, 256)
    assert io.PEAK_BYTES_PER_CHANNEL_SAMPLE == PEAK_BYTES_PER_SAMPLE
    for memory, greatest in ((2048, 14_031_853), (16384, 150_689_903), (98304, 931_593_048)):
        assert parallel.largest(memory) == greatest
        assert parallel.PARENT_MIB + parallel.worker_mib(greatest) == memory
        assert parallel.PARENT_MIB + parallel.worker_mib(greatest + 1) == memory + 1


def test_release_memory_collects_then_trims_under_glibc_and_only_collects_elsewhere():
    class Cycle:
        def __init__(self) -> None:
            self.self = self

    held = Cycle()
    alive = weakref.ref(held)
    del held
    gc.disable()  # only the helper's own collection may free the cycle
    try:
        trimmed = parallel.release_memory()
    finally:
        gc.enable()
    assert alive() is None
    if platform.libc_ver()[0] == "glibc":
        assert callable(ctypes.CDLL(None).malloc_trim)
        assert trimmed is True
    else:
        assert trimmed is False


# A thread's heap under glibc, in a process of its own: one large block allocated and freed first,
# which raises glibc's thresholds as a survey's first large free does, then a thread allocates and
# frees 32 MiB in blocks of 64 KiB through the C library. The script prints the bytes the allocator
# holds free after the join beyond what it held before the thread (``mallinfo2().fordblks``).
THREAD_HEAP = """
import ctypes, sys, threading

libc = ctypes.CDLL(None)
libc.malloc.argtypes = [ctypes.c_size_t]
libc.malloc.restype = ctypes.c_void_p
libc.free.argtypes = [ctypes.c_void_p]


class Mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd",
        "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost",
    )]


libc.mallinfo2.restype = Mallinfo2

if sys.argv[1] == "fixed":
    from nemar_process.nemar_floor import parallel

    assert parallel.fix_malloc_thresholds() is True

large = libc.malloc(30 << 20)
libc.free(large)
before = libc.mallinfo2().fordblks


def churn():
    blocks = [libc.malloc(64 << 10) for _ in range(512)]
    for block in reversed(blocks):
        libc.free(block)


thread = threading.Thread(target=churn)
thread.start()
thread.join()
print(libc.mallinfo2().fordblks - before)
"""


@pytest.mark.real_malloc_thresholds
def test_fixed_malloc_thresholds_let_a_threads_heap_return_what_it_frees():
    if platform.libc_ver()[0] != "glibc":
        assert parallel.fix_malloc_thresholds() is False
        pytest.skip("the thresholds are glibc's; another C library keeps its allocator's own")
    env = {"PYTHONPATH": str(ROOT / "recipes")}

    def held(mode: str) -> int:
        argv = [sys.executable, "-c", THREAD_HEAP, mode]
        done = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        return int(done.stdout)

    control = held("default")
    fixed = held("fixed")
    assert control >= 24 << 20, f"without the helper the thread's heap kept only {control} bytes"
    assert fixed <= 1 << 20, f"with the helper the thread's heap still holds {fixed} bytes"


def test_the_width_never_takes_the_job_past_its_read_budget():
    for width in range(1, parallel.MAX_WIDTH + 1):
        assert width * zarr_input.reads_per_worker(width) <= zarr_input.MAX_CONCURRENT_READS
    # one more and the job's reads in flight would pass the budget
    assert (parallel.MAX_WIDTH + 1) * zarr_input.reads_per_worker(parallel.MAX_WIDTH + 1) > (
        zarr_input.MAX_CONCURRENT_READS
    )
    # a number asked for is held to the budget too, whatever the option's parser admits
    for asked in (8, 9, 12, 100):
        width = plan_for(asked, None, None, sized(SMALL), "zarr", 72).width
        assert width == parallel.MAX_WIDTH
        assert width * zarr_input.reads_per_worker(width) <= zarr_input.MAX_CONCURRENT_READS


@pytest.mark.parametrize(
    ("cores", "zarr", "bids"), [(1, 3, 1), (2, 6, 2), (4, 12, 4), (6, 19, 6), (0, 1, 1)]
)
def test_the_cores_keep_busy_a_worker_per_measured_share_of_a_core(cores, zarr, bids):
    # on the Zarr input one recording keeps 0.31 of a core busy; on a dataset directory all of it
    assert parallel.cpu_width(cores, "zarr") == zarr
    assert parallel.cpu_width(cores, "bids") == bids


def test_one_worker_is_the_base_and_the_bytes_of_its_largest_recording_with_the_margin():
    assert parallel.worker_mib(0) == 320  # 1.25 * 256
    # 64 channels for an hour at 250 Hz: 57.6 million channel-samples
    assert parallel.worker_mib(64 * 900_000) == 6363
    assert parallel.worker_mib(1) == 321  # rounded up


def test_the_memory_fit_and_its_floor_of_one():
    assert parallel.memory_width(256 + 5 * 1000, 1000) == 5  # exactly five
    assert parallel.memory_width(256 + 5 * 1000 - 1, 1000) == 4
    assert parallel.memory_width(500, 1000) == 1  # not even one fits: one
    assert parallel.memory_width(None, 1000) == 1  # memory not known
    assert parallel.memory_width(16_384, None) == 1  # a size not known


SMALL = [(8, 17_500)] * 72  # the production job's shape: many short recordings


def plan_for(requested, cores, memory, sizes, input_kind, count):
    bound = parallel.largest(memory) if memory is not None else z.LARGE_VALUES
    return parallel.plan_for(requested, cores, memory, sizes, input_kind, count, bound)


def floor_width(options, environment, stores):
    memory = width_rules.job_memory_mib()
    bound = parallel.largest(memory) if memory is not None else z.LARGE_VALUES
    return parallel.width(options, environment, stores, memory, bound)


def sized(dimensions):
    return lambda: dimensions


def never_sized():
    raise AssertionError("the recordings were sized")


def test_auto_is_the_smallest_of_the_read_budget_the_cores_and_the_memory():
    # four cores and 16 GiB: the cores keep 12 busy, the memory holds dozens, the budget is 8
    plan = plan_for("auto", 4, 16_384, sized(SMALL), "zarr", len(SMALL))
    assert (plan.width, plan.r_mib) == (8, parallel.worker_mib(8 * 17_500))
    assert plan.line() == "parallel width=8 requested=auto cores=4 memory_mib=16384 worker_mib=335"
    # one core keeps three busy on the Zarr input, and one on a dataset directory
    assert plan_for("auto", 1, 16_384, sized(SMALL), "zarr", 72).width == 3
    assert plan_for("auto", 4, 16_384, sized(SMALL), "bids", 72).width == 4
    # the memory: an hour at 64 channels needs 6363 MiB a worker; 16 GiB holds two beside the parent
    hour = [(64, 900_000), *SMALL]
    assert plan_for("auto", 4, 16_384, sized(hour), "zarr", 73).width == 2
    assert plan_for("auto", 4, 7_000, sized(hour), "zarr", 73).width == 1
    # the recordings the run will run
    assert plan_for("auto", 4, 16_384, sized(SMALL[:3]), "zarr", 3).width == 3


def test_nothing_is_sized_when_the_other_bounds_leave_one():
    one_core = plan_for("auto", 1, 16_384, never_sized, "bids", 72)
    assert (one_core.width, one_core.r_mib) == (1, None)
    assert one_core.line().endswith("worker_mib=unknown")
    assert plan_for("auto", 4, 16_384, never_sized, "zarr", 1).width == 1
    assert plan_for("auto", 4, 16_384, never_sized, "zarr", 0).width == 1
    assert plan_for("auto", 4, None, never_sized, "zarr", 72).width == 1
    assert plan_for(3, 4, 16_384, never_sized, "zarr", 72).width == 3


def test_a_job_given_no_limit_runs_one_at_a_time():
    # no quota and a CPU set of every CPU, or no memory limit: a runner that enforced none
    unlimited_cores = plan_for("auto", None, 16_384, never_sized, "zarr", 72)
    assert unlimited_cores.width == 1
    assert unlimited_cores.line() == (
        "parallel width=1 requested=auto cores=unknown memory_mib=16384 worker_mib=unknown"
    )
    assert plan_for("auto", 4, None, never_sized, "zarr", 72).width == 1


def test_a_size_not_known_keeps_auto_at_one_and_a_number_is_taken_as_asked():
    assert plan_for("auto", 4, 16_384, sized([None, *SMALL]), "zarr", 73).width == 1
    assert plan_for(5, 1, None, never_sized, "zarr", 72).width == 5
    assert plan_for(5, 1, None, never_sized, "zarr", 2).width == 2  # at most the count


def test_the_nm000145_shape_sizes_the_floor_only_when_admitted():
    sizes = [(z.LARGE_CHANNELS, z.LARGE_SAMPLES), *SMALL[:7]]
    wide = plan_for("auto", 4, 16_384, sized(sizes), "zarr", len(sizes))
    assert (wide.width, wide.r_mib) == (1, 10_784)
    low_memory = plan_for("auto", 4, 2048, sized(sizes), "zarr", len(sizes))
    assert (low_memory.width, low_memory.r_mib) == (5, parallel.worker_mib(8 * 17_500))
    at_bound = [(1, parallel.largest(16384)), *SMALL]
    assert plan_for("auto", 4, 16_384, sized(at_bound), "zarr", 73).width == 1


def test_floor_parallel_is_auto_or_a_number_from_1_to_8():
    assert parallel.PARALLEL.flag == "--floor-parallel"
    assert parallel.PARALLEL.default == "auto"
    assert width_rules.requested_width("auto") == "auto"
    assert width_rules.requested_width("8") == 8
    for text in ("0", "9", "08", "-1", "", "two"):
        with pytest.raises(ValueError):
            width_rules.requested_width(text)
    assert RECIPE.reading("zarr").options[1] is parallel.PARALLEL


# ---- the recipe's hook ---------------------------------------------------------------------------


def test_the_hook_runs_a_multi_core_job_wider_and_states_its_plan(
    served,  # noqa: F811  fixture
    tmp_path,
    monkeypatch,
    capfd,
):
    if machine_cores() < 2:
        pytest.skip("this machine has one CPU: a job's quota cannot grant it more")
    cores = min(machine_cores(), 4)
    monkeypatch.setattr(
        width_rules,
        "ROOT",
        lay_out(
            tmp_path,
            "0::/\n",
            {"cpu.max": "{} 100000".format(cores * 100_000), "memory.max": str(16 * GIB)},
        ),
    )
    source = zarr_input.ZarrSource(
        z.ORIGIN,
        z.DATASET,
        z.VERSION,
        zarr_input.attest(z.SOURCE_COMMIT),
        max_bytes=z.TEST_MAX_BYTES,
        fetch=z.StandIn(served.port).fetch,
    )
    source.open()  # the index, read and checked as a run reads it; its stores list their sizes
    stores = [source.index.store(path) for path in STORES]
    hook = RECIPE.reading("zarr").width
    assert hook is parallel.width
    assert RECIPE.width is parallel.width
    got = floor_width({"floor_parallel": "auto"}, {}, stores)
    assert got == min(3, parallel.cpu_width(cores, "zarr"))
    assert got > 1
    line = capfd.readouterr().err.strip()
    assert line.startswith("parallel width={} requested=auto cores={} ".format(got, cores))
    # a job with too little memory for two workers runs one at a time
    (tmp_path / "sys" / "fs" / "cgroup" / "memory.max").write_text(str(600 * (1 << 20)))
    assert floor_width({"floor_parallel": "auto"}, {}, stores) == 1
    # a number is taken as asked
    assert floor_width({"floor_parallel": 2}, {}, stores) == 2
    # a job given no limit runs one at a time
    (tmp_path / "sys" / "fs" / "cgroup" / "memory.max").write_text("max")
    assert floor_width({"floor_parallel": "auto"}, {}, stores) == 1


def test_a_run_in_the_tests_own_process_is_a_job_of_one_worker(served):  # noqa: F811
    # The session's fixture has no memory grant, so auto runs one recording at a time.
    source = zarr_input.ZarrSource(
        z.ORIGIN,
        z.DATASET,
        z.VERSION,
        zarr_input.attest(z.SOURCE_COMMIT),
        max_bytes=z.TEST_MAX_BYTES,
        fetch=z.StandIn(served.port).fetch,
    )
    source.open()
    stores = [source.index.store(path) for path in STORES]
    assert width_rules.job_cores() == 1
    assert width_rules.job_memory_mib() is None
    assert floor_width({"floor_parallel": "auto"}, {}, stores) == 1


# ---- runs of the command -------------------------------------------------------------------------


def environment(nemar_out: Path, hook: Path, port: int | None = None) -> dict[str, str]:
    env = {"NEMAR_OUT": str(nemar_out)}
    env["PYTHONPATH"] = os.pathsep.join(
        str(p) for p in (hook, ROOT / "recipes", ROOT / "tests", ROOT / "tests" / "standin")
    )
    if port is not None:
        env["GC1_STANDIN_PORT"] = str(port)
    return env


def record_of(path: str) -> str:
    """Where a recording's record is in the product."""
    return "{}_desc-{}_signalJourney.json".format(path.rsplit("_", 1)[0], LABEL)


def hold_first(paths: Sequence[str]) -> str:
    """``GC1_HOLD``: the worker handed the first recording waits until the others' records are
    placed, so it ends last whatever the machine's scheduling."""
    return "{}|{}".format(paths[0], ",".join(record_of(path) for path in paths[1:]))


def run(argv: list[str], env: dict[str, str]) -> str:
    done = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stderr


def floor_dataset(root: Path) -> Path:
    for number, subject in enumerate(SUBJECTS, start=1):
        data = correlated_channels(np.random.default_rng(number), 8, 17_500) * 20
        write_set(
            root / subject / "eeg" / "{}_task-rest_eeg.set".format(subject),
            data,
            srate=250.0,
            labels=NAMES,
            types=["EEG"] * 8,
            locations=sphere_positions(NAMES),
            all_coordinates=True,
        )
    return root


IDENTITY = ["--dataset-id", z.DATASET, "--dataset-version", z.VERSION, "--run-id", "fp1"]


@pytest.fixture(scope="module")
def bids_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("floor-parallel-bids")
    data = floor_dataset(base / "data" / z.DATASET)
    hook = hooked(base)
    paths = ["{0}/eeg/{0}_task-rest_eeg.set".format(subject) for subject in SUBJECTS]
    found = {}
    for width in (3, 1):
        nemar_out = base / "w{}".format(width)
        nemar_out.mkdir()
        env = environment(nemar_out, hook)
        if width > 1:
            env["GC1_HOLD"] = hold_first(paths)
        argv = [
            sys.executable,
            "-m",
            "nemar_process",
            "run",
            "nemar-floor",
            "--dataset-dir",
            str(data),
            "--out",
            str(nemar_out / "product"),
            *IDENTITY,
            "--floor-parallel",
            str(width),
        ]
        found[width] = (nemar_out / "product", run(argv, env))
    return found


@pytest.fixture(scope="module")
def zarr_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("floor-parallel-zarr")
    stand_in = z.Served(base / "served")
    hook = hooked(base)
    memory_log = base / "memory.tsv"
    grant = z.job_root(base / "cg", 4096)
    with (hook / "sitecustomize.py").open("a") as script:
        script.write(
            """
from pathlib import Path
from nemar_process.common import width

width.ROOT = Path(os.environ["TEST_CGROUP"])
_log = Path(os.environ["TEST_MEMORY_LOG"])
_memory_bytes = width.job_memory_bytes

def read_memory(*args, **kwargs):
    with _log.open("a") as log:
        log.write(f"memory {os.getpid()}\\n")
    return _memory_bytes(*args, **kwargs)

width.job_memory_bytes = read_memory
_adopt_checked = zarr_input.ZarrSource.adopt.__func__

def record_bound(cls, handed, worker_width):
    source = _adopt_checked(cls, handed, worker_width)
    with _log.open("a") as log:
        log.write(f"source {os.getpid()} {worker_width} {source.max_bytes}\\n")
    return source

zarr_input.ZarrSource.adopt = classmethod(record_bound)
"""
        )
    found = {}
    try:
        for width in (3, 1):
            nemar_out = base / "w{}".format(width)
            nemar_out.mkdir()
            memory_log.unlink(missing_ok=True)
            env = environment(nemar_out, hook, stand_in.port)
            env.update(TEST_CGROUP=str(grant), TEST_MEMORY_LOG=str(memory_log))
            if width > 1:
                env["GC1_HOLD"] = hold_first(STORES)
            argv = [
                sys.executable,
                "-m",
                "nemar_process",
                "run",
                "nemar-floor",
                "--input",
                "zarr",
                "--zarr-base",
                z.ORIGIN,
                "--source-commit",
                z.SOURCE_COMMIT,
                "--image-digest",
                "sha256:" + "0" * 64,
                "--out",
                str(nemar_out / "product"),
                *IDENTITY,
                "--floor-parallel",
                str(width),
                *(argument for path in STORES for argument in ("--recording", path)),
            ]
            found[width] = (nemar_out / "product", run(argv, env))
            if width == 3:
                found["memory"] = memory_log.read_text().splitlines()
    finally:
        stand_in.close()
    return found


# What a record differs by between two runs (docs/recipes.md, "Determinism"), and the dataQuality
# document's digest of the record file's bytes, which hold it. Nothing states the width.
CLOCK = ("executionDate", "executionDateTime", "started_utc", "finished_utc", "record_sha256")


def test_the_command_reads_memory_once_and_hands_its_bound_to_three_workers(zarr_runs):
    from nemar_process.common import io

    bound = parallel.largest(4096) * io.PEAK_BYTES_PER_CHANNEL_SAMPLE
    memory = [line.split() for line in zarr_runs["memory"] if line.startswith("memory ")]
    assert len(memory) == 1, memory
    workers = [line.split() for line in zarr_runs["memory"] if line.endswith(f" 3 {bound}")]
    assert len({line[1] for line in workers}) == 3
    assert all(line[1] != memory[0][1] for line in workers)


def masked(value):
    if isinstance(value, dict):
        return {key: "*" if key in CLOCK else masked(item) for key, item in value.items()}
    if isinstance(value, list):
        return [masked(item) for item in value]
    return value


def same_but_for_the_clock(wide: Path, one: Path) -> list[str]:
    """Every file of the two products: the same names, the same bytes, and a record or a dataQuality
    document (which names each record by the digest of its bytes) differs only in the clock."""
    files = sorted(p.relative_to(wide).as_posix() for p in wide.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(one).as_posix() for p in one.rglob("*") if p.is_file())
    differing = []
    for name in files:
        a, b = (wide / name).read_bytes(), (one / name).read_bytes()
        if a == b:
            continue
        differing.append(name)
        assert name.endswith(("_signalJourney.json", "_dataquality.json")), name
        assert masked(json.loads(a)) == masked(json.loads(b)), name
    return differing


def table_paths(product: Path) -> list[str]:
    lines = (product / "desc-{}_recordings.tsv".format(LABEL)).read_text().splitlines()
    return [line.split("\t")[0] for line in lines[1:]]


@pytest.mark.parametrize("runs_name", ["bids_runs", "zarr_runs"])
def test_width_three_writes_the_product_of_width_one(runs_name, request):
    runs = request.getfixturevalue(runs_name)
    (wide, wide_err), (one, one_err) = runs[3], runs[1]
    assert "parallel width=3 requested=3 " in wide_err
    assert "parallel width=1 requested=1 " in one_err
    same_but_for_the_clock(wide, one)
    for name in ("desc-{}_recordings.tsv", "desc-{}_decisions.json"):
        assert (wide / name.format(LABEL)).read_bytes() == (one / name.format(LABEL)).read_bytes()
    expected = (
        sorted(STORES)
        if runs_name == "zarr_runs"
        else sorted("{0}/eeg/{0}_task-rest_eeg.set".format(s) for s in SUBJECTS)
    )
    # the table, the dataset record's rows and the decisions file are in discovery order
    assert table_paths(wide) == expected
    nemar = json.loads((wide / "desc-{}_signalJourney.json".format(LABEL)).read_text())[
        "extensions"
    ]["nemar"]
    assert [cells[0] for cells in nemar["recordings"]] == expected
    assert nemar["counts"]["succeeded"] == 3
    decisions = json.loads((wide / "desc-{}_decisions.json".format(LABEL)).read_text())
    assert [d["recording"]["path"] for d in decisions["recordings"]] == expected
    if runs_name == "zarr_runs":
        single = json.loads((one / "desc-{}_signalJourney.json".format(LABEL)).read_text())[
            "extensions"
        ]["nemar"]
        assert nemar["input"] == single["input"]
        assert nemar["input"]["bytes_read"] > 0


@pytest.mark.parametrize("runs_name", ["bids_runs", "zarr_runs"])
def test_the_first_recording_ended_last_and_its_row_is_still_first(runs_name, request):
    runs = request.getfixturevalue(runs_name)
    wide, wide_err = runs[3]
    paths = table_paths(wide)
    # the hold made the first recording's worker write its record after the other two were placed
    written = [(wide / record_of(path)).stat().st_mtime_ns for path in paths]
    assert written[0] > max(written[1:])
    # and the command still wrote and reported its row first
    reported = [
        line.split()[0].split("=", 1)[1]
        for line in wide_err.splitlines()
        if line.startswith("recording=")
    ]
    assert reported == paths
