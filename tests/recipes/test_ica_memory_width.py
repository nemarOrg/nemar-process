"""The job's memory bounds ``nemar-ica``'s width (docs/recipes.md, ``nemar-ica``, "Recordings at once").

The bound is two pure functions (``host_mib``, ``host_width``), tested at their boundaries with the
module's own constants, and the plan (``plan_for``) takes the smallest of the GPU rule, the memory
bound and the count. The job's limit is read from real files laid out as ``/proc/self/cgroup`` and
``/sys/fs/cgroup`` are. No machine of the test suite has a GPU, so a test that needs the run's
device to be ``cuda`` gives ``device.resolve`` the answer ``gpu_visible`` exists to take (torch's
view of the GPU) and the variables a runner sets; the rule, the reading of the limit, the hook and
the command are the recipe's own.
"""

from __future__ import annotations

import csv
import dataclasses
import functools
import shutil
from pathlib import Path

import pytest
import zarr_support as z
from nemar_process.common import device, io, zarr_input
from nemar_process.common import width as width_rules
from nemar_process.nemar_floor import parallel as floor_parallel
from nemar_process.nemar_ica import RECIPE, floor_source, parallel, tally
from recipe_support import DATASET, edf_bytes
from zarr_support import served  # noqa: F401  fixture

MIB = 1 << 20
REGISTRY_MIB = 13_312  # the registry's memory for a nemar-ica job
FIVE_MIB = 14_306  # the least memory that holds five fits of the canary's longest recording
GPU_CAP = 11_264  # the runner's default cap on a 24 GiB GPU
CANARY = 33 * 262_250  # nm000132's longest recording, in channel-samples
CANARY_FIVE = [(33, 262_250), (33, 116_750), (33, 143_000), (33, 170_750), (33, 198_250)]
RUNNER = {device.ENV_DEVICE: "cuda", device.ENV_REASON: "gpu_idle", device.ENV_MEMORY: str(GPU_CAP)}
STORES = (z.EEG_ONE, z.EEG_TWO, z.EEG_MU)


@pytest.fixture
def fresh_plan():
    parallel.reset()
    tally.reset()
    yield
    parallel.reset()
    tally.reset()


@pytest.fixture
def gpu_seen(monkeypatch):
    """The run's device resolves as on a runner with a GPU: torch's view of it is the answer
    ``device.resolve`` takes for that (``gpu_visible``), and nothing else of it is replaced."""
    monkeypatch.setattr(
        device, "resolve", functools.partial(device.resolve, gpu_visible=lambda: True)
    )


def job_of(root: Path, memory_max: str) -> Path:
    """``root`` as ``/`` of a job on cgroup v2 whose own group sets ``memory.max``."""
    (root / "proc" / "self").mkdir(parents=True, exist_ok=True)
    (root / "proc" / "self" / "cgroup").write_text("0::/\n", encoding="utf-8")
    group = root / "sys" / "fs" / "cgroup"
    group.mkdir(parents=True, exist_ok=True)
    (group / "memory.max").write_text(memory_max + "\n", encoding="ascii")
    return root


def stores_of(port: int) -> list:
    source = zarr_input.ZarrSource(
        z.ORIGIN,
        z.DATASET,
        z.VERSION,
        zarr_input.attest(z.SOURCE_COMMIT),
        max_bytes=z.TEST_MAX_BYTES,
        fetch=z.StandIn(port).fetch,
    )
    source.open()  # the index, read and checked as a run reads it; its stores list their sizes
    return [source.index.store(path) for path in STORES]


# ---- the two functions ----------------------------------------------------------------------------


def test_the_constants_are_the_rules_and_agree_with_the_floors():
    assert parallel.HOST_BASE_MIB == 1521
    assert parallel.HOST_BYTES_PER_CHANNEL_SAMPLE == 88
    assert parallel.PARENT_MIB == 256
    assert parallel.STORED_FLOOR_PERCENT == 420
    # a worker runs the floor's steps on the whole recording, so its slope is at least the floor's
    assert parallel.HOST_BYTES_PER_CHANNEL_SAMPLE >= floor_parallel.BYTES_PER_CHANNEL_SAMPLE
    assert parallel.PARENT_MIB == floor_parallel.PARENT_MIB
    assert parallel.MARGIN == floor_parallel.MARGIN


@pytest.mark.parametrize(
    ("channel_samples", "mib"),
    [
        (33 * 116_750, 2306),  # the fixture's shortest recording
        (33 * 228_500, 2693),  # the fixture's longest
        (CANARY, 2810),
        (64 * 262_250, 3662),
        (128 * 450_000, 7944),  # 30 minutes at 250 Hz
        (z.LARGE_VALUES, 12_365),  # the nm000145 serving shape
    ],
)
def test_one_worker_is_the_base_and_the_bytes_of_the_recording_with_the_margin(
    channel_samples, mib
):
    assert parallel.host_mib(channel_samples) == mib


def test_a_worker_is_rounded_up_to_the_next_mebibyte():
    assert parallel.host_mib(0) == 1902  # 1.25 * 1521 is 1901.25, rounded up
    assert parallel.host_mib(1) == 1902  # one value more is within the same mebibyte


def test_the_width_exactly_at_the_bound_and_one_mebibyte_below():
    assert FIVE_MIB == 256 + 5 * 2810
    assert parallel.host_width(FIVE_MIB, CANARY) == 5
    assert parallel.host_width(FIVE_MIB - 1, CANARY) == 4
    assert parallel.host_width(REGISTRY_MIB, CANARY) == 4
    assert parallel.host_width(1_000_000, CANARY) > parallel.K  # the bound itself is not capped


def test_one_fit_exactly_fitting_and_one_mebibyte_short():
    assert 256 + 2810 == 3066
    assert parallel.host_width(3066, CANARY) == 1
    assert parallel.host_width(3065, CANARY) == 0
    assert parallel.host_width(1, CANARY) == 0  # never below zero
    for grant, expected in ((16384, 135_616_623), (8192, 57_526_309)):
        assert parallel.largest(grant, 0) == expected
        assert parallel.host_width(grant, expected) == 1
        assert parallel.host_width(grant, expected + 1) == 0


def test_the_stored_floor_is_held_by_every_process_at_4_2_times_its_size():
    assert parallel.stored_mib(0) == 0
    assert parallel.stored_mib(1) == 1  # rounded up
    assert parallel.stored_mib(20 * MIB) == 84  # exactly
    assert parallel.stored_mib(21 * MIB) == 89  # 88.2, rounded up
    assert parallel.host_mib(CANARY, 20 * MIB) == 2810 + 84
    # 340 + 5 * 2894 = 14810 fits; 345 + 5 * 2899 = 14840 does not
    assert parallel.host_width(14_810, CANARY, 20 * MIB) == 5
    assert parallel.host_width(14_810, CANARY, 21 * MIB) == 4
    # the parent holds the file too: 3234 = (256 + 84) + (2810 + 84) is exactly one fit
    assert parallel.host_width(3234, CANARY, 20 * MIB) == 1
    assert parallel.host_width(3233, CANARY, 20 * MIB) == 0


# ---- the plan ------------------------------------------------------------------------------------


def auto(sizes, cap=GPU_CAP, memory=REGISTRY_MIB, **more):
    return parallel.plan_for("auto", True, cap, sizes, memory_mib=memory, **more)


def test_the_plan_takes_the_smallest_of_the_gpu_rule_the_memory_and_the_count():
    # 128 channels by 450,000 samples: the GPU rule alone gives 3, the job's memory holds one
    long = [(128, 450_000)] * 6
    one = auto(long)
    assert parallel.width_for(one.r_mib, GPU_CAP) == 3
    assert (one.gpu_width, one.memory_width, one.width) == (3, 1, 1)
    assert one.allocator_limit_mb is None  # one fit: the GPU is not split
    # the canary on a GPU whose cap holds two fits: the memory holds five, the GPU two
    two = auto(CANARY_FIVE, cap=2 * 2043 - 494, memory=FIVE_MIB)
    assert (two.gpu_width, two.memory_width, two.width) == (2, 5, 2)
    assert two.allocator_limit_mb == device.share_limit_mb(2 * 2043 - 494, 2)
    # the memory one mebibyte under five fits: four
    four = auto(CANARY_FIVE, memory=FIVE_MIB - 1)
    assert (four.gpu_width, four.memory_width, four.width) == (5, 4, 4)
    assert four.allocator_limit_mb == device.share_limit_mb(GPU_CAP, 4)
    # the count: three recordings where both bounds give five
    three = auto(CANARY_FIVE[:3], memory=FIVE_MIB)
    assert (three.gpu_width, three.memory_width, three.width) == (5, 5, 3)
    # a memory that holds more than K is capped by the GPU rule, which never exceeds K
    many = auto(CANARY_FIVE * 3, cap=1_000_000, memory=1_000_000)
    assert many.memory_width > parallel.K
    assert many.width == parallel.K


def test_a_stale_admission_bound_still_keeps_the_plan_at_one():
    # If the host estimate and the admission bound disagree, keep the plan usable.
    plan = auto(CANARY_FIVE, memory=3065, most_loaded=CANARY)
    assert (plan.width, plan.memory_width, plan.gpu_width) == (1, 0, 5)


def test_the_largest_recording_sizes_the_memory_wherever_it_is_listed():
    # the canary's longest recording listed last: one worker is still sized by it (2810 MiB, where
    # the shorter recording alone would be 2306), and the refusal is at the same mebibyte
    assert parallel.host_mib(33 * 116_750) == 2306
    last = [(33, 116_750), (33, 262_250)]
    plan = auto(last, memory=3066)
    assert (plan.worker_mib, plan.memory_width, plan.width) == (2810, 1, 1)
    filtered = auto(last, memory=3065)
    assert (filtered.worker_mib, filtered.memory_width, filtered.width) == (2306, 1, 1)
    # and in the middle
    assert auto([(33, 116_750), (33, 262_250), (33, 143_000)], memory=3066).worker_mib == 2810


def test_a_limit_not_known_runs_one_at_a_time_and_is_not_refused():
    plan = auto(CANARY_FIVE, memory=None)
    assert (plan.width, plan.gpu_width, plan.memory_width) == (1, 5, None)
    assert plan.allocator_limit_mb is None
    assert auto([(128, 450_000)] * 6, memory=None).width == 1


def test_a_size_not_known_runs_one_at_a_time_and_is_not_refused_even_at_one_mebibyte():
    plan = auto([*CANARY_FIVE, None], memory=1)
    assert (plan.width, plan.memory_width, plan.worker_mib) == (1, None, None)
    assert auto([None], memory=1).width == 1
    assert auto([], memory=1).width == 1  # no recording at all


@pytest.mark.parametrize("memory", [None, 1, 3065, REGISTRY_MIB])
def test_a_number_is_taken_as_asked_at_any_memory(memory):
    plan = parallel.plan_for(4, True, GPU_CAP, CANARY_FIVE, memory_mib=memory)
    assert (plan.width, plan.memory_width) == (4, None)
    assert plan.allocator_limit_mb == device.share_limit_mb(GPU_CAP, 4)


@pytest.mark.parametrize("memory", [None, 1, REGISTRY_MIB])
def test_on_the_cpu_auto_is_one_and_nothing_is_refused(memory):
    plan = parallel.plan_for("auto", False, None, CANARY_FIVE, memory_mib=memory)
    assert (plan.width, plan.device, plan.memory_width) == (1, "cpu", None)
    assert parallel.plan_for(3, False, None, CANARY_FIVE, memory_mib=memory).width == 3


def test_the_nm000145_shape_is_admitted_and_sets_width_one_on_the_gpu():
    large = (z.LARGE_CHANNELS, z.LARGE_SAMPLES)
    plan = auto([large, *CANARY_FIVE], memory=16384)
    assert (plan.width, plan.memory_width, plan.worker_mib) == (1, 1, 12_365)
    assert parallel.PARENT_MIB + plan.worker_mib == 12_621


def test_a_recording_over_the_bound_sizes_neither_the_gpu_nor_the_host():
    over = (128, 625_000)
    assert over[0] * over[1] == 80_000_000
    plan = auto([over, *CANARY_FIVE], memory=8192)
    only_small = auto(CANARY_FIVE, memory=8192)
    assert plan == only_small
    assert (plan.width, plan.memory_width, plan.worker_mib) == (2, 2, 2810)


def test_a_run_whose_every_recording_is_above_the_bound_keeps_a_worker_for_rows():
    plan = auto([(128, 625_000)] * 3, memory=8192)
    assert (plan.width, plan.gpu_width, plan.memory_width, plan.worker_mib) == (1, None, None, None)


def test_the_stored_floor_narrows_the_plan():
    assert auto(CANARY_FIVE, memory=14_810, stored_bytes=20 * MIB).width == 5
    four = auto(CANARY_FIVE, memory=14_810, stored_bytes=21 * MIB)
    assert (four.width, four.memory_width, four.worker_mib) == (4, 4, 2810 + 89)


def test_a_stored_floor_of_unknown_size_runs_one_at_a_time_and_is_not_refused():
    plan = auto(CANARY_FIVE, stored_bytes=None)
    assert (plan.width, plan.gpu_width, plan.memory_width, plan.worker_mib) == (1, 5, None, None)
    assert plan.allocator_limit_mb is None
    assert auto(CANARY_FIVE, memory=1, stored_bytes=None).width == 1  # not refused at any memory


def test_the_run_facts_keep_their_seven_keys():
    facts = auto(CANARY_FIVE, memory=FIVE_MIB).facts()
    assert list(facts) == [
        "requested",
        "width",
        "k",
        "allocator_limit_mb",
        "context_mib",
        "r_bound",
        "r_mib",
    ]
    # the memory bound moves only the two values a width already moves
    narrow = auto(CANARY_FIVE, memory=FIVE_MIB - 1).facts()
    assert {key for key in facts if facts[key] != narrow[key]} == {"width", "allocator_limit_mb"}
    assert (narrow["width"], narrow["allocator_limit_mb"]) == (4, 2445)


def test_the_plans_line():
    assert auto(CANARY_FIVE).line() == (
        "parallel width=4 requested=auto device=cuda gpu_width=5 memory_width=4 "
        "memory_mib=13312 worker_mib=2810"
    )
    assert auto(CANARY_FIVE, memory=None).line() == (
        "parallel width=1 requested=auto device=cuda gpu_width=5 memory_width=unknown "
        "memory_mib=unknown worker_mib=2810"
    )
    assert auto(CANARY_FIVE, memory=3065, most_loaded=CANARY).line() == (
        "parallel width=1 requested=auto device=cuda gpu_width=5 memory_width=0 "
        "memory_mib=3065 worker_mib=2810"
    )
    assert parallel.plan_for("auto", False, None, []).line() == (
        "parallel width=1 requested=auto device=cpu gpu_width=unknown memory_width=unknown "
        "memory_mib=unknown worker_mib=unknown"
    )


def hook(options, environ, recordings):
    mib = width_rules.job_memory_mib()
    bound = parallel.admitted(options, mib) if mib is not None else z.LARGE_VALUES
    return parallel.width(options, environ, recordings, mib, bound)


# ---- the recipe's hook ---------------------------------------------------------------------------


def test_the_hook_reads_the_jobs_limit_from_its_control_group(
    served,  # noqa: F811  fixture
    tmp_path,
    monkeypatch,
    capfd,
    gpu_seen,
    fresh_plan,
):
    monkeypatch.setattr(width_rules, "ROOT", job_of(tmp_path, str(REGISTRY_MIB * MIB)))
    stores = stores_of(served.port)
    worker = parallel.host_mib(z.N_CHANNELS * z.N_SAMPLES)
    assert RECIPE.width is parallel.width
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 3  # the count
    assert capfd.readouterr().err == (
        "parallel width=3 requested=auto device=cuda gpu_width=5 memory_width={} "
        "memory_mib=13312 worker_mib={}\n".format((REGISTRY_MIB - 256) // worker, worker)
    )
    assert (parallel.facts() or {})["width"] == 3
    # a limit that holds two workers beside the command's process, to the mebibyte
    job_of(tmp_path, str((256 + 2 * worker) * MIB))
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 2
    # a fraction of a mebibyte is rounded down: one byte short of two workers is one
    job_of(tmp_path, str((256 + 2 * worker) * MIB - 1))
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 1
    capfd.readouterr()
    # None fit. The plan still gives the job a worker to report the failed rows.
    job_of(tmp_path, str((256 + worker) * MIB - 1))
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 1
    assert capfd.readouterr().err == (
        "parallel width=1 requested=auto device=cuda gpu_width=unknown memory_width=unknown "
        "memory_mib={} worker_mib=unknown\n".format(256 + worker - 1)
    )
    assert (parallel.facts() or {})["width"] == 1
    assert hook({"ica_parallel": 2}, RUNNER, stores) == 2
    assert " memory_width=unknown memory_mib={} ".format(256 + worker - 1) in capfd.readouterr().err
    # a job given no limit runs one at a time, and is not refused
    job_of(tmp_path, "max")
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 1
    assert capfd.readouterr().err == (
        "parallel width=1 requested=auto device=cuda gpu_width=5 memory_width=unknown "
        "memory_mib=unknown worker_mib={}\n".format(worker)
    )


def test_the_hook_counts_the_stored_floor_of_the_run(
    served,  # noqa: F811  fixture
    tmp_path,
    monkeypatch,
    capfd,
    gpu_seen,
    fresh_plan,
):
    stores = stores_of(served.port)
    worker = parallel.host_mib(z.N_CHANNELS * z.N_SAMPLES)
    # two workers and the command's process, each holding a stored floor of 10 MiB (42 MiB held)
    stored = floor_source.StoredFloor({}, "0" * 64, 10 * MIB)
    monkeypatch.setattr(
        width_rules, "ROOT", job_of(tmp_path, str((256 + 2 * worker + 3 * 42) * MIB))
    )
    options = {"ica_parallel": "auto", "floor_decisions": stored}
    assert hook(options, RUNNER, stores) == 2
    assert " worker_mib={}\n".format(worker + 42) in capfd.readouterr().err
    job_of(tmp_path, str((256 + 2 * worker + 3 * 42) * MIB - 1))
    assert hook(options, RUNNER, stores) == 1
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 2  # without it, two again


def test_the_hook_uses_the_same_bound_for_both_inputs(
    served,  # noqa: F811  fixture
    tmp_path,
    monkeypatch,
    capfd,
    gpu_seen,
    fresh_plan,
):
    samples = 80_000_000 // z.N_CHANNELS
    worker = parallel.host_mib(z.N_CHANNELS * z.N_SAMPLES)
    over_worker = parallel.host_mib(z.N_CHANNELS * samples)
    # a job that holds exactly one worker of the small recording, and far from one of the large
    monkeypatch.setattr(width_rules, "ROOT", job_of(tmp_path, str((256 + worker) * MIB)))
    assert over_worker > 256 + worker
    # the serving copy: a store above the read's bound is refused at its read and sizes nothing,
    # so the run is sized by the other store and is not refused
    small = stores_of(served.port)[0]
    over = dataclasses.replace(
        small,
        groups=tuple(
            dataclasses.replace(group, n_samples=samples)
            if group.modality.upper() == "EEG"
            else group
            for group in small.groups
        ),
    )
    assert parallel.dimensions(over, z.LARGE_VALUES) == (z.N_CHANNELS, samples)
    assert hook({"ica_parallel": "auto"}, RUNNER, [over, small]) == 1
    assert " memory_width=1 memory_mib={} worker_mib={}\n".format(256 + worker, worker) in (
        capfd.readouterr().err
    )
    # Both inputs size the plan from the small recording.
    data = tmp_path / "data"
    for subject, records in (("sub-01", samples), ("sub-02", z.N_SAMPLES)):
        path = data / subject / "eeg" / "{}_task-rest_eeg.edf".format(subject)
        path.parent.mkdir(parents=True)
        path.write_bytes(edf_bytes(z.N_CHANNELS, records, 1, with_data=False))
    recordings = io.discover(data)
    assert all(isinstance(recording, io.Recording) for recording in recordings)
    assert [parallel.dimensions(recording, z.LARGE_VALUES) for recording in recordings] == [
        (z.N_CHANNELS, samples),
        (z.N_CHANNELS, z.N_SAMPLES),
    ]
    assert hook({"ica_parallel": "auto"}, RUNNER, recordings) == 1
    assert " memory_width=1 memory_mib={} worker_mib={}\n".format(256 + worker, worker) in (
        capfd.readouterr().err
    )


def test_on_the_cpu_the_hook_leaves_a_run_at_width_one_unrefused(
    served,  # noqa: F811  fixture
    capfd,
    fresh_plan,
):
    assert width_rules.job_memory_mib() is None
    stores = stores_of(served.port)
    assert hook({"ica_parallel": "auto"}, {}, stores) == 1
    assert hook({"ica_parallel": "auto"}, RUNNER, stores) == 1
    assert capfd.readouterr().err == 2 * (
        "parallel width=1 requested=auto device=cpu gpu_width=unknown memory_width=unknown "
        "memory_mib=unknown worker_mib=unknown\n"
    )


# ---- the command ---------------------------------------------------------------------------------


def test_the_command_writes_an_out_of_memory_row_and_finishes_the_other_recording(
    tmp_path, monkeypatch, cli, fresh_plan
):
    data = tmp_path / "data"
    shutil.copytree(DATASET, data)
    big = data / "sub-02/eeg/sub-02_task-rest_eeg.edf"
    big.parent.mkdir(parents=True)
    big.write_bytes(edf_bytes(128, 2500, 250, with_data=False))
    monkeypatch.setattr(width_rules, "ROOT", z.job_root(tmp_path / "cg", 8192))
    out = tmp_path / "product"
    code, stdout, stderr = cli(
        "run",
        "nemar-ica",
        "--dataset-dir",
        data,
        "--out",
        out,
        "--dataset-id",
        "xx000001",
        "--dataset-version",
        "v1.0.0",
        "--run-id",
        "g1",
        "--ica-device",
        "cpu",
        "--ica-max-iter",
        "5",
    )
    assert code == 0, (stdout, stderr)
    assert "run_refused" not in stderr
    with (out / "desc-nemarica_recordings.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["status"] for row in rows] == ["failed", "succeeded"]
    large = rows[0]
    assert (large["code"], large["step"], large["detail"], large["n_channels"]) == (
        "out_of_memory",
        "load",
        "exceeds_job_memory",
        "128",
    )
