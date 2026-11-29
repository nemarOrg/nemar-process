"""Several recordings at once (docs/recipes.md, ``nemar-ica``, "Recordings at once").

The width rule and the allocator limit are pure functions, tested at their boundaries with the
measured values (K 5, a context of 494 MiB, the allocator table by rank). The two device events per
width are tested through the run's own bookkeeping (``tally``, ``device.Lane``), with torch's own
CUDA out-of-memory error, which the recipe recognizes by its class. The runs are the command in its
own process on the CPU, where ``--ica-parallel N`` is taken as asked: three recordings, the first the
longest, at width three and at width one, give the same product but for the run facts listed here; the
table is in discovery order; the progress file names at most one running recording, the earliest
started; a run ended by SIGTERM leaves no worker behind; and a recording an FX2 guard refuses
(``asr_unstable``, ``rank_collapsed``) in a worker has the row it has at width one.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr_support as z
from nemar_process.common import device, progress
from nemar_process.common.device import Resolution
from nemar_process.nemar_ica import RECIPE, parallel, tally
from recipe_support import ROOT, correlated_channels, sphere_positions, write_set
from zarr_support import served  # noqa: F401  fixture

MIB = 1 << 20
GPU_IDLE = Resolution("auto", "cuda", "gpu_idle")
RUNNER_VARIABLES = (device.ENV_DEVICE, device.ENV_REASON, device.ENV_MEMORY)
IDENTITY = ["--dataset-id", "xx000001", "--dataset-version", "v1.0.0", "--run-id", "gc1"]
NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
# sub-01 is three times as long as the other two, and at width three its worker waits for the other
# two to be placed (GC1_HOLD): it ends last whatever the machine
SAMPLES = {"sub-01": 21_000, "sub-02": 7_000, "sub-03": 7_000}
LABEL = "nemarica"


@pytest.fixture
def fresh_tally():
    tally.reset()
    yield
    tally.reset()


def out_of_memory() -> torch.cuda.OutOfMemoryError:
    """torch's own CUDA out-of-memory error, as the caching allocator raises it."""
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


# ---- the width rule and the limit ---------------------------------------------------------------


def test_the_measured_values_are_the_rules():
    assert parallel.K == 5
    assert device.CONTEXT_MIB == 494
    assert parallel.R_TABLE == ((16, 606), (32, 1184), (48, 1762), (64, 2340))
    assert (parallel.TABLE_SAMPLES, parallel.MARGIN, parallel.GPU_RESERVE_MIB) == (
        150_000,
        1.25,
        1024,
    )


@pytest.mark.parametrize(
    ("channels", "bound"), [(1, 0), (2, 1), (33, 32), (65, 64), (66, 64), (300, 64)]
)
def test_the_rank_bound_is_one_less_than_the_most_channels_at_most_64(channels, bound):
    assert parallel.r_bound(channels) == bound


@pytest.mark.parametrize(
    ("rank", "mib"),
    [(0, 606), (16, 606), (17, 1184), (32, 1184), (33, 1762), (48, 1762), (64, 2340)],
)
def test_the_table_is_read_at_the_smallest_measured_rank_at_least_the_bound(rank, mib):
    assert parallel.table_mib(rank) == mib


def test_samples_past_the_tables_add_one_copy_of_the_data_each():
    assert parallel.r_mib(32, 150_000) == 1480  # ceil(1.25 * 1184)
    assert parallel.r_mib(32, 100_000) == 1480  # a shorter recording adds nothing
    # one sample more: 2 * 32 * 8 bytes, and the margin, rounded up to the next mebibyte
    assert parallel.r_mib(32, 150_001) == 1481


def test_the_canary_gives_r_1549_width_5_and_a_limit_of_1857_on_a_24_gib_gpu():
    rank = parallel.r_bound(33)  # nm000132: 33 channels
    r = parallel.r_mib(rank, 262_250)  # its longest recording
    assert (rank, r) == (32, 1549)
    assert parallel.width_for(r, 11_264) == 5  # the runner's default cap on a 24 GiB GPU
    assert device.share_limit_mb(11_264, 5) == 1857


def test_the_width_is_the_largest_that_fits_at_most_k_and_at_least_one():
    r = 1549  # w * (1549 + 494) <= M + 494
    assert parallel.width_for(r, 5 * 2043 - 494) == 5  # exactly enough for five
    assert parallel.width_for(r, 5 * 2043 - 495) == 4
    assert parallel.width_for(r, 2 * 2043 - 494) == 2
    assert parallel.width_for(r, 2 * 2043 - 495) == 1
    assert parallel.width_for(r, 1_000_000) == parallel.K
    assert parallel.width_for(r, 1) == 1


def test_the_limit_is_the_share_of_the_cap_after_the_other_fits_contexts():
    assert device.share_limit_mb(9721, 5) == 1549  # (9721 - 4 * 494) / 5: exactly R at the boundary
    assert device.share_limit_mb(9726, 5) == 1550
    assert device.share_limit_mb(9725, 5) == 1549  # rounded down
    assert device.share_limit_mb(11_264, 1) == 11_264
    with pytest.raises(ValueError):
        device.share_limit_mb(4 * 494, 5)  # nothing left for a fit
    with pytest.raises(ValueError):
        device.share_limit_mb(11_264, 0)


def test_the_plan_takes_a_number_as_asked_and_auto_by_the_rule_only_on_the_gpu():
    # the canary's five good recordings (S2G's stores): its longest and four shorter ones
    canary = [(33, 262_250), (33, 116_750), (33, 143_000), (33, 170_750), (33, 198_250)]
    on_gpu = parallel.plan_for("auto", True, 11_264, canary)
    assert on_gpu.facts() == {
        "requested": "auto",
        "width": 5,
        "k": 5,
        "allocator_limit_mb": 1857,
        "context_mib": 494,
        "r_bound": 32,
        "r_mib": 1549,
    }
    assert parallel.plan_for("auto", False, None, []).width == 1
    on_cpu = parallel.plan_for(3, False, None, canary)
    assert (on_cpu.width, on_cpu.allocator_limit_mb) == (3, None)
    asked = parallel.plan_for(2, True, 11_264, canary)
    assert (asked.width, asked.allocator_limit_mb) == (2, device.share_limit_mb(11_264, 2))
    # a recording whose size the headers do not say, or a GPU whose memory could not be read, keeps
    # auto at one; a number is still taken as asked, each worker then working out its own share
    assert parallel.plan_for("auto", True, 11_264, [*canary, None]).width == 1
    assert parallel.plan_for("auto", True, None, canary).width == 1
    unknown = parallel.plan_for(2, True, None, canary)
    assert (unknown.width, unknown.allocator_limit_mb) == (2, None)


@pytest.mark.parametrize("text", ["0", "9", "01", "-1", "two", "1.5", ""])
def test_ica_parallel_is_auto_or_a_number_from_1_to_8(text):
    with pytest.raises(ValueError):
        parallel.requested_width(text)
    assert parallel.requested_width("auto") == "auto"
    assert [parallel.requested_width(str(n)) for n in (1, 8)] == [1, 8]


def test_the_headers_give_each_recordings_channels_and_samples(tmp_path):
    from nemar_process.common import io

    write_set(tmp_path / "sub-01/eeg/sub-01_task-rest_eeg.set", np.zeros((8, 700)), srate=100.0)
    (recording,) = io.discover(tmp_path)
    assert parallel.dimensions(recording) == (8, 700)


# ---- the two device events, per width -----------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "limit", "allowance"),
    [(1, None, 256), (2, 1000, 256 + 1494), (5, 1857, 256 + 4 * 2351)],
)
def test_contention_is_growth_past_what_the_jobs_other_fits_may_hold(
    fresh_tally, width, limit, allowance
):
    assert device.contention_allowance_mib(width, limit) == allowance
    device.lane().width, device.lane().limit_mb = width, limit
    path = "sub-01/eeg/sub-01_task-rest_eeg.set"
    baseline = 400 * MIB
    assert tally.contention_move(path, GPU_IDLE, baseline, baseline + allowance * MIB) is None
    moved = tally.contention_move(path, GPU_IDLE, baseline, baseline + allowance * MIB + 1)
    assert moved is not None
    assert (moved.device, moved.reason) == ("cpu", "gpu_contended")
    (entry,) = tally.fallbacks()
    assert (entry["width_before"], entry["width_after"]) == (width, 1)
    assert tally.begin(GPU_IDLE).device == "cpu"  # the rest of the job is on the CPU


def test_an_out_of_memory_above_width_one_refits_on_the_cpu_and_lowers_the_width(fresh_tally):
    device.enter_lane(3, None)
    path = "sub-01/eeg/sub-01_task-rest_eeg.set"
    refit = tally.after_failure(path, tally.begin(GPU_IDLE), RuntimeError("x"))
    assert refit is None  # not torch's error: nothing happens
    refit = tally.after_failure(path, tally.begin(GPU_IDLE), out_of_memory())
    assert refit is not None
    assert (refit.device, refit.reason) == ("cpu", "cuda_oom")
    assert tally.fallbacks() == [
        {"event": "cuda_oom", "path": path, "width_before": 3, "width_after": 2}
    ]
    # the job stays on the GPU: the next recording resolves to it
    assert tally.begin(GPU_IDLE) == GPU_IDLE
    assert tally.width() == 3  # the width this recording started under


def test_the_job_takes_each_workers_event_lowering_its_width_then_moving_to_the_cpu():
    lane = device.Lane(width=3)
    oom = {"event": "cuda_oom", "path": "a"}
    lane.take({"cuda": 2}, [oom])
    assert (lane.width, lane.moved) == (2, None)
    lane.take({"cpu": 1}, [{**oom, "path": "b"}])
    assert (lane.width, lane.moved) == (1, None)
    lane.take({}, [{**oom, "path": "c"}])  # at width one the job moves to the CPU
    assert (lane.width, lane.moved) == (1, "cuda_oom")
    assert [(e["path"], e["width_before"], e["width_after"]) for e in lane.fallbacks] == [
        ("a", 3, 2),
        ("b", 2, 1),
        ("c", 1, 1),
    ]
    assert dict(lane.devices) == {"cuda": 2, "cpu": 1}
    contended = device.Lane(width=4)
    contended.take({}, [{"event": "gpu_contended", "path": "d"}])
    assert (contended.width, contended.moved) == (1, "gpu_contended")


def test_at_width_one_an_out_of_memory_moves_the_job_as_before(fresh_tally):
    path = "sub-01/eeg/sub-01_task-rest_eeg.set"
    tally.after_failure(path, tally.begin(GPU_IDLE), out_of_memory())
    assert tally.fallbacks() == [
        {"event": "cuda_oom", "path": path, "width_before": 1, "width_after": 1}
    ]
    assert tally.begin(GPU_IDLE).device == "cpu"


# ---- the progress file names the earliest started ------------------------------------------------


def test_the_progress_file_names_the_earliest_started_recording_still_running(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("NEMAR_OUT", str(tmp_path))
    tracker = progress.begin(RECIPE, tmp_path / "product", tmp_path / "product" / "t.tsv")
    assert tracker is not None
    try:

        def running():
            document = json.loads(progress.location(tmp_path).read_text(encoding="utf-8"))
            return document["running"]

        tracker.discovered(3)
        tracker.started("a", alongside=True)
        tracker.started("b", alongside=True)
        tracker.step_of("b", "ica")
        assert running() == [{"path": "a", "step": None}]
        tracker.step_of("a", "load")
        assert running() == [{"path": "a", "step": "load"}]
        tracker.started("c", alongside=True)
        tracker.ended("b")
        assert running() == [{"path": "a", "step": "load"}]
        tracker.ended("a")
        assert running() == [{"path": "c", "step": None}]
        tracker.ended("c")
        assert running() == []
    finally:
        progress.end()


# ---- runs of the command --------------------------------------------------------------------------


def dataset(root: Path, sizes: dict[str, int] = SAMPLES) -> Path:
    for number, (subject, samples) in enumerate(sizes.items(), start=1):
        data = correlated_channels(np.random.default_rng(number), 8, samples) * 20
        write_set(
            root / subject / "eeg" / "{}_task-rest_eeg.set".format(subject),
            data,
            srate=100.0,
            labels=NAMES,
            types=["EEG"] * 8,
            locations=sphere_positions(NAMES),
            all_coordinates=True,
        )
    return root


def command(dataset_dir: Path, nemar_out: Path, width: int, max_iter: int = 5) -> list[str]:
    return [
        sys.executable,
        "-m",
        "nemar_process",
        "run",
        "nemar-ica",
        "--dataset-dir",
        str(dataset_dir),
        "--out",
        str(nemar_out / "product"),
        *IDENTITY,
        "--ica-max-iter",
        str(max_iter),
        "--ica-parallel",
        str(width),
    ]


def environment(nemar_out: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in RUNNER_VARIABLES}
    env.update(PYTHONPATH=str(ROOT / "recipes"), NEMAR_OUT=str(nemar_out))
    return env


def table_paths(product: Path) -> list[str]:
    lines = (product / "desc-nemarica_recordings.tsv").read_text(encoding="utf-8").splitlines()
    return [line.split("\t")[0] for line in lines[1:]]


class Watcher(threading.Thread):
    """Reads the progress file and the product while a run goes on: what it names running, how many
    rows the table holds and which recordings' records are in place."""

    def __init__(self, nemar_out: Path) -> None:
        super().__init__(daemon=True)
        self.nemar_out = nemar_out
        self.seen: list[tuple[list, int, frozenset[str]]] = []
        self.done = threading.Event()

    def run(self) -> None:
        product = self.nemar_out / "product"
        while not self.done.is_set():
            try:
                document = json.loads(progress.location(self.nemar_out).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(0.005)
                continue
            table = product / "desc-nemarica_recordings.tsv"
            rows = len(table.read_text(encoding="utf-8").splitlines()) - 1 if table.exists() else -1
            placed = frozenset(
                p.name.split("_")[0] for p in product.glob("sub-*/eeg/*_signalJourney.json")
            )
            self.seen.append((document["running"], rows, placed))
            time.sleep(0.005)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("parallel")
    data = dataset(base / "data" / "xx000001")
    found = {}
    hook = hooked(base)
    for width in (3, 1):
        nemar_out = base / "w{}".format(width)
        nemar_out.mkdir()
        env = environment(nemar_out)
        if width > 1:
            # the first recording's worker waits until the other two are placed: it ends last
            env["PYTHONPATH"] = os.pathsep.join((str(hook), env["PYTHONPATH"]))
            env["GC1_HOLD"] = "sub-01/eeg/sub-01_task-rest_eeg.set|{}".format(
                ",".join(
                    "{0}/eeg/{0}_task-rest_desc-nemarica_signalJourney.json".format(subject)
                    for subject in ("sub-02", "sub-03")
                )
            )
        watcher = Watcher(nemar_out)
        watcher.start()
        done = subprocess.run(
            command(data, nemar_out, width),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        watcher.done.set()
        watcher.join()
        assert done.returncode == 0, done.stderr[-3000:]
        found[width] = (nemar_out / "product", watcher.seen, done.stderr)
    return found


# The run facts the two widths' products differ by (design 8), besides the clock: the dataset record's
# width plan and each recording's width, which only the records state; and the record digests of the
# dataQuality document, which names each record by the SHA-256 of its bytes. The record's content
# digest leaves the width facts out (records.WIDTH_FACTS), so the table, and every other file, is
# the same bytes.
CLOCK = ("executionDate", "executionDateTime", "started_utc", "finished_utc")
RUN_FACTS = ("parallel", "parallel_width", "record_sha256")


def masked(value):
    if isinstance(value, dict):
        return {
            key: "*" if key in CLOCK or key in RUN_FACTS else masked(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [masked(item) for item in value]
    return value


def same_but_for_the_run_facts(wide: Path, one: Path) -> list[str]:
    """Hold the two products to each other and return the files that differ: only records and the
    dataQuality documents that name them, and those only in the clock and ``RUN_FACTS``."""
    files = sorted(p.relative_to(wide).as_posix() for p in wide.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(one).as_posix() for p in one.rglob("*") if p.is_file())
    differing = []
    for name in files:
        a, b = (wide / name).read_bytes(), (one / name).read_bytes()
        if a == b:
            continue
        differing.append(name)
        assert name.endswith((LABEL + "_signalJourney.json", LABEL + "_dataquality.json")), name
        assert masked(json.loads(a)) == masked(json.loads(b)), name
    assert any(name.endswith("_recordings.tsv") for name in files)
    return differing


def test_width_three_and_width_one_write_the_same_product_but_for_the_run_facts(runs):
    wide, one = runs[3][0], runs[1][0]
    differing = same_but_for_the_run_facts(wide, one)
    # the four records (three recordings' and the dataset's) and the dataset document that names them
    assert len(differing) == 5, differing
    tables = [p / "desc-nemarica_recordings.tsv" for p in (wide, one)]
    assert tables[0].read_bytes() == tables[1].read_bytes()  # the table is the same bytes
    assert any(p.name.endswith("_ica.json") for p in wide.rglob("*_ica.json"))
    nemar = json.loads((wide / "desc-nemarica_signalJourney.json").read_text())["extensions"][
        "nemar"
    ]
    assert nemar["ica_run"]["parallel"] == {
        "requested": 3,
        "width": 3,
        "k": 5,
        "allocator_limit_mb": None,
        "context_mib": 494,
        "r_bound": 7,
        "r_mib": parallel.r_mib(7, 21_000),
    }
    single = json.loads((one / "desc-nemarica_signalJourney.json").read_text())["extensions"][
        "nemar"
    ]
    assert single["ica_run"]["parallel"]["width"] == 1
    assert nemar["devices"] == single["devices"] == {"cpu": 3}
    for product, width in ((wide, 3), (one, 1)):
        for path in product.glob("sub-*/eeg/*_desc-nemarica_signalJourney.json"):
            record = json.loads(path.read_text())["extensions"]["nemar"]
            assert record["ica"]["parallel_width"] == width


def test_the_table_is_in_discovery_order_when_the_first_recording_ends_last(runs):
    product, seen, _ = runs[3]
    assert table_paths(product) == sorted(table_paths(product))
    assert table_paths(product) == table_paths(runs[1][0])
    # the first recording was still running after both others had their products in place, and no
    # row was written until it ended: the two later rows were held
    first = "sub-01/eeg/sub-01_task-rest_eeg.set"
    assert any(
        running and running[0]["path"] == first and rows == 0 and {"sub-02", "sub-03"} <= placed
        for running, rows, placed in seen
    )


def test_the_progress_file_never_names_more_than_one_running_recording_the_earliest(runs):
    _, seen, _ = runs[3]
    assert seen, "the watcher read no progress file"
    named = [running[0]["path"] for running, _, _ in seen if running]
    assert all(len(running) <= 1 for running, _, _ in seen)
    # recordings start in discovery order, so the earliest started one still running only moves on
    assert named == sorted(named)
    assert any(running and running[0]["step"] is not None for running, _, _ in seen)


def test_the_report_lines_are_in_discovery_order(runs):
    for width in (3, 1):
        lines = [line for line in runs[width][2].splitlines() if line.startswith("recording=")]
        assert [line.split()[0] for line in lines] == [
            "recording=" + path for path in table_paths(runs[width][0])
        ]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def children(pid: int) -> list[int]:
    done = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, check=False)
    return [int(line) for line in done.stdout.split()]


def test_a_run_ended_by_sigterm_leaves_no_worker_alive(tmp_path):
    # long fits, so that every worker is in the middle of one when the run is ended: a worker the
    # run left behind would still be fitting long after the run's process is gone
    long = dict.fromkeys(SAMPLES, 60000)
    data = dataset(tmp_path / "data" / "xx000001", long)
    nemar_out = tmp_path / "out"
    nemar_out.mkdir()
    run = subprocess.Popen(
        command(data, nemar_out, 3, max_iter=4000),
        env=environment(nemar_out),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 120
        workers: list[int] = []
        while time.monotonic() < deadline and run.poll() is None:
            try:
                document = json.loads(progress.location(nemar_out).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                document = {"running": []}
            workers = children(run.pid)
            if (
                document["running"]
                and document["running"][0]["step"] == "ica"
                and len(workers) >= 3
            ):
                break
            time.sleep(0.05)
        assert run.poll() is None, "the run ended before its workers were seen"
        assert len(workers) >= 3
        run.send_signal(signal.SIGTERM)  # the run's process only, not its group
        assert run.wait(timeout=60) == 128 + signal.SIGTERM
        deadline = time.monotonic() + 5  # the run ended its workers: none is left to wind down
        while time.monotonic() < deadline and any(alive(pid) for pid in workers):
            time.sleep(0.1)
        assert not [pid for pid in workers if alive(pid)]
    finally:
        if run.poll() is None:
            run.kill()
            run.wait()


def test_a_run_of_fewer_recordings_than_the_width_runs_at_their_count():
    canary = [(33, 262_250), (33, 116_750)]  # two recordings: the rule alone would give five
    two = parallel.plan_for("auto", True, 11_264, canary)
    assert (two.width, two.allocator_limit_mb) == (2, device.share_limit_mb(11_264, 2))
    assert parallel.plan_for(3, False, None, canary).width == 2  # a number too
    assert parallel.plan_for(3, False, None, [], count=1).width == 1
    assert parallel.plan_for(3, False, None, [], count=0).width == 1  # never below one


def test_the_next_recording_waits_while_the_jobs_width_now_is_full():
    # the gate reads the lane's width, which an event lowers below the width the run started at
    assert parallel.K == 5
    from nemar_process import cli as command

    assert command.next_slot(1, 1, idle=2) is None  # width lowered to one: one runs, none starts
    assert command.next_slot(0, 1, idle=2) == 2
    assert command.next_slot(2, 3, idle=None) is None  # every worker busy
    assert command.next_slot(2, 3, idle=0) == 0


def test_the_index_gives_each_stores_channels_and_samples(served):  # noqa: F811
    from nemar_process.common import zarr_input

    source = zarr_input.ZarrSource(
        z.ORIGIN,
        z.DATASET,
        z.VERSION,
        zarr_input.attest(z.SOURCE_COMMIT),
        fetch=z.StandIn(served.port).fetch,
    )
    source.open()
    assert parallel.dimensions(source.index.store(z.EEG_ONE)) == (z.N_CHANNELS, z.N_SAMPLES)
    assert parallel.dimensions(source.index.store(z.EMG)) is None  # no EEG group


def test_a_workers_source_is_the_runs_index_unread_and_its_reads_are_capped(served):  # noqa: F811
    from nemar_process.common import zarr_input

    stand_in = z.StandIn(served.port)
    source = zarr_input.ZarrSource(
        z.ORIGIN, z.DATASET, z.VERSION, zarr_input.attest(z.SOURCE_COMMIT), fetch=stand_in.fetch
    )
    source.open()
    asked = len(stand_in.urls)
    handed = source.handoff()
    worker = zarr_input.ZarrSource.adopt(handed, 3)
    assert len(stand_in.urls) == asked  # the index was not read again
    assert (worker.digest, worker.transport.bytes_read) == (source.digest, 0)
    assert [worker.transport.max_reads, source.transport.max_reads] == [2, 8]
    assert [zarr_input.reads_per_worker(w) for w in (1, 2, 3, 5, 8, 9)] == [8, 4, 2, 1, 1, 1]
    with pytest.raises(zarr_input.SourceRefused):
        zarr_input.ZarrSource.adopt(dataclasses.replace(handed, body=handed.body + b" "), 3)


class Pool:
    """A run's real worker processes on the three-recording dataset, waiting for recordings."""

    def __init__(self, tmp_path: Path, size: int) -> None:
        from nemar_process import cli as command
        from nemar_process.common import determinism
        from recipe_support import make_context

        context = make_context()
        options = RECIPE.option_values({"ica_max_iter": 5})
        self.setup = command.WorkerSetup(
            recipe_id="nemar-ica",
            input="bids",
            dataset_dir=dataset(tmp_path / "data" / "xx000001"),
            identity=context.identity,
            engine=determinism.engine_info(1, {}),
            seeds=dict(context.seeds),
            options=options,
            out=tmp_path / "out",
            parent=os.getpid(),
            width=size,
        )
        self.workers = command.Workers(self.setup, size)

    def pids(self) -> list[int]:
        return [held[0].pid for held in self.workers._slots if held is not None]

    def wait_ready(self, count: int) -> None:
        while len(self.workers.ready) < count:
            slot, message = self.workers.receive()
            assert message == ("ready",), message
            self.workers.ready.add(slot)


def test_surplus_idle_workers_are_stopped_when_the_jobs_width_falls(tmp_path, monkeypatch):
    for name in RUNNER_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    pool = Pool(tmp_path, 3)
    try:
        pool.workers.start()
        pool.wait_ready(3)
        before = pool.pids()
        lane = device.Lane(width=3)
        lane.take({}, [{"event": "cuda_oom", "path": "a"}, {"event": "cuda_oom", "path": "b"}])
        pool.workers.shrink(lane.width)  # what the run does after it takes a worker's events
        assert lane.width == 1
        assert pool.workers.live() == 1
        assert [pid for pid in before if alive(pid)] == pool.pids()
        last = pool.workers.idle()
        assert last is not None
        pool.workers.busy[last] = 0  # the last one is busy: it is kept
        pool.workers.shrink(0)
        assert pool.workers.live() == 1
    finally:
        pool.workers.terminate()
    assert not [pid for pid in before if alive(pid)]


def test_a_worker_killed_mid_fit_fails_its_recording_and_is_replaced(tmp_path):
    long = dict.fromkeys(SAMPLES, 60000)
    data = dataset(tmp_path / "data" / "xx000001", long)
    nemar_out = tmp_path / "out"
    nemar_out.mkdir()
    served_log = tmp_path / "served.log"
    env = environment(nemar_out)
    env["PYTHONPATH"] = os.pathsep.join((str(hooked(tmp_path)), env["PYTHONPATH"]))
    env["GC1_SERVED_LOG"] = str(served_log)
    run = subprocess.Popen(
        command(data, nemar_out, 2, max_iter=400),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120
        killed = target = None
        while time.monotonic() < deadline and run.poll() is None:
            try:
                document = json.loads(progress.location(nemar_out).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                document = {"running": []}
            workers = children(run.pid)
            running = document["running"]
            if running and running[0]["step"] == "ica" and len(workers) == 2:
                # the worker that was handed the recording the progress file names as running
                target = running[0]["path"]
                lines = served_log.read_text(encoding="utf-8").splitlines()
                runs = [
                    int(pid)
                    for pid, path in (line.split(" ", 1) for line in lines)
                    if path == target
                ]
                killed = runs[-1]
                os.kill(killed, signal.SIGKILL)  # it dies in the middle of that recording's fit
                break
            time.sleep(0.05)
        assert killed is not None, "the workers were not seen at work"
        # a replacement takes the killed worker's place while the run goes on
        replaced = []
        deadline = time.monotonic() + 120
        while not replaced and time.monotonic() < deadline and run.poll() is None:
            replaced = [pid for pid in children(run.pid) if pid not in workers]
            time.sleep(0.05)
        assert replaced, "no worker took the killed one's place"
        _, err = run.communicate(timeout=600)
        assert run.returncode == 0, err[-3000:]
    finally:
        if run.poll() is None:
            run.kill()
            run.wait()
    lines = (nemar_out / "product" / "desc-nemarica_recordings.tsv").read_text().splitlines()
    names = lines[0].split("\t")
    rows = [dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:]]
    outcomes = sorted((row["status"], row["code"], row["detail"]) for row in rows)
    # the killed worker's recording failed; the other two, one of them by the replacement, succeeded
    failed = [row["path"] for row in rows if row["status"] == "failed"]
    assert failed == [target]
    assert outcomes == [
        ("failed", "internal_error", "WorkerExited"),
        ("succeeded", "n/a", "n/a"),
        ("succeeded", "n/a", "n/a"),
    ]
    assert (nemar_out / "product" / "desc-nemarica_signalJourney.json").is_file()


@pytest.mark.parametrize(
    ("fault", "step"), [("asr_unstable", "asr"), ("rank_collapsed", "ica")], ids=["asr", "rank"]
)
def test_an_fx2_refusal_in_a_worker_is_the_refusal_at_width_one(tmp_path, fault, step):
    """A recording refused ``asr_unstable`` or ``rank_collapsed`` (the FX2 guards) in a worker at
    ``--ica-parallel 2`` has the row it has at width one: the same status, code, step and detail,
    and the other recording, run beside it, still succeeds. The fault is the FX2 tests' (eegprep's
    real ``clean_asr``, its output scaled), made in each process by the test's ``sitecustomize``."""
    data = dataset(tmp_path / "data" / "xx000001", {"sub-01": 7_000, "sub-02": 7_000})
    target, other = ("sub-0{0}/eeg/sub-0{0}_task-rest_eeg.set".format(n) for n in (1, 2))
    hook = hooked(tmp_path)
    tables, stderr = {}, {}
    for width in (2, 1):
        nemar_out = tmp_path / "w{}".format(width)
        nemar_out.mkdir()
        env = environment(nemar_out)
        env["PYTHONPATH"] = os.pathsep.join((str(hook), env["PYTHONPATH"]))
        env["FX2_FAULT"] = "{}|{}".format(target, fault)
        done = subprocess.run(
            command(data, nemar_out, width), env=env, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr[-3000:]  # one recording succeeded
        product = nemar_out / "product"
        nemar = json.loads((product / "desc-nemarica_signalJourney.json").read_text())
        assert nemar["extensions"]["nemar"]["ica_run"]["parallel"]["width"] == width
        tables[width] = (product / "desc-nemarica_recordings.tsv").read_text(encoding="utf-8")
        stderr[width] = done.stderr
    lines = tables[2].splitlines()
    names = lines[0].split("\t")
    rows = {
        row["path"]: row
        for row in (dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:])
    }
    assert (rows[target]["status"], rows[target]["code"], rows[target]["step"]) == (
        "failed",
        "step_failed",
        step,
    )
    assert rows[target]["detail"] == fault
    assert rows[other]["status"] == "succeeded"
    assert tables[2] == tables[1]  # the refused row and the other recording's, byte for byte
    for width in (2, 1):
        assert (
            "recording={} status=failed code=step_failed step={} error={}".format(
                target, step, fault
            )
            in stderr[width].splitlines()
        )


# ---- the serving copy at width W ----------------------------------------------------------------

STANDIN_HOOK = """
import os
_port = os.environ.get("GC1_STANDIN_PORT")
if _port:
    import zarr_support
    from nemar_process.common import zarr_hosts, zarr_input

    class LoopbackFence(zarr_hosts.Fence):
        # the recipe's own socket fence, with the stand-in's loopback address admitted beside the
        # allowlist: every other lookup and connection is refused as in a real run
        def __init__(self):
            super().__init__((*zarr_hosts.ALLOWED_HOSTS, "127.0.0.1"))

        def check_connect(self, address):
            if isinstance(address, tuple) and address and address[0] == "127.0.0.1":
                return
            super().check_connect(address)

    def fenced(what):
        # the process (the run's or a worker's) has a fence open, or nothing may be read
        if not zarr_hosts._open:
            raise RuntimeError(what + " outside the network fence")

    _stand_in = zarr_support.StandIn(int(_port))

    def fetch(*args, **kwargs):
        fenced("a read")
        return _stand_in.fetch(*args, **kwargs)

    _adopt = zarr_input.ZarrSource.adopt.__func__

    def adopt(cls, handed, width):
        fenced("a worker's source")  # the fence comes before the worker's source is built
        return _adopt(cls, handed, width)

    # the external Zarr hosts, answered by the test's stand-in on the loopback address
    zarr_input.fetch_https = fetch
    zarr_hosts.fence = LoopbackFence
    zarr_input.ZarrSource.adopt = classmethod(adopt)
_served = os.environ.get("GC1_SERVED_LOG")
_hold = os.environ.get("GC1_HOLD")
if _served or _hold:
    import time as _time

    from nemar_process import cli as _cli

    _serve = _cli.serve

    def serve(recipe, context, out, task, results):
        if _served:
            # which worker runs which recording, for a test that ends one worker
            with open(_served, "a", encoding="utf-8") as log:
                log.write("{} {}\\n".format(os.getpid(), task.recording.path))
        if _hold:
            # "<path>|<glob>,<glob>": the worker handed that recording waits, before it starts it,
            # until every glob names a file under the product (the other recordings placed), so
            # the order the recordings end in is fixed whatever the machine's scheduling
            held, _, wanted = _hold.partition("|")
            deadline = _time.monotonic() + 300
            while task.recording.path == held and _time.monotonic() < deadline:
                if all(any(out.glob(pattern)) for pattern in wanted.split(",")):
                    break
                _time.sleep(0.05)
        return _serve(recipe, context, out, task, results)

    _cli.serve = serve
_fault = os.environ.get("FX2_FAULT")
if _fault:
    import functools as _functools
    import math as _math

    from nemar_process import cli as _fx_cli
    from nemar_process.nemar_ica import steps as _steps

    # "<path>|asr_unstable" or "<path>|rank_collapsed": eegprep's real clean_asr runs for every
    # recording, and for that one recording its output is scaled as the FX2 tests of
    # test_nemar_ica.py scale it (a 123-sample burst of 1e13, or a 1e15 offset along one direction
    # with the ASR guard lifted for that recording alone); nothing of the recipe is replaced
    _target, _, _kind = _fault.partition("|")
    _current = [None]
    _stage = _fx_cli.stage_recording

    def _scaled(data):
        import numpy as _np

        data = _np.array(data, dtype=_np.float64)
        middle = data.shape[1] // 2
        if _kind == "asr_unstable":
            data[:, middle : middle + 123] *= 1e13
        else:
            direction = _np.random.default_rng(7).standard_normal(data.shape[0])
            data[:, middle : middle + 123] += 1e15 * direction[:, None]
        return data

    def _wrap_asr():
        import eegprep as _eegprep

        if getattr(_eegprep.clean_asr, "_fx2", False):
            return
        _real = _eegprep.clean_asr

        @_functools.wraps(_real)  # the real signature, which the recipe reads for its parameters
        def clean_asr(eeg, *args, **kwargs):
            repaired, state = _real(eeg, *args, **kwargs)
            if _current[0] == _target:
                repaired["data"] = _scaled(repaired["data"])
            return repaired, state

        clean_asr._fx2 = True
        _eegprep.clean_asr = clean_asr

    def stage_recording(recipe, recording, context, out, counter):
        # the first half of the failure boundary, in a worker as at width one
        _wrap_asr()
        _current[0] = recording.path
        limit = _steps.ASR_GAIN_LIMIT
        if _kind == "rank_collapsed" and recording.path == _target:
            _steps.ASR_GAIN_LIMIT = _math.inf
        try:
            return _stage(recipe, recording, context, out, counter)
        finally:
            _current[0] = None
            _steps.ASR_GAIN_LIMIT = limit

    _fx_cli.stage_recording = stage_recording
"""


def hooked(base: Path) -> Path:
    """A directory holding the test's ``sitecustomize``, which the run and its workers load."""
    hook = base / "hook"
    hook.mkdir(exist_ok=True)
    (hook / "sitecustomize.py").write_text(STANDIN_HOOK, encoding="utf-8")
    return hook


STORES = (z.EEG_ONE, z.EEG_TWO, z.EEG_MU)


@pytest.fixture(scope="module")
def zarr_runs(tmp_path_factory):
    """``--input zarr`` at width three and at width one, in processes of their own (so are the
    workers), reading three located stores of the local stand-in for NEMAR's Zarr hosts."""
    base = tmp_path_factory.mktemp("zarr-parallel")
    located = z.root_attributes(z.POSITIONS, "CapTrak", "mm")
    stand_in = z.Served(base / "served", attributes=dict.fromkeys(STORES, located))
    hook = hooked(base)
    found = {}
    try:
        for width in (3, 1):
            nemar_out = base / "w{}".format(width)
            nemar_out.mkdir()
            env = environment(nemar_out)
            env["PYTHONPATH"] = os.pathsep.join(
                str(p) for p in (hook, ROOT / "recipes", ROOT / "tests", ROOT / "tests" / "standin")
            )
            env["GC1_STANDIN_PORT"] = str(stand_in.port)
            argv = [
                sys.executable,
                "-m",
                "nemar_process",
                "run",
                "nemar-ica",
                "--input",
                "zarr",
                "--zarr-base",
                z.ORIGIN,
                "--dataset-id",
                z.DATASET,
                "--dataset-version",
                z.VERSION,
                "--source-commit",
                z.SOURCE_COMMIT,
                "--run-id",
                "gc1",
                "--image-digest",
                "sha256:" + "0" * 64,
                "--out",
                str(nemar_out / "product"),
                "--ica-max-iter",
                "5",
                "--ica-parallel",
                str(width),
                *(argument for path in STORES for argument in ("--recording", path)),
            ]
            done = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
            assert done.returncode == 0, done.stderr[-3000:]
            found[width] = nemar_out / "product"
    finally:
        stand_in.close()
    return found


def test_the_serving_copy_at_width_three_writes_the_product_of_width_one(zarr_runs):
    wide, one = zarr_runs[3], zarr_runs[1]
    same_but_for_the_run_facts(wide, one)
    nemar = json.loads((wide / "desc-nemarica_signalJourney.json").read_text())["extensions"][
        "nemar"
    ]
    single = json.loads((one / "desc-nemarica_signalJourney.json").read_text())["extensions"][
        "nemar"
    ]
    # the input block, merged from the workers' reads, is a width-one run's: every byte, host and
    # store digest, and the input digest over the stores in path order
    assert nemar["input"] == single["input"]
    assert nemar["input"]["bytes_read"] > 0
    assert nemar["input"]["stores_unread"] == []
    assert [row["path"] for row in nemar["input"]["stores_content"]] == sorted(STORES)
    assert nemar["counts"]["succeeded"] == 3
    assert (nemar["ica_run"]["parallel"]["width"], single["ica_run"]["parallel"]["width"]) == (3, 1)
    # the sizes came from the index: eight channels
    assert nemar["ica_run"]["parallel"]["r_bound"] == z.N_CHANNELS - 1


def test_the_content_digest_leaves_the_width_facts_out_as_it_leaves_the_run_id():
    from nemar_process.common import records

    def record(**ica):
        base = {"engine": "pamica-torch", "parallel_width": 1, "gpu_allocator_limit_mb": 11_264}
        return {"extensions": {"nemar": {"run_id": "a", "ica": {**base, **ica}}}}

    one = records.content_sha256(record())
    assert records.content_sha256(record(parallel_width=5, gpu_allocator_limit_mb=1857)) == one
    assert records.content_sha256(record(engine="amica15")) != one  # any other field still counts
    assert records.WIDTH_FACTS == ("parallel_width", "gpu_allocator_limit_mb")
