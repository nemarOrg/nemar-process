"""Several recordings at once (docs/recipes.md, ``nemar-ica``, "Recordings at once").

The width rule and the allocator limit are pure functions, tested at their boundaries with the
measured values (K 5, a context of 494 MiB, the allocator table by rank). The two device events per
width are tested through the run's own bookkeeping (``tally``, ``device.Lane``), with torch's own
CUDA out-of-memory error, which the recipe recognizes by its class. The runs are the command in its
own process on the CPU, where ``--ica-parallel N`` is taken as asked: three recordings, the first the
longest, at width three and at width one, give the same product but for the run facts listed here; the
table is in discovery order; the progress file names at most one running recording, the earliest
started; and a run ended by SIGTERM leaves no worker behind.
"""

from __future__ import annotations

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
from nemar_process.common import device, progress
from nemar_process.common.device import Resolution
from nemar_process.nemar_ica import RECIPE, parallel, tally
from recipe_support import ROOT, correlated_channels, sphere_positions, write_set

MIB = 1 << 20
GPU_IDLE = Resolution("auto", "cuda", "gpu_idle")
RUNNER_VARIABLES = (device.ENV_DEVICE, device.ENV_REASON, device.ENV_MEMORY)
IDENTITY = ["--dataset-id", "xx000001", "--dataset-version", "v1.0.0", "--run-id", "gc1"]
NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
# sub-01 is three times as long as the other two: started first, it ends last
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
    canary = [(33, 262_250), (33, 116_750)]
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
    for width in (3, 1):
        nemar_out = base / "w{}".format(width)
        nemar_out.mkdir()
        watcher = Watcher(nemar_out)
        watcher.start()
        done = subprocess.run(
            command(data, nemar_out, width),
            env=environment(nemar_out),
            capture_output=True,
            text=True,
            check=False,
        )
        watcher.done.set()
        watcher.join()
        assert done.returncode == 0, done.stderr[-3000:]
        found[width] = (nemar_out / "product", watcher.seen, done.stderr)
    return found


# The run facts the two widths' products differ by (design 8), besides the clock and the files that
# name a record by its digest: the dataset record's width plan, each recording's width, and so the
# content digest of each record, which the table carries.
CLOCK = ("executionDate", "executionDateTime", "started_utc", "finished_utc")
RUN_FACTS = (
    "parallel",
    "parallel_width",
    "record_content_sha256",
    "record_sha256",
    "sha256",
    "size",
)


def masked(value):
    if isinstance(value, dict):
        found = {}
        for key, item in value.items():
            if key in CLOCK or key in RUN_FACTS:
                found[key] = "*"
            elif key == "recordings":  # the dataset record's copy of the table's rows
                found[key] = [[*row[:-1], "*"] for row in item]
            else:
                found[key] = masked(item)
        return found
    if isinstance(value, list):
        return [masked(item) for item in value]
    return value


def test_width_three_and_width_one_write_the_same_product_but_for_the_run_facts(runs):
    wide, one = runs[3][0], runs[1][0]
    files = sorted(p.relative_to(wide).as_posix() for p in wide.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(one).as_posix() for p in one.rglob("*") if p.is_file())
    assert len([f for f in files if f.endswith("_signalJourney.json")]) == 4
    differing = []
    for name in files:
        a, b = (wide / name).read_bytes(), (one / name).read_bytes()
        if a == b:
            continue
        differing.append(name)
        if name.endswith(".json"):
            assert masked(json.loads(a)) == masked(json.loads(b)), name
        else:  # the table: the record digests, and nothing else
            column = 27  # record_content_sha256, the last column
            rows_a = [line.split("\t") for line in a.decode().splitlines()]
            rows_b = [line.split("\t") for line in b.decode().splitlines()]
            assert rows_a[0][column] == "record_content_sha256"
            assert [r[:column] for r in rows_a] == [r[:column] for r in rows_b], name
    # what differs is the records, the table that names them and the documents that name those
    assert all(
        name.endswith(("_signalJourney.json", "_recordings.tsv", "_dataquality.json", "_ica.json"))
        for name in differing
    ), differing
    # every state file, array and view is the same bytes
    assert any(name.endswith("_channels.tsv") for name in files)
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


def test_the_serving_copys_input_refuses_a_width_above_one_and_runs_one_at_a_time():
    from nemar_process.nemar_ica import options
    from recipe_support import make_context

    identity = make_context().identity
    zarr = RECIPE.reading("zarr")
    for given in ({"ica_parallel": "auto"}, {"ica_parallel": 1}):
        assert zarr.bind_options(given, identity) == given
    with pytest.raises(ValueError, match="--ica-parallel"):
        zarr.bind_options({"ica_parallel": 2}, identity)
    assert zarr.width({"ica_parallel": "auto"}, {}, []) == 1
    assert options.bind_zarr is zarr.bind_options
