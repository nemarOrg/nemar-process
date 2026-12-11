"""The runner's disk for products, stated at every claim as `free_disk_bytes` (plan
derivative-store-direct, card NP4): the free bytes of the root's volume, plus what each live job it
holds has written of its product (`out/`, the part the Worker counts in the job's `disk_bytes`; never
`scratch/` or `home/`), less the `max_scratch_gb` reserve, never below zero. The Worker subtracts
every held job's disk need; the runner never does. Real files, a real job thread and a real child
launcher throughout; the stand-in answers only NEMAR's routes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from nemar_runner import scratch
from nemar_runner.config import Tuning
from runner_support import SIF, Rig, claim_job, job_dir, make_launcher, wait_for

MIB = 1024**2
GIB = 1024**3
WRITTEN = 16 * MIB  # what the held job writes of its product before it waits
SCRATCH = 24 * MIB  # and of its scratch, which the Worker never counts and so is never added back
# The volume's free bytes move under a test while it runs (other processes write to it): every
# comparison with a reading of it allows this much either way. It is far below the reserve (1 GiB)
# and the bytes the held job writes, so neither term can hide inside it.
SLACK = 4 * MIB


def held_launcher(directory: Path, go: Path) -> Path:
    """A launcher that writes ``WRITTEN`` bytes into its output directory and ``SCRATCH`` into its
    scratch and home, then waits for ``go``."""
    return make_launcher(
        directory,
        "with open(os.path.join(OUT, 'product.bin'), 'wb') as h: h.write(os.urandom({}))\n"
        "with open(os.path.join(os.environ['NEMAR_SCRATCH_DIR'], 's.bin'), 'wb') as h:\n"
        "    h.write(os.urandom({}))\n"
        "with open(os.path.join(os.environ['HOME'], 'h.bin'), 'wb') as h: h.write(os.urandom({}))\n"
        "open(os.path.join(OUT, 'written'), 'w').close()\n"
        "while not os.path.exists({!r}): time.sleep(0.02)\n"
        "write_result()\n".format(WRITTEN, SCRATCH, SCRATCH, str(go)),
    )


def go(rig) -> Path:
    """The file the held job waits for."""
    return rig.tmp / "go"


@pytest.fixture
def rig(tmp_path):
    made = Rig(tmp_path, launcher=held_launcher(tmp_path / "launcher", tmp_path / "go"))
    made.sif_root.mkdir()
    (made.sif_root / SIF).write_bytes(b"sif")
    yield made
    go(made).touch()
    made.close()


def test_every_claim_states_the_disk_and_only_a_held_jobs_product_is_added_back(rig):
    agent = rig.agent()
    try:
        reserve = rig.config.max_scratch_gb * GIB
        before = scratch.free_bytes(str(rig.root))
        rig.routes.claims.append({"jobs": [claim_job(1)], "min_runner_version": "0.1.0"})
        assert len(agent.claim_once()) == 1
        after = scratch.free_bytes(str(rig.root))
        [first] = rig.routes.bodies("claim")
        # holding nothing, the disk is the free bytes less the reserve
        assert min(before, after) - reserve - SLACK <= first["free_disk_bytes"]
        assert first["free_disk_bytes"] <= max(before, after) - reserve + SLACK

        out = job_dir(rig, 1) / "out"
        wait_for(lambda: (out / "written").exists(), what="the held job's bytes")
        occupied = scratch.occupied_bytes(str(job_dir(rig, 1) / "out"))
        assert occupied >= WRITTEN
        assert scratch.occupied_bytes(str(job_dir(rig, 1) / "scratch")) >= SCRATCH
        assert scratch.occupied_bytes(str(job_dir(rig, 1) / "home")) >= SCRATCH

        before = scratch.free_bytes(str(rig.root))
        assert agent.claim_once() == []  # the second slot: the stand-in answers no job
        after = scratch.free_bytes(str(rig.root))
        second = rig.routes.bodies("claim")[1]["free_disk_bytes"]
        # the held job's product is added back, its scratch and home are not, and the job itself is
        # never subtracted
        assert min(before, after) + occupied - reserve - SLACK <= second
        assert second <= max(before, after) + occupied - reserve + SLACK
        assert rig.routes.problems == []  # each body is the pinned schema's claim
    finally:
        go(rig).touch()
        agent.wait_for_jobs()
        agent.release()


def test_a_job_that_ended_is_no_longer_added(rig):
    agent = rig.agent()
    try:
        rig.routes.claims.append({"jobs": [claim_job(1)], "min_runner_version": "0.1.0"})
        agent.claim_once()
        wait_for(lambda: (job_dir(rig, 1) / "out" / "written").exists(), what="the held job")
        go(rig).touch()
        agent.wait_for_jobs()
        assert not job_dir(rig, 1).exists()
        reserve = rig.config.max_scratch_gb * GIB
        before = scratch.free_bytes(str(rig.root))
        stated = agent.disk_capacity()
        after = scratch.free_bytes(str(rig.root))
        assert (
            min(before, after) - reserve - SLACK <= stated <= max(before, after) - reserve + SLACK
        )
    finally:
        agent.release()


def test_the_capacity_is_never_below_zero():
    assert scratch.capacity(free=5 * GIB, held=2 * GIB, reserve=1 * GIB) == 6 * GIB
    assert scratch.capacity(free=1 * GIB, held=0, reserve=3 * GIB) == 0


def test_occupied_bytes_counts_blocks_once_and_never_follows_a_link(tmp_path):
    job = tmp_path / "job"
    (job / "out" / "deep").mkdir(parents=True)
    (job / "out" / "deep" / "a.bin").write_bytes(os.urandom(2 * MIB))
    os.link(job / "out" / "deep" / "a.bin", job / "out" / "a-again.bin")  # one inode, two names
    outside = tmp_path / "outside.bin"
    outside.write_bytes(os.urandom(8 * MIB))
    (job / "out" / "link").symlink_to(outside)
    (job / "out" / "dirlink").symlink_to(tmp_path)
    counted = scratch.occupied_bytes(str(job))
    assert 2 * MIB <= counted < 3 * MIB
    assert scratch.occupied_bytes(str(tmp_path / "gone")) == 0


def test_a_product_reading_is_kept_for_five_minutes_and_a_lease_let_go_is_forgotten(tmp_path):
    now = [1000.0]
    readings = scratch.ProductReadings(300.0, clock=lambda: now[0])
    job = tmp_path / "job"
    (job / "out").mkdir(parents=True)
    (job / "out" / "a.bin").write_bytes(os.urandom(MIB))
    first = readings.total({"lease": str(job)})
    assert first >= MIB
    (job / "out" / "b.bin").write_bytes(os.urandom(2 * MIB))
    now[0] += 299.0
    assert readings.total({"lease": str(job)}) == first  # within five minutes: the reading kept
    now[0] += 1.0
    assert readings.total({"lease": str(job)}) >= first + 2 * MIB  # read again
    assert readings.total({}) == 0
    (job / "out" / "c.bin").write_bytes(os.urandom(MIB))
    assert readings.total({"lease": str(job)}) >= first + 3 * MIB  # a lease held again is read anew
    assert Tuning().product_reading_seconds == 300.0


def test_a_deleted_product_counts_nothing_within_the_window(tmp_path):
    readings = scratch.ProductReadings(300.0, clock=lambda: 1000.0)
    job = tmp_path / "job"
    (job / "out").mkdir(parents=True)
    (job / "out" / "a.bin").write_bytes(os.urandom(MIB))
    assert readings.total({"lease": str(job)}) >= MIB
    scratch.discard(
        str(job / "out")
    )  # the job ended: its directory goes before its lease is let go
    assert readings.total({"lease": str(job)}) == 0
    (job / "out").mkdir()
    assert readings.total({"lease": str(job)}) == 0  # the old reading was dropped, not kept


def test_an_out_that_is_a_link_counts_nothing(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "big.bin").write_bytes(os.urandom(4 * MIB))
    job = tmp_path / "job"
    job.mkdir()
    (job / "out").symlink_to(elsewhere, target_is_directory=True)
    assert scratch.ProductReadings(300.0).total({"lease": str(job)}) == 0
