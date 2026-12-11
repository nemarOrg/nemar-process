"""The runner's disk for products, stated at every claim as `free_disk_bytes` (plan
derivative-store-direct, card NP4): the free bytes of the root's volume, plus what the directories of
the live jobs it holds take there, less the `max_scratch_gb` reserve, never below zero. The Worker
subtracts every held job's disk need; the runner never does. Real files, a real job thread and a real
child launcher throughout; the stand-in answers only NEMAR's routes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from nemar_runner import scratch
from runner_support import SIF, Rig, claim_job, job_dir, make_launcher, wait_for

MIB = 1024**2
GIB = 1024**3
WRITTEN = 16 * MIB  # what the held job writes before it waits
# The volume's free bytes move under a test while it runs (other processes write to it): every
# comparison with a reading of it allows this much either way. It is far below the reserve (1 GiB)
# and the bytes the held job writes, so neither term can hide inside it.
SLACK = 4 * MIB


def held_launcher(directory: Path, go: Path) -> Path:
    """A launcher that writes ``WRITTEN`` bytes into its output directory, then waits for ``go``."""
    return make_launcher(
        directory,
        "with open(os.path.join(OUT, 'product.bin'), 'wb') as h: h.write(os.urandom({}))\n"
        "open(os.path.join(OUT, 'written'), 'w').close()\n"
        "while not os.path.exists({!r}): time.sleep(0.02)\n"
        "write_result()\n".format(WRITTEN, str(go)),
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


def test_every_claim_states_the_disk_and_a_held_jobs_directory_is_added_back(rig):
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
        occupied = scratch.occupied_bytes(str(job_dir(rig, 1)))
        assert occupied >= WRITTEN

        before = scratch.free_bytes(str(rig.root))
        assert agent.claim_once() == []  # the second slot: the stand-in answers no job
        after = scratch.free_bytes(str(rig.root))
        second = rig.routes.bodies("claim")[1]["free_disk_bytes"]
        # the held job's directory is added back, and the job itself is never subtracted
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
