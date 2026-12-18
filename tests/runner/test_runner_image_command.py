"""The runner's image commands in separate processes, with loopback and executable stand-ins."""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from runner_support import HEX, SIF, wait_for, write_private
from test_runner_images import FAKE_RUNTIME
from test_verify_image import SIF_CONTENT, World, answer_for, backdate, calls, control, sif_manifest

DIGEST = "sha256:" + HEX
RUNNER = Path(__file__).resolve().parents[2] / "runner"
BOOT = """
import sys
from nemar_runner.__main__ import main
from nemar_runner.config import Tuning
tuning = Tuning(launch_path=sys.argv[1], registry_base=sys.argv[2], tick_seconds=0.02)
sys.exit(main(sys.argv[3:], tuning=tuning))
"""


@pytest.fixture
def world(tmp_path):
    made = World(tmp_path)
    runtime = FAKE_RUNTIME.format(python=sys.executable, record="apptainer.jsonl")
    made.rig.install("apptainer", runtime.replace('b"SIFDATA"', repr(SIF_CONTENT)))
    made.rig.secret_file.unlink()  # staging does not need a runner registration or a secret
    yield made
    made.close()


def config(world, **changes):
    rig = world.rig
    values = {
        "api_base": rig.server.base_url,
        "secret_file": str(rig.secret_file),
        "root": str(rig.root),
        "sif_root": str(rig.sif_root),
        "runtime": "apptainer",
        "slots": 1,
        "arch": "amd64",
        "max_scratch_gb": 1,
        "launcher_dir": str(rig.launcher),
    }
    values.update(changes)
    write_private(rig.config_file, json.dumps(values))


def start(world, action, digest=DIGEST):
    return subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            BOOT,
            str(world.bin),
            world.registry_server.base_url,
            "image",
            action,
            digest,
            "--config",
            str(world.rig.config_file),
        ],
        env={"PYTHONPATH": str(RUNNER)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def result(process):
    try:
        stdout, stderr = process.communicate(timeout=15)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert stderr == ""
    assert stdout.count("\n") == 1
    return process.returncode, stdout.rstrip("\n")


def run(world, action, digest=DIGEST):
    return result(start(world, action, digest))


def label(world):
    return "image={} layer={}".format(HEX[:12], world.layer.split(":")[1][:12])


def assert_clean(world):
    assert not list(world.sif_root.glob("*.part"))
    assert not list(world.rig.root.glob(".image-pull-*"))


def test_pulls_the_signed_manifest_and_removes_scratch(world):
    config(world)
    code, line = run(world, "pull")
    assert code == 0
    assert re.fullmatch(r"image: pulled " + label(world) + r" seconds=[0-9]+", line)
    assert (world.sif_root / SIF).read_bytes() == SIF_CONTENT
    [pull] = calls(world.bin, "apptainer")
    verb, part, source = pull["argv"]
    assert verb == "pull"
    assert Path(part).parent == world.sif_root
    assert Path(part).name.endswith(".part")
    assert source == "oras://ghcr.io/nemarorg/nemar-python-sif@" + world.manifest_digest
    job = Path(pull["cwd"])
    assert job.is_relative_to(world.rig.root)
    assert pull["env"]["HOME"] == str(job / "home")
    assert pull["env"]["APPTAINER_CACHEDIR"] == str(job / "scratch" / "runtime-cache")
    assert not job.exists()
    assert_clean(world)


def test_second_pull_checks_local_bytes_without_a_registry_request(world):
    config(world)
    assert run(world, "pull")[0] == 0
    previous_requests = list(world.registry.requests)
    assert len(previous_requests) == 2
    assert run(world, "pull") == (0, "image: present " + label(world))
    assert world.registry.requests == previous_requests
    assert len(calls(world.bin, "apptainer")) == 1
    assert_clean(world)


def test_disagreeing_cosign_digests_refuse_the_pull(world):
    config(world)
    reference = "ghcr.io/nemarorg/nemar-python-sif:sha256-" + HEX
    answer = json.loads(answer_for(reference, world.manifest_digest))
    answer.extend(json.loads(answer_for(reference, "sha256:" + "0" * 64)))
    control(world.bin, "answer", json.dumps(answer))
    assert run(world, "pull") == (1, "image: failed reason=digest_mismatch")
    assert not (world.sif_root / SIF).exists()
    assert not calls(world.bin, "apptainer")
    assert not world.registry.requests
    assert_clean(world)


def test_a_pulled_layer_that_does_not_hash_to_the_proof_is_removed(world):
    config(world)
    # Cosign names an artifact whose signed layer differs from the bytes Apptainer writes.
    body, digest, _layers = sif_manifest(b"a different SIF")
    world.registry.manifests[digest] = body
    control(world.bin, "tag_digest", digest)
    assert run(world, "pull") == (1, "image: failed reason=layer_mismatch")
    assert not (world.sif_root / SIF).exists()
    assert len(calls(world.bin, "apptainer")) == 1
    assert_clean(world)


def test_verification_off_is_refused_without_starting_either_program(world):
    config(world, verify_images=False)
    assert run(world, "pull") == (2, "image: refused reason=verification_off")
    assert not calls(world.bin)
    assert not calls(world.bin, "apptainer")
    assert not world.registry.requests
    assert not world.sif_root.exists()
    assert_clean(world)


def test_explicit_pull_works_when_jobs_are_configured_not_to_pull(world):
    config(world, sif_pull=False)
    code, line = run(world, "pull")
    assert code == 0
    assert line.startswith("image: pulled " + label(world))
    assert (world.sif_root / SIF).read_bytes() == SIF_CONTENT
    assert_clean(world)


def test_check_reports_absence_and_hashes_the_file_without_writing(world):
    config(world)
    assert run(world, "check") == (1, "image: absent")
    assert not world.sif_root.exists()
    assert not calls(world.bin)
    assert not calls(world.bin, "apptainer")
    assert run(world, "pull")[0] == 0

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in world.rig.root.rglob("*")}

    before = snapshot()
    requests = list(world.registry.requests)
    cosign = calls(world.bin)
    assert run(world, "check") == (0, "image: present " + label(world))
    final = world.sif_root / SIF
    final.write_bytes(b"corrupt")
    assert run(world, "check") == (1, "image: unverified reason=layer_mismatch")
    assert final.read_bytes() == b"corrupt"
    assert snapshot() == before
    assert world.registry.requests == requests
    assert calls(world.bin) == cosign
    assert len(calls(world.bin, "apptainer")) == 1
    assert_clean(world)


def test_check_of_an_expired_proof_requires_a_pull_to_refresh_it(world):
    config(world)
    assert run(world, "pull")[0] == 0
    backdate(world, 86401)
    assert run(world, "check") == (1, "image: unverified reason=proof_missing")
    assert run(world, "pull") == (0, "image: present " + label(world))
    assert run(world, "check") == (0, "image: present " + label(world))
    assert len(calls(world.bin, "apptainer")) == 1


@pytest.mark.parametrize("action", ["pull", "check"])
@pytest.mark.parametrize("digest", ["sha256:ABC", "sha256:" + "a" * 63, "a" * 64])
def test_malformed_digest_is_refused(world, action, digest):
    assert run(world, action, digest) == (2, "image: refused reason=digest_invalid")
    assert not calls(world.bin)
    assert not calls(world.bin, "apptainer")
    assert not world.registry.requests


def test_two_processes_pull_once_for_the_same_digest(world):
    config(world)
    (world.bin / "pull.slow").write_text("1.5")
    first = start(world, "pull")
    try:
        wait_for(lambda: calls(world.bin, "apptainer"), 5, "the first pull to start")
        second = start(world, "pull")
        assert result(second) == (0, "image: present " + label(world))
    finally:
        code, line = result(first)
    assert code == 0
    assert line.startswith("image: pulled " + label(world))
    assert len(calls(world.bin, "apptainer")) == 1
    assert (world.sif_root / SIF).read_bytes() == SIF_CONTENT
    assert_clean(world)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupt_stops_the_pull_and_cleans_up(world, signum):
    config(world)
    (world.bin / "pull.slow").write_text("8")
    process = start(world, "pull")
    try:
        wait_for(lambda: calls(world.bin, "apptainer"), 5, "the pull to start")
        process.send_signal(signum)
    finally:
        observed = result(process)
    assert observed == (1, "image: failed reason=interrupted")
    assert not (world.sif_root / SIF).exists()
    assert_clean(world)


@pytest.mark.parametrize(
    ("runtime_file", "reason"),
    [("pull.fail", "pull_failed"), ("pull.empty", "pull_empty"), ("apptainer", "runtime_missing")],
)
def test_runtime_failures_are_reported_as_fixed_words(world, runtime_file, reason):
    config(world)
    path = world.bin / runtime_file
    if path.exists():
        path.unlink()
    else:
        path.touch()
    assert run(world, "pull") == (1, "image: failed reason=" + reason)
    assert not (world.sif_root / SIF).exists()
    assert_clean(world)
