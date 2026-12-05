"""The launcher with ``NEMAR_CONTAINER_RUNTIME=docker``, against a real Docker daemon and a real image.

The real launcher (in this process), the repository's stand-in data plane and compute routes, and a
real container started from an image pinned by digest. One probe runs inside the container and
writes what it can see to ``/work/outputs/facts.json``; the assertions are made here on the host,
against that file, never against what the launcher asked for. The memory test starts a second
container that allocates past its limit and checks it is killed and recorded as ``out_of_memory``.
The engine's ``State.OOMKilled`` is false for about 2 in 100 of those kills (nemarOrg/nemar-process#168);
the launcher's second witness, the kernel's own count, is what makes the record the same every time.

The image is pulled once per session, before the launches, by the ``docker_image`` fixture
(``tests/docker_support.py``): a registry that refuses an anonymous pull (a quota per source address,
which a CI runner shares) is retried and the next registry serving the same digest is tried, inside one
deadline, and a pull no registry serves fails with the registries' own words. The launches find the
image present; the launcher's real pull is what
``test_a_digest_no_registry_serves_is_image_missing_and_the_log_says_why`` runs.

Where there is no usable Docker the tests skip with the reason stated; in the docker CI job
(``NEMAR_REQUIRE_DOCKER=1``) that is a failure, never a skip. ``NEMAR_TEST_ENGINE=podman`` runs the
same tests against Podman.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest
from docker_support import (
    ENGINE,
    IMAGE_DIGEST,
    IMAGE_HEX,
    REPOSITORIES,
    UNPULLED_HEX,
    PulledImage,
    engine_ready,
)
from harness import DATASET_ID, DATASET_VERSION, Rig, make_bundle

pytestmark = pytest.mark.docker

# The small public image the container tests run is docker_support's, pinned by digest (an OCI index);
# its registry is on the launcher's allowlist only because the test names it (the default is ghcr.io).
RUNNER_LABEL = "rnr_0123456789abcdef01234567"
MEMORY_LIMIT_MB = 128

PROBE = r"""
import json
import os

facts = {}
facts["uid"] = os.getuid()
facts["env"] = dict(os.environ)
facts["cwd"] = os.getcwd()
facts["root_entries"] = sorted(os.listdir("/"))
facts["data_files"] = sorted(os.listdir("/data/nm000104"))
with open("/data/nm000104/README", "rb") as handle:
    facts["readme_head"] = handle.read(16).decode("utf-8", "replace")
facts["mountinfo"] = open("/proc/self/mountinfo").read()
status = dict(
    line.split(":\t", 1) for line in open("/proc/self/status").read().splitlines() if ":\t" in line
)
facts["no_new_privs"] = status.get("NoNewPrivs")
facts["cap_eff"] = status.get("CapEff")
facts["process_count"] = len([n for n in os.listdir("/proc") if n.isdigit()])


def first_line(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


# The limits as the container itself sees them (cgroup v2 files, else the v1 ones): a daemon that
# dropped a flag silently would show an unlimited value here.
facts["cgroup"] = {
    "cpu.max": first_line("/sys/fs/cgroup/cpu.max"),
    "memory.max": first_line("/sys/fs/cgroup/memory.max"),
    "memory.swap.max": first_line("/sys/fs/cgroup/memory.swap.max"),
    "pids.max": first_line("/sys/fs/cgroup/pids.max"),
    "v1.memory": first_line("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    "v1.cfs_quota": first_line("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    "v1.cfs_period": first_line("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    "v1.pids": first_line("/sys/fs/cgroup/pids/pids.max"),
}


def can_write(directory):
    target = os.path.join(directory, "probe-write")
    try:
        with open(target, "w") as handle:
            handle.write("x")
        os.unlink(target)
        return True
    except OSError:
        return False


facts["can_write"] = {
    d: can_write(d) for d in ("/code", "/data/nm000104", "/work", "/work/outputs", "/tmp", "/", "/etc")
}
with open(os.path.join(os.environ["NEMAR_OUT"], "facts.json"), "w") as handle:
    json.dump(facts, handle)
"""

EAT_MEMORY = "chunks = []\nwhile True:\n    chunks.append(b'x' * (16 << 20))\n"


def image_spec(rig: Rig, image: PulledImage, **overrides) -> dict:
    spec = rig.spec(**overrides)
    spec["image"] = {"uri": image.uri, "digest": IMAGE_DIGEST, "sif": IMAGE_HEX + ".sif"}
    return spec


def containers_left() -> str:
    """The containers THIS test's launches made and did not remove: by the test's own runner label
    (a filter on the job label or the name would see other runners' containers on a shared daemon)."""
    done = subprocess.run(
        [ENGINE, "ps", "--all", "--quiet", "--filter", "label=nemar.runner=" + RUNNER_LABEL],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return done.stdout.strip()


@pytest.fixture(scope="module")
def probed(tmp_path_factory, docker_image):
    tmp = tmp_path_factory.mktemp("docker")
    rig = Rig(tmp, "docker")
    bundle = rig.set_bundle(make_bundle({"probe.py": PROBE}))
    spec = image_spec(
        rig,
        docker_image,
        runtime="python",
        entry="probe.py",
        bundle=bundle,
        datasets=[
            {
                "id": DATASET_ID,
                "version": DATASET_VERSION,
                "include": ["README", "participants.tsv"],
            }
        ],
        env={"OMP_NUM_THREADS": "3"},
    )
    launch = rig.launch(
        spec,
        NEMAR_CONTAINER_RUNTIME=ENGINE,
        NEMAR_CPUS="1",
        NEMAR_MEMORY_MB="512",
        NEMAR_ALLOWED_REGISTRIES=docker_image.registry,
        NEMAR_RUNNER_LABEL=RUNNER_LABEL,
        NEMAR_TEST_CANARY="host-only-secret-canary",
    )
    assert launch.exit == 0, launch.log + launch.stderr
    facts = json.loads((launch.out / "work" / "outputs" / "facts.json").read_text())
    yield rig, launch, facts
    rig.close()


def test_the_container_reads_its_read_only_data_bind(probed):
    _rig, _launch, facts = probed
    assert facts["data_files"] == ["README", "participants.tsv"]
    assert facts["readme_head"]


def test_it_cannot_write_the_data_the_code_or_the_root_and_can_write_work_and_tmp(probed):
    _rig, _launch, facts = probed
    writable = facts["can_write"]
    assert writable["/data/nm000104"] is False
    assert writable["/code"] is False
    assert writable["/"] is False
    assert writable["/etc"] is False
    assert writable["/work"] is True
    assert writable["/work/outputs"] is True
    assert writable["/tmp"] is True


def test_what_it_wrote_to_work_outputs_is_hashed_by_the_launcher(probed):
    _rig, launch, _facts = probed
    assert [f["path"] for f in launch.manifest["files"]] == ["facts.json"]


def test_it_runs_as_the_launchers_user_with_no_capabilities_and_no_new_privileges(probed):
    _rig, _launch, facts = probed
    assert facts["uid"] == os.getuid()
    assert facts["cap_eff"] == "0" * 16
    assert facts["no_new_privs"] == "1"


def test_its_environment_is_the_allowlist_and_the_output_path(probed):
    rig, _launch, facts = probed
    env = facts["env"]
    assert env["OMP_NUM_THREADS"] == "3"
    assert env["NEMAR_OUT"] == "/work/outputs"
    for name in (
        "NEMAR_TEST_CANARY",
        "NEMAR_LAUNCH_SPEC",
        "NEMAR_CONTAINER_RUNTIME",
        "NEMAR_RUNNER_LABEL",
        "NEMAR_CPUS",
        "NEMAR_MEMORY_MB",
        "_tapisExecSystemOutputDir",
        "SLURM_TMPDIR",
    ):
        assert name not in env, name
    assert str(rig.out) not in json.dumps(env)


def test_the_launcher_directory_is_not_inside_and_the_working_directory_is_work(probed):
    rig, _launch, facts = probed
    assert facts["cwd"] == "/work"
    assert "launcher" not in facts["root_entries"]
    assert str(rig.out / "launcher") not in facts["mountinfo"]


def test_the_limits_are_in_force_inside_the_container(probed):
    _rig, _launch, facts = probed
    limits = facts["cgroup"]
    if limits["memory.max"] is not None:  # cgroup v2
        assert limits["memory.max"] == str(512 << 20)
        assert limits["memory.swap.max"] == "0"
        assert limits["cpu.max"].split()[0] == limits["cpu.max"].split()[1]  # one CPU's quota
        assert limits["pids.max"] == "4096"
    else:  # cgroup v1
        assert limits["v1.memory"] == str(512 << 20)
        assert limits["v1.cfs_quota"] == limits["v1.cfs_period"]
        assert limits["v1.pids"] == "4096"


def test_it_has_a_process_namespace_of_its_own(probed):
    _rig, _launch, facts = probed
    assert facts["process_count"] < 10


def test_no_container_is_left_behind(probed):
    assert containers_left() == ""


def test_a_container_that_outgrows_its_memory_limit_is_killed_and_recorded(tmp_path, docker_image):
    rig = Rig(tmp_path, "docker")
    try:
        bundle = rig.set_bundle(make_bundle({"eat.py": EAT_MEMORY}))
        spec = image_spec(rig, docker_image, runtime="python", entry="eat.py", bundle=bundle)
        launch = rig.launch(
            spec,
            NEMAR_CONTAINER_RUNTIME=ENGINE,
            NEMAR_CPUS="1",
            NEMAR_MEMORY_MB=str(MEMORY_LIMIT_MB),
            NEMAR_ALLOWED_REGISTRIES=docker_image.registry,
            NEMAR_RUNNER_LABEL=RUNNER_LABEL,
        )
        assert launch.exit == 14, launch.log + launch.stderr
        result = launch.result
        assert result is not None
        assert result["failure_code"] == "out_of_memory"
        assert result["entry_exit_code"] == 137
        assert containers_left() == ""
    finally:
        rig.close()


def test_an_entry_that_exits_137_by_itself_is_not_out_of_memory(tmp_path, docker_image):
    # the other direction of the memory test above: no kernel kill, so neither the engine's flag
    # nor the kernel's count vouches for the 137, though a kill ended the container before this one
    rig = Rig(tmp_path, "docker")
    try:
        bundle = rig.set_bundle(make_bundle({"quit.py": "raise SystemExit(137)\n"}))
        spec = image_spec(rig, docker_image, runtime="python", entry="quit.py", bundle=bundle)
        launch = rig.launch(
            spec,
            NEMAR_CONTAINER_RUNTIME=ENGINE,
            NEMAR_CPUS="1",
            NEMAR_MEMORY_MB="256",
            NEMAR_ALLOWED_REGISTRIES=docker_image.registry,
            NEMAR_RUNNER_LABEL=RUNNER_LABEL,
        )
        assert launch.exit == 13, launch.log + launch.stderr
        result = launch.result
        assert result is not None
        assert result["failure_code"] == "runtime_error"
        assert result["detail"] == "entry_failed"
        assert result["entry_exit_code"] == 137
        assert containers_left() == ""
    finally:
        rig.close()


def test_the_containers_output_reaches_the_launcher_though_the_daemon_keeps_no_log(
    tmp_path, capfd, docker_image
):
    rig = Rig(tmp_path, "docker")
    try:
        bundle = rig.set_bundle(make_bundle({"say.py": "print('said-from-the-container')\n"}))
        spec = image_spec(rig, docker_image, runtime="python", entry="say.py", bundle=bundle)
        launch = rig.launch(
            spec,
            NEMAR_CONTAINER_RUNTIME=ENGINE,
            NEMAR_CPUS="1",
            NEMAR_MEMORY_MB="256",
            NEMAR_ALLOWED_REGISTRIES=docker_image.registry,
            NEMAR_RUNNER_LABEL=RUNNER_LABEL,
        )
        assert launch.exit == 0, launch.log + launch.stderr
        assert "said-from-the-container" in capfd.readouterr().out
        assert containers_left() == ""
    finally:
        rig.close()


def test_a_cpu_decision_for_a_gpu_job_tells_the_recipe_cpu_and_hands_over_no_gpu(
    tmp_path, docker_image
):
    """The card L3 case: a job that asked for a GPU, on a host with none (this daemon), whose runner
    decided the CPU. The launcher passes no `--gpus` (which a daemon without one would refuse), hides every
    GPU, and the recipe, inside a real container, reads `cpu` and the reason."""
    rig = Rig(tmp_path, "docker")
    try:
        probe = (
            "import json, os\n"
            "seen = {k: v for k, v in os.environ.items() if k.startswith(('NEMAR_', 'NVIDIA_', 'CUDA_'))}\n"
            "with open(os.path.join(os.environ['NEMAR_OUT'], 'device.json'), 'w') as handle:\n"
            "    json.dump(seen, handle)\n"
        )
        bundle = rig.set_bundle(make_bundle({"device.py": probe}))
        spec = image_spec(
            rig,
            docker_image,
            runtime="python",
            entry="device.py",
            bundle=bundle,
            resources={"gpus": 1},
        )
        launch = rig.launch(
            spec,
            NEMAR_CONTAINER_RUNTIME=ENGINE,
            NEMAR_CPUS="1",
            NEMAR_MEMORY_MB="256",
            NEMAR_ALLOWED_REGISTRIES=docker_image.registry,
            NEMAR_RUNNER_LABEL=RUNNER_LABEL,
            NEMAR_DEVICE="cpu",
            NEMAR_DEVICE_REASON="gpu_busy",
        )
        assert launch.exit == 0, launch.log + launch.stderr
        seen = json.loads((launch.out / "work" / "outputs" / "device.json").read_text())
        assert seen["NEMAR_DEVICE"] == "cpu"
        assert seen["NEMAR_DEVICE_REASON"] == "gpu_busy"
        assert seen["NVIDIA_VISIBLE_DEVICES"] == "void"
        assert "NEMAR_GPU_MEMORY_MB" not in seen
        assert "CUDA_VISIBLE_DEVICES" not in seen
        assert launch.provenance is not None
        assert launch.provenance["device"] == {
            "device": "cpu",
            "reason": "gpu_busy",
            "gpu_index": None,
            "memory_mb": None,
        }
        assert containers_left() == ""
    finally:
        rig.close()


def test_docker_reads_the_flag_that_names_one_gpu_by_its_identifier(docker_image):
    """What the launcher passes for a `cuda` decision is `--gpus device=<GPU identifier>`. A daemon without
    a GPU refuses to start such a container, for the lack of one; what this pins is that the client reads the
    flag (a malformed value is a refusal of the flag itself). Where there is a GPU the container may run."""
    if ENGINE != "docker":
        pytest.skip("only Docker's reading of --gpus is asked here")
    done = subprocess.run(
        [
            ENGINE,
            "run",
            "--rm",
            "--pull=never",
            "--gpus",
            "device=GPU-00000000-0000-0000-0000-000000000001",
            docker_image.reference,
            "true",
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=120,
    )
    assert 'for "--gpus" flag' not in done.stderr, done.stderr


def test_a_digest_no_registry_serves_is_image_missing_and_the_log_says_why(tmp_path):
    """The launcher's own pull against the real engine and a real registry: a digest the registry does
    not serve (or a registry that refuses, or no network: each is the engine refusing) ends the launch
    as ``image_missing`` before anything is fetched, and the log names the reason, never the engine's
    words."""
    engine_ready()
    image = PulledImage(REPOSITORIES[0])
    rig = Rig(tmp_path, "docker")
    try:
        bundle = rig.set_bundle(make_bundle({"main.py": "print('never runs')\n"}))
        spec = rig.spec(runtime="python", entry="main.py", bundle=bundle)
        spec["image"] = {
            "uri": "docker://" + image.unpulled(),
            "digest": "sha256:" + UNPULLED_HEX,
            "sif": UNPULLED_HEX + ".sif",
        }
        launch = rig.launch(
            spec,
            NEMAR_CONTAINER_RUNTIME=ENGINE,
            NEMAR_CPUS="1",
            NEMAR_MEMORY_MB="256",
            NEMAR_ALLOWED_REGISTRIES=image.registry,
            NEMAR_RUNNER_LABEL=RUNNER_LABEL,
        )
        result = launch.result
        assert result is not None, launch.log
        assert (launch.exit, result["detail"]) == (13, "image_missing"), launch.log
        assert "INFO image: pulling\n" in launch.log
        assert "ERROR image_missing reason=pull_failed (exit " in launch.log
        assert "Error response from daemon" not in launch.launcher_text()
        assert not [r for r in rig.server.requests if r.path.endswith("/bundle")]
        assert containers_left() == ""
    finally:
        rig.close()
