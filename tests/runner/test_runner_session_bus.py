"""The session bus rootless Apptainer needs for its limits (nemarOrg/nemar-process#127).

Under cgroup v2, rootless Apptainer applies `--memory` and `--cpus` through the user's systemd
instance, reached over the session bus. The runner passes `DBUS_SESSION_BUS_ADDRESS` to the limits
probe only as `unix:path=<checked XDG_RUNTIME_DIR>/bus`, and only when that path is a socket the user
owns and not a link; an inherited value is never copied. The probe proves the limit applied from what
the container reports, not from its exit status. Everything here is a real directory, a real Unix
socket and a real child process; the runtime binary is a stand-in that records its environment.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from nemar_launch import run as launch_run
from nemar_launch.codes import Env
from nemar_runner import containers, doctor, images, job
from nemar_runner.config import Tuning
from runner_support import SIF, Rig, claim_job, claimed, make_launcher, write_private
from test_runner_doctor import diagnose
from test_runner_images import FAKE_RUNTIME, RECORD

BOGUS = "unix:path=/elsewhere/bus"
MiB64 = str(images.PROBE_MEMORY_BYTES)


@pytest.fixture
def runtime_dir(monkeypatch):
    """A runtime directory as the user's systemd makes one: the user's, mode 0700, and a short path
    (a Unix socket path is limited to about 100 bytes, which a pytest `tmp_path` can exceed)."""
    path = Path(tempfile.mkdtemp(prefix="nmrxdg", dir="/tmp"))
    path.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", BOGUS)  # inherited, and never to be copied
    yield path
    shutil.rmtree(path, ignore_errors=True)


def bind_socket(path: Path) -> socket.socket:
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    held.bind(str(path))
    return held


@pytest.fixture
def bus(runtime_dir):
    held = bind_socket(runtime_dir / "bus")
    yield runtime_dir / "bus"
    held.close()


# ---- the derivation --------------------------------------------------------------------------------


def test_a_users_socket_in_the_checked_runtime_dir_is_the_bus(runtime_dir, bus):
    assert containers.session_bus_address(str(runtime_dir)) == "unix:path={}".format(bus)
    assert containers.cgroup_environment() == {
        "XDG_RUNTIME_DIR": str(runtime_dir),
        "DBUS_SESSION_BUS_ADDRESS": "unix:path={}".format(bus),
    }


def test_a_regular_file_is_not_a_bus(runtime_dir):
    (runtime_dir / "bus").write_text("")
    assert containers.session_bus_address(str(runtime_dir)) is None
    assert containers.cgroup_environment() == {"XDG_RUNTIME_DIR": str(runtime_dir)}


def test_a_link_to_a_real_socket_is_not_a_bus(runtime_dir):
    elsewhere = Path(tempfile.mkdtemp(prefix="nmrbus", dir="/tmp"))
    try:
        held = bind_socket(elsewhere / "s")
        try:
            (runtime_dir / "bus").symlink_to(elsewhere / "s")
            assert containers.session_bus_address(str(runtime_dir)) is None
            assert "DBUS_SESSION_BUS_ADDRESS" not in containers.cgroup_environment()
        finally:
            held.close()
    finally:
        shutil.rmtree(elsewhere, ignore_errors=True)


def test_a_missing_bus_is_none_and_the_inherited_value_is_ignored(runtime_dir):
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == BOGUS
    assert containers.session_bus_address(str(runtime_dir)) is None
    assert containers.cgroup_environment() == {"XDG_RUNTIME_DIR": str(runtime_dir)}


def test_no_bus_without_a_checked_runtime_dir_even_with_a_socket(runtime_dir, bus):
    runtime_dir.chmod(0o755)  # no longer the user's private directory
    assert containers.cgroup_environment() == {}
    assert containers.session_bus_address(None) is None


def test_a_bus_path_a_dbus_address_would_need_escaped_is_refused(monkeypatch):
    path = Path(tempfile.mkdtemp(prefix="nmr,x=", dir="/tmp"))
    try:
        path.chmod(0o700)
        held = bind_socket(path / "bus")
        try:
            monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
            assert containers.session_bus_address(str(path)) is None
            assert containers.cgroup_environment() == {"XDG_RUNTIME_DIR": str(path)}
        finally:
            held.close()
    finally:
        shutil.rmtree(path, ignore_errors=True)


# ---- the probe ---------------------------------------------------------------------------------------

STAND_IN = """#!{python}
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "probe.json"), "w") as handle:
    json.dump({{"argv": sys.argv[1:], "env": dict(os.environ)}}, handle)
print(open(os.path.join(here, "memory_max")).read())
said = os.path.join(here, "stderr")
if os.path.exists(said):
    sys.stderr.write(open(said).read())
sys.exit(int(open(os.path.join(here, "status")).read()))
"""


@pytest.fixture
def runtime(tmp_path):
    """A stand-in runtime binary: it records how it was called and prints `memory_max`."""
    binary = tmp_path / "apptainer"
    binary.write_text(STAND_IN.format(python=sys.executable))
    binary.chmod(0o755)
    (tmp_path / "memory_max").write_text(MiB64)
    (tmp_path / "status").write_text("0")
    return binary


def probe(runtime) -> tuple[bool, dict]:
    ok = images.probe_limits(
        str(runtime), "/x.sif", Tuning(launch_path="/usr/bin:/bin"), "/home-of-job"
    )
    return ok, json.loads((runtime.parent / "probe.json").read_text())


def test_the_probe_gets_the_bus_and_the_runtime_dir(runtime, runtime_dir, bus):
    ok, seen = probe(runtime)
    assert ok is True
    assert seen["argv"] == ["exec", *images.PROBE_FLAGS, "/x.sif", *images.PROBE_COMMAND]
    assert seen["env"]["XDG_RUNTIME_DIR"] == str(runtime_dir)
    assert seen["env"]["DBUS_SESSION_BUS_ADDRESS"] == "unix:path={}".format(bus)
    assert set(seen["env"]) - {"PWD", "SHLVL", "_", "__CF_USER_TEXT_ENCODING"} == {
        "PATH",
        "LANG",
        "HOME",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
    }


def test_without_a_bus_the_probe_gets_no_dbus_value_at_all(runtime, runtime_dir):
    _, seen = probe(runtime)
    assert "DBUS_SESSION_BUS_ADDRESS" not in seen["env"]  # the inherited BOGUS is not copied
    assert seen["env"]["XDG_RUNTIME_DIR"] == str(runtime_dir)


def test_exit_zero_without_the_limit_applied_is_no(runtime, runtime_dir, bus):
    (runtime.parent / "memory_max").write_text("max\nmax\n")
    assert probe(runtime)[0] is False


def test_a_failing_runtime_is_no_even_when_it_prints_the_limit(runtime, runtime_dir, bus):
    (runtime.parent / "status").write_text("255")
    assert probe(runtime)[0] is False


@pytest.mark.parametrize(
    ("output", "applied"),
    [
        (MiB64 + "\n", True),
        ("max\n" + MiB64 + "\nmax\n", True),  # the limit on a group above the process's own
        ("", False),
        ("max\n", False),
        ("134217728\n", False),  # a limit, but not the one asked for
        ("33554432\n" + MiB64 + "\n", False),  # a lower limit above it: not the probe's
        ("FATAL: cannot use cgroups\n", False),
    ],
)
def test_the_limit_is_read_from_what_the_container_printed(output, applied):
    assert images.limit_applied(output.encode()) is applied


def run_probe_script(tmp_path, own_cgroup: str, limits: dict[str, str]) -> bytes:
    """`PROBE_SCRIPT` run by a real `sh`, with `/proc/self/cgroup` and `/sys/fs/cgroup` pointed at a
    tree made here (the paths are the only change)."""
    proc = tmp_path / "cgroup"
    proc.write_text("0::{}\n".format(own_cgroup))
    root = tmp_path / "sys-fs-cgroup"
    root.mkdir()
    for group, value in limits.items():
        directory = root / group.strip("/") if group != "/" else root
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "memory.max").write_text(value + "\n")
    script = images.PROBE_SCRIPT.replace("/proc/self/cgroup", str(proc)).replace(
        "/sys/fs/cgroup", str(root)
    )
    done = subprocess.run(["/bin/sh", "-c", script], capture_output=True, check=True)
    return done.stdout


def test_the_probe_script_walks_up_from_its_own_group(tmp_path):
    out = run_probe_script(
        tmp_path,
        "/user.slice/app.slice/probe.scope/inner",
        {"/user.slice": "max", "/user.slice/app.slice/probe.scope": MiB64},
    )
    assert images.limit_applied(out) is True


def test_the_probe_script_without_a_limit_proves_nothing(tmp_path):
    out = run_probe_script(tmp_path, "/user.slice/probe.scope", {"/user.slice/probe.scope": "max"})
    assert images.limit_applied(out) is False


def test_the_probe_script_fails_closed_when_its_own_group_is_not_visible(tmp_path):
    # `0::/` (a control group namespace) or a group missing from the tree: nothing to read, no
    # (the namespace root's memory.max, were there one, is never read)
    (tmp_path / "ns").mkdir()
    (tmp_path / "gone").mkdir()
    assert run_probe_script(tmp_path / "ns", "/", {"/": MiB64}) == b""
    assert run_probe_script(tmp_path / "gone", "/user.slice/gone.scope", {}) == b""


# ---- the job and doctor ------------------------------------------------------------------------------


def test_an_apptainer_launcher_gets_the_checked_runtime_dir(tmp_path, runtime_dir, bus):
    rig = Rig(tmp_path)
    try:
        item = claimed(claim_job(1))
        dirs = job.scratch.make_job_dirs(rig.config.root, item.id, item.lease_id)
        env = job.launch_environment(item, dirs, rig.config, rig.tuning, True)
        assert env["XDG_RUNTIME_DIR"] == str(runtime_dir)
        # the launcher derives the bus from it itself (`run.session_bus_address`): never handed one
        assert "DBUS_SESSION_BUS_ADDRESS" not in env
    finally:
        rig.close()


def test_doctor_names_the_missing_bus(runtime_dir):
    note = doctor.limits_failure_note()
    assert "DBUS_SESSION_BUS_ADDRESS is not set" in note
    assert note.startswith("the runtime could not apply --memory and --cpus")


def test_doctor_names_no_cause_when_the_bus_is_there(runtime_dir, bus):
    assert doctor.limits_failure_note() == "the runtime could not apply --memory and --cpus"


def test_doctor_names_an_unusable_runtime_dir(runtime_dir):
    runtime_dir.chmod(0o755)
    assert "XDG_RUNTIME_DIR is not a directory" in doctor.limits_failure_note()


def test_doctors_limits_line_says_why(tmp_path, runtime_dir):
    """The `limits` line of a real `doctor` run, with the stand-in runtime printing no limit."""
    rig = Rig(tmp_path, launcher=make_launcher(tmp_path / "launcher", "pass"))
    try:
        rig.sif_root.mkdir()
        rig.sif_root.chmod(0o700)
        rig.install("apptainer", FAKE_RUNTIME.format(python=sys.executable, record=RECORD))
        (rig.bin / "exec.memory_max").write_text("max\n")
        (rig.sif_root / SIF).write_bytes(b"sif")
        document = {
            "api_base": rig.server.base_url,
            "secret_file": str(rig.secret_file),
            "root": str(rig.root),
            "sif_root": str(rig.sif_root),
            "runtime": "apptainer",
            "slots": 2,
            "arch": "amd64",
            "max_scratch_gb": 1,
            "launcher_dir": str(rig.launcher),
            "availability": {"enabled": False},
            "verify_images": False,
        }
        write_private(rig.config_file, json.dumps(document))
        status, answers, text = diagnose(rig)
        assert answers["limits"] == "no"
        assert "DBUS_SESSION_BUS_ADDRESS is not set" in text
        assert status == 0
    finally:
        rig.close()


@pytest.mark.parametrize(
    ("status", "stdout", "stderr", "why"),
    [
        ("0", MiB64, None, None),
        (
            "255",
            "",
            "FATAL: exec /bin/sh failed: no such file or directory\n",
            images.PROBE_NO_SHELL,
        ),
        ("255", "", "FATAL: cannot use cgroups\n", images.PROBE_EXIT),
        ("255", "", "/bin/sh: 1: Syntax error: end of file unexpected\n", images.PROBE_EXIT),
        ("255", "", "running /bin/sh -c ...\nFATAL: cannot use cgroups\n", images.PROBE_EXIT),
        ("255", "", "/bin/sh: Not Found\n", images.PROBE_NO_SHELL),
        ("0", "", None, images.PROBE_NO_OUTPUT),
        ("0", "max\nmax", None, images.PROBE_NO_OUTPUT),
        ("0", "134217728", None, images.PROBE_NOT_LIMITED),
    ],
)
def test_each_probe_no_has_its_own_reason(runtime, runtime_dir, bus, status, stdout, stderr, why):
    (runtime.parent / "status").write_text(status)
    (runtime.parent / "memory_max").write_text(stdout)
    if stderr is not None:
        (runtime.parent / "stderr").write_text(stderr)
    tuning = Tuning(launch_path="/usr/bin:/bin")
    assert images.run_probe(str(runtime), "/x.sif", tuning, "/h") == why
    assert images.probe_limits(str(runtime), "/x.sif", tuning, "/h") is (why is None)


def test_a_runtime_that_cannot_start_is_not_run(tmp_path):
    tuning = Tuning(launch_path="/usr/bin:/bin")
    assert (
        images.run_probe(str(tmp_path / "absent"), "/x.sif", tuning, "/h") == images.PROBE_NOT_RUN
    )


# ---- the cached answer -------------------------------------------------------------------------------


@pytest.fixture
def limits_rig(tmp_path):
    rig = Rig(tmp_path)
    rig.install("apptainer", FAKE_RUNTIME.format(python=sys.executable, record=RECORD))
    yield rig
    rig.close()


def probes(rig) -> int:
    path = rig.bin / RECORD
    if not path.exists():
        return 0
    return sum(json.loads(line)["argv"][:1] == ["exec"] for line in path.read_text().splitlines())


def test_a_yes_does_not_outlive_the_bus_it_was_proven_with(limits_rig, runtime_dir):
    rig = limits_rig
    held = bind_socket(runtime_dir / "bus")
    limits = images.Limits(rig.config, rig.tuning, rig.log)
    try:
        assert limits.proven("/x.sif", "/h") is True
        assert limits.proven("/x.sif", "/h") is True
        assert probes(rig) == 1  # proven once while nothing changed
    finally:
        held.close()
    (runtime_dir / "bus").unlink()
    assert limits.proven("/x.sif", "/h") is False  # this launch: not proven, unenforced
    assert len(rig.events("limits_environment_changed")) == 1
    assert probes(rig) == 1
    held = bind_socket(runtime_dir / "bus")
    try:
        assert limits.proven("/x.sif", "/h") is True  # the next launch probes again
        assert probes(rig) == 2
    finally:
        held.close()


def test_a_no_is_probed_again_once_the_bus_appears(limits_rig, runtime_dir):
    rig = limits_rig
    limits = images.Limits(rig.config, rig.tuning, rig.log)
    (rig.bin / "exec.memory_max").write_text("max\n")  # no bus yet: the limit is not applied
    assert limits.proven("/x.sif", "/h") is False
    assert limits.proven("/x.sif", "/h") is False
    assert probes(rig) == 1  # a no in an unchanged environment is not probed again
    (rig.bin / "exec.memory_max").unlink()  # with the bus, the runtime applies it
    held = bind_socket(runtime_dir / "bus")
    try:
        assert limits.proven("/x.sif", "/h") is True  # this very launch probes again
        assert probes(rig) == 2
        assert rig.events("limits_environment_changed")[0]["was"] is False
    finally:
        held.close()


def test_a_failed_probe_is_logged_with_its_reason(limits_rig, runtime_dir, bus):
    rig = limits_rig
    (rig.bin / "exec.memory_max").write_text("max\n")
    assert images.Limits(rig.config, rig.tuning, rig.log).proven("/x.sif", "/h") is False
    [event] = rig.events("limits_probe_failed")
    assert event["reason"] == images.PROBE_NO_OUTPUT
    assert rig.events("limits_probed")[0]["enforced"] is False


def test_the_doctor_note_carries_the_probes_reason(runtime_dir, bus):
    note = doctor.limits_failure_note(images.PROBE_NO_SHELL)
    assert note == "the runtime could not apply --memory and --cpus (reason=no_shell)"


# ---- the launcher's copy of the rule -----------------------------------------------------------------


def _both(runtime_dir: Path) -> tuple[str | None, str | None]:
    runner = containers.session_bus_address(containers.user_runtime_dir())
    launcher = launch_run.session_bus_address(
        Env({b"XDG_RUNTIME_DIR": os.fsencode(str(runtime_dir))})
    )
    return runner, launcher


@pytest.mark.parametrize("kind", ["socket", "file", "symlink", "missing", "comma", "wide"])
def test_the_runner_and_the_launcher_derive_the_same_bus(monkeypatch, kind):
    prefix = "nmr,x" if kind == "comma" else "nmrxdg"
    path = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
    elsewhere = Path(tempfile.mkdtemp(prefix="nmrbus", dir="/tmp"))
    held = []
    try:
        path.chmod(0o755 if kind == "wide" else 0o700)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
        if kind in ("socket", "comma", "wide"):
            held.append(bind_socket(path / "bus"))
        elif kind == "file":
            (path / "bus").write_text("")
        elif kind == "symlink":
            held.append(bind_socket(elsewhere / "s"))
            (path / "bus").symlink_to(elsewhere / "s")
        runner, launcher = _both(path)
        assert runner == launcher
        assert (runner is not None) is (kind == "socket")
    finally:
        for item in held:
            item.close()
        shutil.rmtree(path, ignore_errors=True)
        shutil.rmtree(elsewhere, ignore_errors=True)
