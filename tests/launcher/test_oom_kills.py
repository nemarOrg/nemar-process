"""The second witness of an out-of-memory kill under a container engine: the kernel's own count.

An engine's ``State.OOMKilled`` is lost for some containers whose only process the kernel kills
(nemarOrg/nemar-process#168), so an exit status of 137 is also ``out_of_memory`` when the kernel's
``oom_kill`` count rose as the container ended. A file stands in for ``/proc/vmstat`` (the kernel is
outside this repository); the processes that end with status 137 are real. What a real engine and a
real kernel do is ``tests/e2e/test_docker_launch.py``.
"""

from __future__ import annotations

import functools
import shlex
import threading
import time

import fake_docker
import pytest
from nemar_launch import codes, run
from nemar_launch.provenance import Log

REFERENCE = "ghcr.io/example/runtime@sha256:" + "b" * 64
LIMITS = {
    "NEMAR_CPUS": "4",
    "NEMAR_MEMORY_MB": "2048",
    "NEMAR_RUNNER_LABEL": "rnr_0123456789abcdef01234567",
}
# the file's real shape: one "name value" line each, `oom_kill` among many
VMSTAT_TEXT = "nr_free_pages 1024\npgfault 77\noom_kill {}\nswap_ra 0\n"


def write_count(path, count) -> None:
    path.write_text(VMSTAT_TEXT.format(count))


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def vmstat(tmp_path):
    path = tmp_path / "vmstat"
    write_count(path, 3)
    return path


def kills_of(path, clock=None) -> run.KernelOomKills:
    read = functools.partial(run.kernel_oom_kills, str(path))
    return run.KernelOomKills(read) if clock is None else run.KernelOomKills(read, clock)


# ---- reading the count ---------------------------------------------------------------------------


def test_the_count_is_the_oom_kill_line(vmstat):
    assert run.kernel_oom_kills(str(vmstat)) == 3


def test_the_default_file_is_the_modules_constant(vmstat, monkeypatch):
    monkeypatch.setattr(run, "VMSTAT", str(vmstat))
    assert run.kernel_oom_kills() == 3


@pytest.mark.parametrize(
    "text",
    [
        "",
        "nr_free_pages 1024\n",  # a kernel before 4.13 has no such line
        "oom_kill many\n",
        "oom_kill -1\n",
        "oom_kill\n",
        "oom_kill_count 9\n",  # another name that only starts the same
        "oom_kill \xff\n",
    ],
)
def test_a_file_without_a_usable_count_is_no_count(tmp_path, text):
    path = tmp_path / "vmstat"
    path.write_bytes(text.encode("latin-1"))
    assert run.kernel_oom_kills(str(path)) is None


def test_a_missing_file_is_no_count(tmp_path):
    assert run.kernel_oom_kills(str(tmp_path / "absent")) is None


# ---- the window ----------------------------------------------------------------------------------


def test_a_rise_since_the_first_reading_of_a_short_run_counts(vmstat):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    kills.sample()
    clock.now += 0.3
    assert kills.rose() is False
    write_count(vmstat, 4)
    assert kills.rose() is True


def test_a_rise_before_the_window_does_not_count(vmstat):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    kills.sample()
    clock.now += 100
    write_count(vmstat, 4)  # somebody else's kill, long before the container ended
    kills.sample()
    for _ in range(11):
        clock.now += 1
        kills.sample()
    assert kills.rose() is False


def test_a_rise_inside_the_window_of_a_long_run_counts(vmstat):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    for _ in range(3600):
        kills.sample()
        clock.now += 1
    write_count(vmstat, 4)
    clock.now += run.OOM_WINDOW_SECONDS - 2
    assert kills.rose() is True


def test_the_window_is_never_shorter_than_it_says(vmstat):
    # the baseline is the newest reading at least the window old, never a younger one
    clock = Clock()
    kills = kills_of(vmstat, clock)
    kills.sample()
    clock.now += run.OOM_WINDOW_SECONDS - 0.5
    write_count(vmstat, 4)
    kills.sample()
    clock.now += 0.6
    kills.sample()
    assert kills.rose() is True


def test_the_window_and_the_spacing_are_the_documented_ones():
    # docs/launcher.md states both, and the window is the measured delay with its margin
    assert run.OOM_WINDOW_SECONDS == 3.0
    assert run.OOM_SAMPLE_SECONDS == 1.0


@pytest.mark.parametrize(
    ("after_the_rise_was_read", "counts"),
    [
        (run.OOM_WINDOW_SECONDS - 0.5, True),  # just inside
        (
            run.OOM_WINDOW_SECONDS,
            False,
        ),  # the boundary: a reading exactly the window old is the baseline
        (run.OOM_WINDOW_SECONDS + 0.5, False),  # just outside
    ],
)
def test_the_boundary_of_the_window(vmstat, after_the_rise_was_read, counts):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    kills.sample()  # at t, before the rise
    clock.now += 1
    write_count(vmstat, 4)
    kills.sample()  # at t + 1, the rise is in this reading
    clock.now += after_the_rise_was_read
    assert kills.rose() is counts
    assert kills.blind is None


def test_a_rise_at_the_end_of_a_pause_in_the_readings_counts(vmstat):
    # no reading for longer than the window: the baseline is the last reading, not an older one
    clock = Clock()
    kills = kills_of(vmstat, clock)
    for _ in range(20):
        kills.sample()
        clock.now += 1
    kills.sample()
    clock.now += run.OOM_WINDOW_SECONDS + 0.5
    write_count(vmstat, 4)
    assert kills.rose() is True
    assert kills.blind is None


def test_a_rise_before_a_pause_in_the_readings_does_not_count(vmstat):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    for _ in range(20):
        kills.sample()
        clock.now += 1
    write_count(vmstat, 4)  # read by the last reading, one window before the end
    kills.sample()
    clock.now += run.OOM_WINDOW_SECONDS
    assert kills.rose() is False
    assert kills.blind is None


def test_a_baseline_twice_the_window_old_is_still_one(vmstat):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    kills.sample()
    clock.now += 2 * run.OOM_WINDOW_SECONDS  # the launcher read nothing all that time
    write_count(vmstat, 4)
    kills.sample()
    assert kills.rose() is True
    assert kills.blind is None


def test_a_baseline_older_than_twice_the_window_is_none(vmstat):
    # a stalled launcher: the newest reading a window old is far older, and would widen the window
    clock = Clock()
    kills = kills_of(vmstat, clock)
    kills.sample()
    clock.now += 2 * run.OOM_WINDOW_SECONDS + 0.5
    write_count(vmstat, 4)
    kills.sample()
    assert kills.rose() is False
    assert kills.blind == run.KernelOomKills.COUNT_STALE


def test_readings_are_kept_a_second_apart_and_only_as_far_back_as_the_window(vmstat):
    clock = Clock()
    kills = kills_of(vmstat, clock)
    for _ in range(10000):
        kills.sample()
        clock.now += 0.2
    assert len(kills._readings) <= run.OOM_WINDOW_SECONDS / run.OOM_SAMPLE_SECONDS + 2


def test_no_reading_is_no_rise(tmp_path):
    kills = kills_of(tmp_path / "absent")
    kills.sample()
    assert kills.rose() is False
    assert kills.blind == run.KernelOomKills.COUNT_UNREAD


def test_a_count_that_can_no_longer_be_read_is_no_rise(vmstat):
    kills = kills_of(vmstat)
    kills.sample()
    vmstat.unlink()
    assert kills.rose() is False
    assert kills.blind == run.KernelOomKills.COUNT_UNREAD


def test_a_count_first_readable_at_the_end_is_no_rise(tmp_path):
    path = tmp_path / "vmstat"
    kills = kills_of(path)
    kills.sample()
    write_count(path, 4)
    assert kills.rose() is False
    assert kills.blind == run.KernelOomKills.COUNT_UNREAD


def test_a_count_read_again_is_no_longer_blind(vmstat):
    kills = kills_of(vmstat)
    kills.sample()
    vmstat.unlink()
    assert kills.rose() is False
    write_count(vmstat, 4)
    assert kills.rose() is True
    assert kills.blind is None


# ---- how a container's end is classified, each combination of the two witnesses -------------------

KILLED = "kill -9 $$"


def bump_then(path, count, then) -> str:
    return "printf 'oom_kill {}\\n' > {}; {}".format(count, shlex.quote(str(path)), then)


def ended(tmp_path, script, oom_check, kills, terminator=None, env=None):
    log = Log(str(tmp_path / "launcher.log"))
    try:
        outcome = run.run_container(
            ["/bin/sh", "-c", script],
            codes.Env({} if env is None else env),
            str(tmp_path),
            run.Terminator() if terminator is None else terminator,
            log,
            oom_check=oom_check,
            kernel_kills=kills,
        )
    finally:
        log.close()
    return outcome, (tmp_path / "launcher.log").read_text(encoding="utf-8")


def kind(outcome) -> tuple:
    return outcome.entry_exit_code, outcome.failure.code, outcome.failure.detail


OOM = (137, "out_of_memory", None)
ENTRY_FAILED = (137, "runtime_error", "entry_failed")
SECOND_WITNESS = "the engine reported no out-of-memory kill; the kernel counted one"
UNREAD = "the kernel's count of out-of-memory kills could not be read"
STALE = "the kernel's count of out-of-memory kills was not read for too long"


def test_the_engine_says_so_and_the_count_did_not_move(tmp_path, vmstat):
    outcome, log = ended(tmp_path, KILLED, lambda: True, kills_of(vmstat))
    assert kind(outcome) == OOM
    assert SECOND_WITNESS not in log


def test_the_engine_says_so_and_the_count_rose(tmp_path, vmstat):
    outcome, log = ended(tmp_path, bump_then(vmstat, 4, KILLED), lambda: True, kills_of(vmstat))
    assert kind(outcome) == OOM
    assert SECOND_WITNESS not in log


def test_the_engine_lost_the_kill_and_the_count_rose(tmp_path, vmstat):
    outcome, log = ended(tmp_path, bump_then(vmstat, 4, KILLED), lambda: False, kills_of(vmstat))
    assert kind(outcome) == OOM
    assert SECOND_WITNESS in log


def test_neither_says_so(tmp_path, vmstat):
    outcome, log = ended(tmp_path, KILLED, lambda: False, kills_of(vmstat))
    assert kind(outcome) == ENTRY_FAILED
    assert SECOND_WITNESS not in log
    assert UNREAD not in log


def test_the_engine_says_no_and_there_is_no_count_to_read(tmp_path):
    # the run is long enough for several readings to fail: the log says so once, not once for each
    script = "sleep 2.5; " + KILLED
    outcome, log = ended(tmp_path, script, lambda: False, kills_of(tmp_path / "absent"))
    assert kind(outcome) == ENTRY_FAILED
    assert log.count(UNREAD) == 1
    assert "WARN" in next(line for line in log.splitlines() if UNREAD in line)
    assert "so a lost engine flag cannot be detected on this host" in log


def test_the_engine_says_so_and_there_is_no_count_to_read(tmp_path):
    outcome, log = ended(tmp_path, KILLED, lambda: True, kills_of(tmp_path / "absent"))
    assert kind(outcome) == OOM
    assert UNREAD not in log


@pytest.mark.parametrize("status", [0, 1, 143])
def test_another_exit_status_with_no_count_to_read_says_nothing_of_it(tmp_path, status):
    kills = kills_of(tmp_path / "absent")
    outcome, log = ended(tmp_path, "exit {}".format(status), lambda: False, kills)
    assert outcome.entry_exit_code == status
    assert UNREAD not in log


def test_the_engine_says_no_and_the_readings_stopped_long_before_the_end(tmp_path, vmstat):
    # no real time in it: each look at this clock is over two windows after the last, so whatever
    # readings the run takes, and however many, the newest is too old when the container has ended
    clock = Clock()

    def stalled() -> float:
        clock.now += 2 * run.OOM_WINDOW_SECONDS + 0.5
        return clock.now

    script = bump_then(vmstat, 4, KILLED)
    outcome, log = ended(tmp_path, script, lambda: False, kills_of(vmstat, stalled))
    assert kind(outcome) == ENTRY_FAILED
    assert log.count(STALE) == 1
    assert SECOND_WITNESS not in log


def test_the_engine_says_no_and_nothing_counts_kills(tmp_path):
    outcome, log = ended(tmp_path, KILLED, lambda: False, None)
    assert kind(outcome) == ENTRY_FAILED
    assert UNREAD not in log


def test_an_entry_that_exits_137_itself_while_the_count_is_flat_is_an_entry_failure(
    tmp_path, vmstat
):
    outcome, _ = ended(tmp_path, "exit 137", lambda: False, kills_of(vmstat))
    assert kind(outcome) == ENTRY_FAILED


def test_a_rise_before_the_container_started_does_not_count(tmp_path, vmstat):
    kills = kills_of(vmstat)
    write_count(vmstat, 9)  # before run_container takes its first reading
    outcome, _ = ended(tmp_path, KILLED, lambda: False, kills)
    assert kind(outcome) == ENTRY_FAILED


def test_a_long_run_is_read_while_it_runs_so_an_old_rise_does_not_count(
    tmp_path, vmstat, monkeypatch
):
    # the window and the spacing shortened, the code the same: the rise is 1.5 s before the end
    monkeypatch.setattr(run, "OOM_WINDOW_SECONDS", 0.5)
    monkeypatch.setattr(run, "OOM_SAMPLE_SECONDS", 0.1)
    script = bump_then(vmstat, 4, "sleep 1.5; " + KILLED)
    outcome, _ = ended(tmp_path, script, lambda: False, kills_of(vmstat))
    assert kind(outcome) == ENTRY_FAILED


@pytest.mark.parametrize("status", [1, 3, 139, 255])
def test_a_rise_never_makes_another_exit_status_out_of_memory(tmp_path, vmstat, status):
    asked = []
    outcome, log = ended(
        tmp_path,
        bump_then(vmstat, 4, "exit {}".format(status)),
        lambda: asked.append(1) or False,
        kills_of(vmstat),
    )
    assert kind(outcome) == (status, "runtime_error", "entry_failed")
    assert asked == []
    assert SECOND_WITNESS not in log


def test_a_clean_exit_is_clean_though_the_count_rose(tmp_path, vmstat):
    outcome, _ = ended(tmp_path, bump_then(vmstat, 4, "exit 0"), lambda: False, kills_of(vmstat))
    assert outcome == run.Outcome(0, None)


def test_without_an_engine_a_137_is_out_of_memory_as_it_was(tmp_path):
    outcome, _ = ended(tmp_path, KILLED, None, None)
    assert kind(outcome) == OOM


# ---- the launcher's own kill is never the kernel's, whatever the count did -------------------------


def deaf_to_sigterm(vmstat, ready) -> str:
    """A script that ignores SIGTERM, raises the count, says it is ready, and stays."""
    then = ": > {}; sleep 60 & wait".format(shlex.quote(str(ready)))
    return "trap '' TERM; " + bump_then(vmstat, 4, then)


def test_a_container_the_launcher_killed_after_a_cancel_is_terminated_though_the_count_rose(
    tmp_path, vmstat, monkeypatch
):
    monkeypatch.setattr(run, "TERM_GRACE_SECONDS", 0.5)
    ready = tmp_path / "ready"
    terminator = run.Terminator()

    def cancel() -> None:
        deadline = time.time() + 30
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.02)
        terminator.terminate(time.time())

    signaler = threading.Thread(target=cancel)
    signaler.start()
    try:
        outcome, log = ended(
            tmp_path, deaf_to_sigterm(vmstat, ready), lambda: False, kills_of(vmstat), terminator
        )
    finally:
        signaler.join()
    assert ready.exists()
    assert run.kernel_oom_kills(str(vmstat)) == 4
    assert "killing it" in log
    assert kind(outcome) == (137, "runtime_error", "terminated")
    assert SECOND_WITNESS not in log


def test_a_container_the_launcher_killed_at_the_deadline_is_time_limit_though_the_count_rose(
    tmp_path, vmstat, monkeypatch
):
    monkeypatch.setattr(run, "TERM_GRACE_SECONDS", 0.5)
    ready = tmp_path / "ready"
    env = {b"NEMAR_JOB_END_TIME": str(int(time.time()) + 2).encode()}
    outcome, log = ended(
        tmp_path, deaf_to_sigterm(vmstat, ready), lambda: False, kills_of(vmstat), env=env
    )
    assert ready.exists()
    assert run.kernel_oom_kills(str(vmstat)) == 4
    assert "deadline reached" in log
    assert "killing it" in log
    assert kind(outcome) == (137, "time_limit", None)
    assert SECOND_WITNESS not in log


# ---- the launcher asks the kernel when it runs an engine, and only then ---------------------------


def launched(rig, vmstat, monkeypatch, name, script):
    monkeypatch.setattr(run, "VMSTAT", str(vmstat))
    record = rig.tmp / (name + "-record.jsonl")
    fake_docker.install(str(rig.bin_dir), str(record), name, (REFERENCE,))
    environment = {"NEMAR_CONTAINER_RUNTIME": name, **LIMITS}
    return rig.launch(rig.script_spec(script + "\n"), **environment)


def test_a_launch_whose_engine_lost_the_kill_is_out_of_memory(rig, vmstat, monkeypatch):
    launch = launched(rig, vmstat, monkeypatch, "docker", bump_then(vmstat, 4, KILLED))
    assert launch.exit == 14
    assert launch.result["failure_code"] == "out_of_memory"
    assert launch.result["entry_exit_code"] == 137
    assert SECOND_WITNESS in launch.log


def test_a_launch_killed_with_a_flat_count_and_no_word_from_the_engine_is_an_entry_failure(
    rig, vmstat, monkeypatch
):
    launch = launched(rig, vmstat, monkeypatch, "docker", KILLED)
    assert launch.exit == 13
    assert launch.result["detail"] == "entry_failed"
    assert launch.result["entry_exit_code"] == 137
