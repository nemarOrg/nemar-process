"""Supervision of the launcher's process group: the deadline, a cancel, a lost lease, the memory
watchdog, the heartbeat's phases, and usage, each on a real child process."""

from __future__ import annotations

import json
import threading
import time

import pytest
from nemar_runner import job, usage
from runner_support import (
    SIF,
    Rig,
    alive,
    claim_job,
    claimed,
    held_stand_in,
    job_dir,
    make_launcher,
    retune,
    sigterm_held,
    wait_for,
    written_pid,
)


def build(tmp_path, body, **rig_args):
    rig = Rig(tmp_path, launcher=make_launcher(tmp_path / "launcher", body), **rig_args)
    rig.sif_root.mkdir()
    (rig.sif_root / SIF).write_bytes(b"sif")
    return rig


def runner_for(rig, raw, agent, claimed_at=None):
    item = claimed(raw, claimed_at)
    return job.JobRunner(
        item, rig.config, rig.tuning, agent.api, rig.log, agent.locks, agent.limits, agent.stop
    )


def stamp(line):
    """Seconds since the epoch of a log line's timestamp."""
    import datetime

    return datetime.datetime.fromisoformat(line["ts"].replace("Z", "+00:00")).timestamp()


# ---- the deadline --------------------------------------------------------------------------------------


def test_a_job_past_its_end_time_gets_sigterm_then_sigkill_when_it_ignores_it(tmp_path):
    pid_path = tmp_path / "pid"
    rig = build(
        tmp_path,
        held_stand_in(pid_path, then="signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"),
    )
    try:
        rig.tuning = retune(rig.tuning, kill_grace_seconds=5.0)
        agent = rig.agent()
        started = time.time()
        # claimed 59 s ago for a one minute job: the end time is a second away, the grace is zero
        runner = runner_for(rig, claim_job(1, minutes=1), agent, claimed_at=started - 59.0)
        with sigterm_held():
            state = runner.run()
        agent.release()
        assert state == "finished"
        [done] = rig.routes.bodies("complete")
        assert not alive(written_pid(pid_path, done["exit_number"]))
        assert done["exit_number"] == 137  # SIGKILL, after the term was ignored for the kill grace
        term, kill = rig.events("terminating")[0], rig.events("killing")[0]
        assert stamp(kill) - stamp(term) >= rig.tuning.kill_grace_seconds - 0.05
        assert time.time() - started < rig.tuning.kill_grace_seconds + 7
        reasons = [line["reason"] for line in rig.events("terminating")]
        assert reasons == ["deadline"]
        assert rig.events("killing")[0]["reason"] == "deadline"
        assert not (job_dir(rig, 1)).exists()
    finally:
        rig.close()


def test_a_job_terminated_at_its_deadline_keeps_the_launchers_time_limit(tmp_path):
    rig = build(
        tmp_path,
        "def stop(*_):\n"
        "    write_result('time_limit', None, 15)\n"
        "    sys.exit(15)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "time.sleep(600)\n",
    )
    try:
        rig.tuning = retune(rig.tuning, deadline_grace_seconds=1.5)
        agent = rig.agent()
        started = time.time()
        runner = runner_for(rig, claim_job(1, minutes=1), agent, claimed_at=started - 59.0)
        runner.run()
        agent.release()
        # the end time is at most a second away and at least now; the term waits for the grace after it
        assert stamp(rig.events("terminating")[0]) - started >= 1.5 - 0.05
        [done] = rig.routes.bodies("complete")
        assert (done["exit_number"], done["launcher_failure_code"], done["launcher_detail"]) == (
            15,
            "time_limit",
            None,
        )
    finally:
        rig.close()


def test_a_job_inside_its_time_is_not_touched(tmp_path):
    rig = build(tmp_path, "time.sleep(0.8)\nwrite_result()\n")
    try:
        agent = rig.agent()
        runner = runner_for(rig, claim_job(1, minutes=5), agent)
        runner.run()
        agent.release()
        assert rig.events("terminating") == []
        assert rig.routes.bodies("complete")[0]["exit_number"] == 0
    finally:
        rig.close()


def test_a_launcher_terminated_by_its_own_signal_keeps_its_detail(tmp_path):
    rig = build(
        tmp_path,
        "def stop(*_):\n"
        "    write_result('runtime_error', 'terminated', 13)\n"
        "    sys.exit(13)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "os.kill(os.getpid(), signal.SIGTERM)\n",
    )
    try:
        agent = rig.agent()
        try:
            runner_for(rig, claim_job(1), agent).run()
        finally:
            agent.release()
        assert rig.events("terminating") == []
        [done] = rig.routes.bodies("complete")
        assert (done["exit_number"], done["launcher_failure_code"], done["launcher_detail"]) == (
            13,
            "runtime_error",
            "terminated",
        )
    finally:
        rig.close()


# ---- a cancel, a lost lease, a stop -----------------------------------------------------------------------


def test_a_cancel_from_the_heartbeat_terminates_the_group_and_the_job_is_completed(tmp_path):
    pid_path = tmp_path / "pid"
    rig = build(tmp_path, held_stand_in(pid_path, child=True))
    try:
        rig.tuning = retune(rig.tuning, kill_grace_seconds=10.0)
        rig.routes.on_heartbeat = lambda body_, n: (
            {"lease_expires_at": "2030-01-01T00:00:00Z", "cancel": n >= 3}
        )
        agent = rig.agent()
        runner = runner_for(rig, claim_job(1), agent)
        with sigterm_held():
            state = runner.run()
        agent.release()
        assert state == "finished"
        [done] = rig.routes.bodies("complete")
        pid = written_pid(pid_path, done["exit_number"])
        assert rig.events("terminating")[0]["reason"] == "cancelled"
        assert done["exit_number"] == 143
        wait_for(lambda: not alive(pid), 5, "the grandchild to be gone")
        assert not (job_dir(rig, 1)).exists()
        assert done["scratch_discarded"] is True
    finally:
        rig.close()


def test_a_lost_lease_stops_the_job_and_nothing_is_completed(tmp_path):
    pid_path = tmp_path / "pid"
    rig = build(tmp_path, held_stand_in(pid_path))
    try:
        from server import Response

        rig.tuning = retune(rig.tuning, kill_grace_seconds=10.0)
        rig.routes.on_heartbeat = lambda body_, n: (
            Response.json_body(409, {"error": "lease_lost"}) if n >= 2 else None
        )
        agent = rig.agent()
        runner = runner_for(rig, claim_job(1), agent)
        with sigterm_held():
            state = runner.run()
        agent.release()
        assert state is None
        assert rig.events("terminating")[0]["reason"] == "lease_lost"
        assert rig.routes.count("complete") == 0
        assert not alive(written_pid(pid_path))
        assert not (job_dir(rig, 1)).exists()
        assert rig.events("scratch_discarded")
    finally:
        rig.close()


def test_a_revoked_runner_is_treated_like_a_lost_lease(tmp_path):
    rig = build(tmp_path, "time.sleep(600)\n")
    try:
        from server import Response

        rig.routes.on_heartbeat = lambda body_, n: (
            Response.json_body(401, {"error": "runner_unknown"}) if n >= 2 else None
        )
        agent = rig.agent()
        state = runner_for(rig, claim_job(1), agent).run()
        agent.release()
        assert state is None
        assert rig.routes.count("complete") == 0
    finally:
        rig.close()


def test_stopping_the_runner_terminates_the_job_and_completes_it(tmp_path):
    ready = tmp_path / "ready"
    rig = build(
        tmp_path,
        "def stop(*_):\n"
        "    write_result('runtime_error', 'terminated', 13)\n"
        "    sys.exit(13)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(600)\n",
    )
    try:
        rig.routes.claims.append({"jobs": [claim_job(1)], "min_runner_version": "0.1.0"})
        agent = rig.agent()
        thread = threading.Thread(target=agent.run_forever)
        thread.start()
        wait_for(ready.exists, 10, "the launcher to install its SIGTERM handler")
        agent.stop.set()
        thread.join(15)
        assert not thread.is_alive()
        agent.release()
        assert rig.events("terminating")[0]["reason"] == "runner_stopping"
        [done] = rig.routes.bodies("complete")
        assert (done["exit_number"], done["launcher_failure_code"], done["launcher_detail"]) == (
            13,
            "runtime_error",
            "runner_stopping",
        )
        [exited] = rig.events("job_exited")
        assert exited["launcher_exit"] == 13
        assert exited["launcher_code"] == "runtime_error"
        assert not (job_dir(rig, 1)).exists()
    finally:
        rig.close()


def stop_when_ready(tmp_path, body, grace=10.0):
    """The completion and the `job_exited` line of a job whose runner stops once ``body`` is ready."""
    ready = tmp_path / "ready"
    rig = build(tmp_path, body + f"open({str(ready)!r}, 'w').close()\ntime.sleep(600)\n")
    try:
        rig.tuning = retune(rig.tuning, kill_grace_seconds=grace)
        rig.routes.claims.append({"jobs": [claim_job(1)], "min_runner_version": "0.1.0"})
        agent = rig.agent()
        thread = threading.Thread(target=agent.run_forever)
        thread.start()
        wait_for(ready.exists, 10, "the launcher to be ready")
        agent.stop.set()
        thread.join(grace + 15)
        assert not thread.is_alive()
        agent.release()
        [done] = rig.routes.bodies("complete")
        [exited] = rig.events("job_exited")
        assert exited["stopped_for"] == "runner_stopping"
        return (
            done["exit_number"],
            done["launcher_failure_code"],
            done["launcher_detail"],
        ), exited
    finally:
        rig.close()


def test_a_success_written_before_an_upload_that_was_killed_is_not_reported_as_success(tmp_path):
    done, exited = stop_when_ready(
        tmp_path, "signal.signal(signal.SIGTERM, signal.SIG_IGN)\nwrite_result()\n", grace=0.6
    )
    assert exited["launcher_exit"] == 137
    assert done == (13, "runtime_error", "runner_stopping")


@pytest.mark.parametrize(
    ("code", "detail", "number"),
    [
        ("time_limit", None, 15),
        ("entry_not_found", None, 12),
        ("runtime_error", "entry_failed", 13),
    ],
)
@pytest.mark.parametrize("killed", [False, True])
def test_a_failure_recorded_before_the_runner_stops_is_kept(tmp_path, code, detail, number, killed):
    handler = "signal.SIG_IGN" if killed else f"lambda *_: sys.exit({number})"
    done, exited = stop_when_ready(
        tmp_path,
        f"signal.signal(signal.SIGTERM, {handler})\nwrite_result({code!r}, {detail!r}, {number})\n",
        grace=0.6 if killed else 10.0,
    )
    assert exited["launcher_exit"] == (137 if killed else number)
    assert done == (number, code, detail)


def test_a_success_whose_upload_ends_during_the_grace_is_a_success(tmp_path):
    done, exited = stop_when_ready(
        tmp_path, "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\nwrite_result()\n"
    )
    assert exited["launcher_exit"] == 0
    assert done == (0, None, None)


def test_a_termination_recorded_just_before_the_runner_stops_is_the_runners_stop(tmp_path):
    # a host shutting down may signal the launcher and the runner at once
    done, exited = stop_when_ready(
        tmp_path,
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(13))\n"
        "write_result('runtime_error', 'terminated', 13)\n",
    )
    assert exited["launcher_exit"] == 13
    assert done == (13, "runtime_error", "runner_stopping")


def test_a_time_limit_the_stop_signal_caused_is_the_runners_stop(tmp_path):
    # near its end time the launcher records any SIGTERM as `time_limit`
    done, exited = stop_when_ready(
        tmp_path,
        "def stop(*_):\n"
        "    write_result('time_limit', None, 15)\n"
        "    sys.exit(15)\n"
        "signal.signal(signal.SIGTERM, stop)\n",
    )
    assert exited["launcher_code"] == "time_limit"
    assert done == (13, "runtime_error", "runner_stopping")


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({"failure_code": None, "detail": None, "exit_number": 0}, (None, None, True)),
        ({"failure_code": None, "detail": None, "exit_number": 13}, (None, None, False)),
        ({"failure_code": None, "detail": None, "exit_number": False}, (None, None, False)),
        ({"failure_code": None, "detail": None}, (None, None, False)),
        ({"exit_number": 0}, (None, None, False)),
        (
            {"failure_code": "runtime_error", "detail": "terminated", "exit_number": 13},
            ("runtime_error", "terminated", False),
        ),
    ],
)
def test_only_a_complete_success_document_is_a_success(tmp_path, document, expected):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(document))
    assert job.read_result(str(path)) == expected


# ---- the heartbeat ------------------------------------------------------------------------------------------


def test_the_heartbeat_says_started_then_uploading_as_soon_as_the_result_exists(tmp_path):
    body = "time.sleep(0.5)\nwrite_result()\ntime.sleep(1.5)\n"
    rig = build(tmp_path, body)
    try:
        # an interval far longer than the job: only the wake-up can send `uploading` in time
        rig.tuning = retune(rig.tuning, heartbeat_seconds=30.0)
        agent = rig.agent()
        runner_for(rig, claim_job(1), agent).run()
        agent.release()
        phases = [b["phase"] for b in rig.routes.bodies("heartbeat")]
        assert phases[0] == "started"
        assert "uploading" in phases
        assert phases.index("uploading") > 0
        assert phases[-1] == "uploading"
    finally:
        rig.close()


def test_the_heartbeat_repeats_at_its_interval_while_the_job_runs(tmp_path):
    rig = build(tmp_path, "time.sleep(1.3)\nwrite_result()\n")
    try:
        agent = rig.agent()
        runner_for(rig, claim_job(1), agent).run()
        agent.release()
        started = [b for b in rig.routes.bodies("heartbeat") if b["phase"] == "started"]
        assert len(started) >= 4  # 1.3 s at 0.2 s
    finally:
        rig.close()


def test_a_failed_heartbeat_is_retried_and_the_job_goes_on(tmp_path):
    from server import Response

    rig = build(tmp_path, "time.sleep(1.0)\nwrite_result()\n")
    try:
        rig.routes.on_heartbeat = lambda body_, n: (
            Response.json_body(503, {"error": "overloaded"}) if n <= 2 else None
        )
        agent = rig.agent()
        state = runner_for(rig, claim_job(1), agent).run()
        agent.release()
        assert state == "finished"
        assert rig.events("heartbeat_failed")
        assert rig.routes.bodies("complete")[0]["exit_number"] == 0
    finally:
        rig.close()


# ---- the memory watchdog ----------------------------------------------------------------------------------------


GREEDY = (
    "block = bytearray(160 * 1024 * 1024)\n"
    "for i in range(0, len(block), 4096): block[i] = 1\n"
    "time.sleep(600)\n"
)


def test_the_watchdog_terminates_a_job_whose_tree_passes_memory_mb(tmp_path):
    rig = build(tmp_path, GREEDY)
    try:
        agent = rig.agent()
        runner = runner_for(rig, claim_job(1, memory_mb=64), agent)
        started = time.time()
        runner.run()
        agent.release()
        assert time.time() - started < 15
        assert rig.events("terminating")[0]["reason"] == "memory"
        [done] = rig.routes.bodies("complete")
        assert done["exit_number"] == 143
        assert done["usage"]["max_rss_mb"] >= 100
    finally:
        rig.close()


def test_the_watchdog_counts_a_grandchilds_memory_too(tmp_path):
    body = (
        "import subprocess\n"
        "subprocess.Popen([sys.executable, '-c', "
        "'b = bytearray(160 * 1024 * 1024)\\nfor i in range(0, len(b), 4096): b[i] = 1\\n"
        "import time; time.sleep(600)'])\n"
        "time.sleep(600)\n"
    )
    rig = build(tmp_path, body)
    try:
        agent = rig.agent()
        runner_for(rig, claim_job(1, memory_mb=64), agent).run()
        agent.release()
        assert rig.events("terminating")[0]["reason"] == "memory"
    finally:
        rig.close()


def test_a_job_under_its_memory_is_left_alone(tmp_path):
    body = "block = bytearray(40 * 1024 * 1024)\nfor i in range(0, len(block), 4096): block[i] = 1\ntime.sleep(1.2)\nwrite_result()\n"
    rig = build(tmp_path, body)
    try:
        agent = rig.agent()
        runner_for(rig, claim_job(1, memory_mb=1024), agent).run()
        agent.release()
        assert rig.events("terminating") == []
        assert rig.routes.bodies("complete")[0]["exit_number"] == 0
    finally:
        rig.close()


def test_a_job_with_no_memory_size_has_no_watchdog(tmp_path):
    rig = build(tmp_path, GREEDY.replace("time.sleep(600)", "time.sleep(1.2)\nwrite_result()"))
    try:
        agent = rig.agent()
        runner_for(rig, claim_job(1, memory_mb=None), agent).run()
        agent.release()
        assert rig.events("terminating") == []
    finally:
        rig.close()


def test_with_enforced_limits_the_watchdog_stands_down(tmp_path):
    """When the probe proved limits, the container runtime enforces memory: the runner's watchdog does not
    also act. A runtime stand-in answers the probe; the job would be over its size otherwise."""
    rig = build(tmp_path, GREEDY.replace("time.sleep(600)", "time.sleep(1.2)\nwrite_result()"))
    try:
        # the probe passes only when the container reports the 64 MiB limit it asked for applied
        rig.install("apptainer", "#!/bin/sh\necho 67108864\nexit 0\n")
        agent = rig.agent()
        runner_for(rig, claim_job(1, memory_mb=64), agent).run()
        agent.release()
        assert rig.events("job_started")[0]["enforce_limits"] is True
        assert rig.events("terminating") == []
    finally:
        rig.close()


# ---- usage -----------------------------------------------------------------------------------------------------------


def test_usage_is_what_the_kernel_measured_for_the_child(tmp_path):
    body = (
        "block = bytearray(120 * 1024 * 1024)\n"
        "for i in range(0, len(block), 4096): block[i] = 1\n"
        "end = time.time() + 1.2\n"
        "while time.time() < end: pass\n"
        "write_result()\n"
    )
    rig = build(tmp_path, body)
    try:
        agent = rig.agent()
        runner_for(rig, claim_job(1, memory_mb=None), agent).run()
        agent.release()
        [done] = rig.routes.bodies("complete")
        assert done["usage"]["max_rss_mb"] >= 100
        assert done["usage"]["wall_seconds"] >= 1
        assert done["usage"]["cpu_seconds"] >= 1  # it spun for 1.2 s
        assert done["usage_partial"] is False
    finally:
        rig.close()


def test_exit_numbers_follow_the_shell():
    import os
    import signal

    assert usage.exit_number(0) == 0
    assert usage.exit_number(13 << 8) == 13
    assert usage.exit_number(signal.SIGKILL) == 137
    assert usage.exit_number(signal.SIGTERM) == 143
    assert os.WIFSIGNALED(signal.SIGTERM)


def test_ru_maxrss_is_rounded_up_to_whole_megabytes():
    import sys
    from types import SimpleNamespace
    from typing import Any, cast

    unit = 1024 * 1024 if sys.platform == "darwin" else 1024
    fields = SimpleNamespace(ru_utime=0.4, ru_stime=0.4, ru_maxrss=unit * 5 + 1)
    measured = usage.measure(
        1.4, cast(Any, fields)
    )  # only the three fields `wait4` returns are read
    assert measured == usage.Usage(1, 1, 6)
