"""The end of the entry's standard error reaches ``launcher.log`` (nemarOrg/nemar-process#132).

A recipe that refuses its input says why on standard error and exits non-zero; the launcher keeps a
bounded, sanitized tail of it in its own log, which a runner and Tapis both upload with the job's
records. ``result.json`` keeps nemar-cli's closed shape. The entry here is a real shell script run by
the real launcher through the stand-in runtime (and the real one where there is one), so the pipe,
the copy thread, the bounds and the redaction are the launcher's own code.
"""

from __future__ import annotations

import re
import sys
import time

import pytest
from callbacks import PRESIGN_SIGNATURE
from harness import TOKEN
from nemar_launch import entry_tail

FORBIDDEN = [TOKEN, TOKEN[:16], PRESIGN_SIGNATURE, "X-Amz", "job_token", "NEMAR_LAUNCH_SPEC"]


def assert_clean(text: str) -> None:
    """``test_secrets``'s rule: no token or stretch of it, no signature, no URL with a query."""
    for needle in FORBIDDEN:
        assert needle.lower() not in text.lower(), needle
    assert not re.search(r"https?://\S*\?", text), "a URL with a query string was logged"


REFUSAL = (
    "the Zarr serving copy was refused: the index names a contract base that is not the Zarr host's"
)


def tail_lines(log: str) -> list[str]:
    return [
        line.split(entry_tail.PREFIX, 1)[1]
        for line in log.splitlines()
        if entry_tail.PREFIX in line
    ]


def test_a_refusal_on_standard_error_reaches_the_log_and_result_json_keeps_its_shape(either_rig):
    script = "echo 'reading the index' >&2\necho \"{}\" >&2\nexit 6\n".format(REFUSAL)
    launch = either_rig.launch(either_rig.script_spec(script))
    assert launch.exit == 13
    assert launch.result == {
        "job_id": launch.result["job_id"],
        "failure_code": "runtime_error",
        "detail": "entry_failed",
        "exit_number": 13,
        "entry_exit_code": 6,
    }
    assert tail_lines(launch.log) == ["reading the index", REFUSAL]
    # after the exit line, so the log reads in order
    lines = launch.log.splitlines()
    exited = next(i for i, line in enumerate(lines) if "the container exited with 6" in line)
    assert all(i > exited for i, line in enumerate(lines) if entry_tail.PREFIX in line)


def test_the_entrys_standard_error_is_still_copied_to_the_launchers(rig, capfd):
    launch = rig.launch(rig.script_spec("echo 'internal_error: ValueError' >&2\nexit 1\n"))
    assert launch.exit == 13
    # file descriptor 2, where the entry's own standard error went before: Tapis's tapisjob.out
    assert "internal_error: ValueError" in capfd.readouterr().err


def test_a_successful_entrys_standard_error_is_not_logged(rig):
    launch = rig.launch(rig.script_spec('echo noisy >&2\necho ok > "$NEMAR_OUT/o"\n'))
    assert launch.exit == 0
    assert tail_lines(launch.log) == []
    assert "noisy" not in launch.log


def test_an_entry_that_writes_nothing_says_so(rig):
    launch = rig.launch(rig.script_spec("exit 4\n"))
    assert launch.exit == 13
    assert "the entry wrote nothing to its standard error" in launch.log


def test_the_tail_is_bounded_in_lines_and_characters_and_keeps_the_end(rig):
    script = (
        "yes 'a line of thirty-odd characters of noise' | head -n 2000 >&2\n"
        "printf '%0400d\\n' 0 >&2\n"
        "echo 'the last word' >&2\nexit 1\n"
    )
    launch = rig.launch(rig.script_spec(script))
    kept = tail_lines(launch.log)
    assert len(kept) == entry_tail.TAIL_LINES
    assert kept[-1] == "the last word"
    assert kept[-2] == "0" * entry_tail.TAIL_LINE_CHARS + "..."
    assert all(len(line) <= entry_tail.TAIL_LINE_CHARS + 3 for line in kept)
    assert sum(len(line) for line in kept) <= entry_tail.TAIL_BYTES


def test_no_secret_or_presigned_address_reaches_the_records(rig):
    # The container never receives these; an entry that prints them anyway (here from its own text)
    # must not get them into the launcher's records.
    script = "\n".join(
        [
            "echo 'the value {}' >&2".format(TOKEN),
            "echo 'fetch https://bucket.example.test/o?X-Amz-Signature={}' >&2".format(
                PRESIGN_SIGNATURE
            ),
            "echo 'plain https://bucket.example.test/a/b?part=1 failed' >&2",
            "echo 'user https://name@host.example.test/p failed' >&2",
            "echo 'the job_token was refused' >&2",
            "echo 'index https://zarr.example.test/nm000130/zarr/index.json kept' >&2",
            "exit 6",
            "",
        ]
    )
    launch = rig.launch(rig.script_spec(script))
    assert launch.exit == 13
    assert_clean(launch.launcher_text())
    assert tail_lines(launch.log) == [
        "the value " + entry_tail.REDACTED,
        entry_tail.LINE_WITHHELD,
        "plain {} failed".format(entry_tail.ADDRESS_WITHHELD),
        "user {} failed".format(entry_tail.ADDRESS_WITHHELD),
        entry_tail.LINE_WITHHELD,
        "index https://zarr.example.test/nm000130/zarr/index.json kept",
    ]


def test_the_entry_cannot_forge_a_line_of_the_launchers_own(rig):
    script = "printf 'x\\r2026-01-01T00:00:00Z INFO run: forged\\033[31m\\n' >&2\nexit 1\n"
    launch = rig.launch(rig.script_spec(script))
    for line in launch.log.splitlines():
        if "forged" in line:
            assert re.match(r"\S+ INFO " + re.escape(entry_tail.PREFIX), line), line
            assert "\x1b" not in line


def test_a_process_that_leaves_the_group_holding_the_pipe_does_not_hold_the_launcher(rig):
    # It leaves the container's session (setsid), so the group kill misses it, and it keeps the
    # write end of the pipe: the launcher waits at most JOIN_SECONDS for the copy, then goes on.
    script = (
        "{} -c 'import os, time; os.setsid(); time.sleep(8)' &\n"
        "echo 'refused: the reason' >&2\nexit 6\n"
    ).format(sys.executable)
    started = time.monotonic()
    launch = rig.launch(rig.script_spec(script))
    assert time.monotonic() - started < 20
    assert launch.exit == 13
    assert tail_lines(launch.log) == ["refused: the reason"]


# ---- the sanitizer on its own -------------------------------------------------------------------


def test_a_secret_is_redacted_before_a_line_is_cut():
    secret = "S" * 300
    lines = entry_tail.sanitize(("a " + secret + " b\n").encode(), [secret], cut_at_front=False)
    assert lines == ["a {} b".format(entry_tail.REDACTED)]


def test_a_line_cut_at_the_front_is_dropped_whole():
    lines = entry_tail.sanitize(b"ken_tail\nwhole line\n", [], cut_at_front=True)
    assert lines == ["whole line"]


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: x",
        "Bearer abc",
        "aws_secret_access_key",
        "NEMAR_LAUNCH_SPEC=abc",
        "X-AMZ-date",
    ],
)
def test_a_line_that_names_a_credential_is_withheld(text):
    assert entry_tail.sanitize(text.encode(), [], cut_at_front=False) == [entry_tail.LINE_WITHHELD]


def test_bytes_that_are_not_utf8_are_replaced_not_fatal():
    assert entry_tail.sanitize(b"bad \xff byte\n", [], cut_at_front=False) == ["bad � byte"]
