"""The end of the entry's standard error reaches ``launcher.log`` (nemarOrg/nemar-process#132).

A recipe that refuses its input says why on standard error and exits non-zero; the launcher keeps a
bounded, sanitized tail of it in its own log, which a runner and Tapis both upload with the job's
records. ``result.json`` keeps nemar-cli's closed shape. The entry here is a real shell script run by
the real launcher through the stand-in runtime (and the real one where there is one), so the pipe,
the copy thread, the bounds and the redaction are the launcher's own code.
"""

from __future__ import annotations

import os
import re
import sys
import time

import pytest
from callbacks import PRESIGN_SIGNATURE
from harness import TOKEN, encode_spec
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
    assert "run: the last 2 lines of the entry's standard error follow\n" in launch.log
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
    assert kept[-2] == "0" * (entry_tail.TAIL_LINE_CHARS - 3) + "..."
    assert all(len(line) <= entry_tail.TAIL_LINE_CHARS for line in kept)
    assert sum(len(line) for line in kept) <= entry_tail.TAIL_BYTES
    assert "(what came before was cut)" in launch.log


def test_one_line_longer_than_the_tail_is_named_not_logged(rig):
    launch = rig.launch(rig.script_spec("printf '%010000d' 0 >&2\nexit 1\n"))
    assert launch.exit == 13
    assert tail_lines(launch.log) == [entry_tail.LAST_LINE_TOO_LONG]
    assert "run: the last line of the entry's standard error follows (what came" in launch.log
    assert "(what came before was cut)" in launch.log
    assert "wrote nothing" not in launch.log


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


@pytest.mark.parametrize(
    "separator",
    ["\\r", "\\342\\200\\250", "\\342\\200\\251", "\\342\\200\\256"],
    ids=["carriage return", "U+2028", "U+2029", "U+202E"],
)
def test_the_entry_cannot_forge_a_line_of_the_launchers_own(rig, separator):
    script = ("printf 'x{}2026-01-01T00:00:00Z INFO run: forged\\033[31m\\n' >&2\nexit 1\n").format(
        separator
    )
    launch = rig.launch(rig.script_spec(script))
    forged = [line for line in launch.log.splitlines() if "forged" in line]
    assert forged
    for line in forged:
        # str.splitlines breaks at U+2028 and U+2029 too: none of them may start a line here
        assert re.match(r"\S+ INFO " + re.escape(entry_tail.PREFIX), line), line
        assert "\x1b" not in line
        assert "\u202e" not in line


def test_a_process_that_leaves_the_group_holding_the_pipe_does_not_hold_the_launcher(rig):
    # It leaves the container's session (setsid), so the group kill misses it, and it keeps the
    # write end of the pipe: the launcher waits at most JOIN_SECONDS for the copy, then goes on.
    script = (
        "{} -c 'import os, time; os.setsid(); time.sleep(60)' &\n"
        "sleep 1\n"  # the sleeper is out of the group before the entry exits and the group is killed
        "echo 'refused: the reason' >&2\nexit 6\n"
    ).format(sys.executable)
    started = time.monotonic()
    launch = rig.launch(rig.script_spec(script))
    assert time.monotonic() - started < 15
    assert launch.exit == 13
    assert tail_lines(launch.log) == ["refused: the reason"]


def test_the_encoded_specification_and_the_lease_never_reach_the_records(rig, tmp_path):
    # The value depends on the bundle, which holds the script, so the entry reads it from a file
    # written after the specification is made (the stand-in runtime runs the script on the host).
    values = tmp_path / "values"
    lease = "0123456789abcdef" * 2
    spec = rig.script_spec("cat '{}' >&2\nexit 6\n".format(values))
    value = encode_spec(spec).decode()
    values.write_text("spec {}\nlease {}\n".format(value, lease), encoding="ascii")
    launch = rig.launch(spec, NEMAR_LEASE_ID=lease)
    assert launch.exit == 13
    text = launch.launcher_text()
    assert value not in text
    assert lease not in text
    assert tail_lines(launch.log) == ["spec " + entry_tail.REDACTED, "lease " + entry_tail.REDACTED]


# ---- the copy on its own --------------------------------------------------------------------------


def test_a_megabyte_through_a_real_pipe_keeps_at_most_twice_the_tail():
    stderr = entry_tail.EntryStderr(forward=None)
    stderr.start()
    assert stderr.write_end is not None
    line = b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde\n"  # 64 bytes
    total = 0
    while total < 1 << 20:
        os.write(stderr.write_end, line * 64)
        total += len(line) * 64
        assert stderr.kept_bytes() <= 2 * entry_tail.TAIL_BYTES
    os.write(stderr.write_end, b"the end\n")
    stderr.finish()
    assert stderr.kept_bytes() <= 2 * entry_tail.TAIL_BYTES
    data, dropped = stderr.kept_data()
    assert dropped
    assert len(data) == entry_tail.TAIL_BYTES
    assert data.endswith(b"the end\n")
    tail = stderr.tail([])
    assert tail.cut
    assert tail.lines[-1] == "the end"
    assert len(tail.lines) == entry_tail.TAIL_LINES


def test_a_standard_error_that_cannot_be_duplicated_is_not_forwarded_and_the_tail_is_kept():
    stderr = entry_tail.EntryStderr(forward=10_000)  # no such descriptor
    stderr.start()
    assert stderr.write_end is not None
    os.write(stderr.write_end, b"kept\n")
    stderr.finish()
    assert stderr.tail([]).lines == ["kept"]


# ---- the sanitizer on its own -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("character", "escape"),
    [
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
        ("\u202e", "\\u202e"),
        ("\x85", "\\x85"),
        ("\x1b", "\\x1b"),
        ("\t", "\\x09"),
        ("\xa0", "\\xa0"),
    ],
)
def test_a_character_that_is_not_printable_is_written_as_its_escape(character, escape):
    lines = entry_tail.sanitize("a{}b\n".format(character).encode(), [], cut_at_front=False)
    assert lines == ["a{}b".format(escape)]


def test_the_copy_writes_to_its_own_duplicate_of_the_forward_target():
    # the launcher's descriptor closed (and its number free for reuse) after the copy started: the
    # copy still writes where the descriptor pointed, never to whatever takes its number
    read_end, write_end = os.pipe()
    stderr = entry_tail.EntryStderr(forward=write_end)
    stderr.start()
    os.close(write_end)
    assert stderr.write_end is not None
    os.write(stderr.write_end, b"forwarded\n")
    stderr.finish()
    assert os.read(read_end, 100) == b"forwarded\n"
    os.close(read_end)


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


def test_bytes_that_are_not_utf8_are_kept_as_their_escapes():
    assert entry_tail.sanitize(b"bad \xff byte\n", [], cut_at_front=False) == ["bad \\udcff byte"]


@pytest.mark.parametrize("character", ["\u2028", "\u2029", "\u202e", "\x85", "\x1b", "\x0a"])
def test_the_log_writes_one_line_whatever_a_message_holds(tmp_path, character):
    from nemar_launch.provenance import Log

    log = Log(str(tmp_path / "launcher.log"))
    log.info("a" + character + "2026-01-01T00:00:00Z ERROR forged")
    log.close()
    text = (tmp_path / "launcher.log").read_text(encoding="utf-8")
    assert len(text.splitlines()) == 1
    assert character not in text[:-1]  # the line's own newline aside
    assert "a\\" in text  # the escape, not a lost character


def test_a_path_that_is_not_utf8_is_logged_as_the_escape_of_its_byte(tmp_path):
    from nemar_launch.provenance import Log

    name = os.fsdecode(b"/path/to/caf\xe9")  # a lone surrogate, as os.fsdecode gives it
    log = Log(str(tmp_path / "launcher.log"))
    log.info("staged {}".format(name))
    log.close()
    text = (tmp_path / "launcher.log").read_text(encoding="utf-8")
    assert text.rstrip("\n").endswith("staged /path/to/caf\\udce9")


def test_a_container_that_cannot_be_started_leaves_no_descriptor_open(tmp_path):
    # start_container raises (no such runtime binary): the pipe and the forward duplicate are closed
    from nemar_launch import codes, run
    from nemar_launch.provenance import Log

    def open_descriptors() -> int:
        return len(os.listdir("/dev/fd"))

    log = Log(str(tmp_path / "launcher.log"))
    terminator = run.Terminator()
    before = open_descriptors()
    with pytest.raises(codes.Failure) as caught:
        run.run_container(
            [str(tmp_path / "no-such-runtime")], codes.Env({}), str(tmp_path), terminator, log
        )
    assert caught.value.detail == "runtime_unusable"
    assert open_descriptors() == before
    log.close()
