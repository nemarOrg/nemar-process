"""The end of the entry's standard error, kept so that a job's own records say why the entry exited.

The container's standard error reaches the launcher through a pipe. A thread copies every byte, as
it comes, to the launcher's own standard error (file descriptor 2, where the entry's output went
before: Tapis's ``tapisjob.out``, and nothing on a runner, which discards the launcher's), and keeps
only the last ``TAIL_BYTES`` in memory. When the entry exits non-zero, the launcher writes what
``lines`` makes of them into ``launcher.log`` (nemarOrg/nemar-process#132), so the recipe's refusal
(``the Zarr serving copy was refused: ...``, ``internal_error: ...``) reaches the records on both the
runner and the Tapis path. ``result.json`` stays as it is: its shape is nemar-cli's (the closed
``result`` of the launch specification schema), and a field added here would be refused there.

The bytes come from the container, which is not trusted, so the tail is bounded and sanitized:

* at most ``TAIL_BYTES`` are kept, at most ``TAIL_LINES`` lines are written, each at most
  ``TAIL_LINE_CHARS`` characters; a line cut by the bound at the front is dropped whole;
* every exact value the caller names as secret (the job token, the encoded launch specification, the
  lease) is replaced with ``<redacted>`` before any line is cut, so no cut can leave a piece of one;
* an address with a query, a fragment or a user name (the shape of a presigned address) is replaced
  with ``<address withheld>``; an address without them is kept, as the launcher logs host and path;
* a line that names a credential (``token``, ``signature``, ``x-amz-``, ``authorization``,
  ``bearer``, ``credential``, ``password``, ``secret``, the specification's variable) is withheld
  whole;
* control characters become ``?`` and every line is written with a fixed prefix through ``Log``, so
  the entry cannot forge a line of the launcher's own.

The container never receives the token, the specification or a presigned address (``--cleanenv``
and the allowlisted environment), so these rules are a second line, not the first.
"""

from __future__ import annotations

import collections
import contextlib
import os
import re
import threading
from collections.abc import Iterable

TAIL_BYTES = 4096
TAIL_LINES = 20
TAIL_LINE_CHARS = 240
READ_CHUNK = 4096
# How long the launcher waits for the copy to finish once the container's group is gone: a process
# that left the group and holds the pipe open must not hold the launcher.
JOIN_SECONDS = 2.0

REDACTED = "<redacted>"
ADDRESS_WITHHELD = "<address withheld>"
LINE_WITHHELD = "<line withheld>"
PREFIX = "entry stderr| "

_ADDRESS = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")
_CREDENTIAL = re.compile(
    r"token|signature|x-amz-|authoriz|bearer|credential|password|secret|nemar_launch_spec",
    re.IGNORECASE,
)


def _address(match: re.Match[str]) -> str:
    text = match.group(0)
    authority = text.split("://", 1)[1].split("/", 1)[0]
    if "?" in text or "#" in text or "@" in authority:
        return ADDRESS_WITHHELD
    return text


def _control(text: str) -> str:
    return "".join(c if " " <= c <= "~" or ord(c) > 0x9F else "?" for c in text)


def sanitize(data: bytes, secrets: Iterable[str], *, cut_at_front: bool) -> list[str]:
    """The lines of ``data`` as they may be logged: redacted, withheld, bounded (module docstring).

    ``cut_at_front`` says the bytes are the end of a longer stream, so the first line is a piece of
    one and is dropped."""
    text = data.decode("utf-8", "replace")
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if cut_at_front and lines:
        lines = lines[1:]
    kept: list[str] = []
    for line in lines:
        line = _control(line).rstrip()
        if not line:
            continue
        if _CREDENTIAL.search(line):
            kept.append(LINE_WITHHELD)
            continue
        line = _ADDRESS.sub(_address, line)
        if len(line) > TAIL_LINE_CHARS:
            line = line[:TAIL_LINE_CHARS] + "..."
        kept.append(line)
    return kept[-TAIL_LINES:]


class EntryStderr:
    """A pipe for the entry's standard error, and a thread that copies it to file descriptor
    ``forward`` as it comes and keeps its end.

    ``start`` makes the pipe and starts the thread before the container is started, so a launcher
    that cannot have either leaves the entry's standard error where it went before; ``write_end`` is
    what the container's process is given, and ``close_write_end`` closes the launcher's copy once it
    is started, so the copy ends when the last process holding it is gone."""

    def __init__(self, forward: int | None = 2) -> None:
        self._forward = forward
        self._read_end: int | None = None
        self.write_end: int | None = None
        self._tail: collections.deque[bytes] = collections.deque()
        self._size = 0
        self._dropped = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._copy, name="entry-stderr", daemon=True)

    def start(self) -> None:
        """Make the pipe and start the copy; ``OSError`` or ``RuntimeError`` leave nothing open."""
        self._read_end, self.write_end = os.pipe()
        try:
            self._thread.start()
        except RuntimeError:
            self.close_write_end()
            os.close(self._read_end)
            self._read_end = None
            raise

    def close_write_end(self) -> None:
        if self.write_end is not None:
            with contextlib.suppress(OSError):
                os.close(self.write_end)
            self.write_end = None

    def _forward_chunk(self, chunk: bytes) -> None:
        view = memoryview(chunk)
        while view and self._forward is not None:
            try:
                view = view[os.write(self._forward, view) :]
            except OSError:
                self._forward = None  # a closed standard error: keep the tail all the same

    def _copy(self) -> None:
        assert self._read_end is not None
        try:
            while True:
                chunk = os.read(self._read_end, READ_CHUNK)
                if not chunk:
                    return
                self._forward_chunk(chunk)
                with self._lock:
                    self._tail.append(chunk)
                    self._size += len(chunk)
                    while self._size - len(self._tail[0]) >= TAIL_BYTES:
                        self._size -= len(self._tail.popleft())
                        self._dropped = True
        except OSError:
            return

    def finish(self) -> None:
        """Wait (at most ``JOIN_SECONDS``) for the copy to reach the end of the stream; close the
        read end once it has (a process that left the group may still hold the write end, and the
        thread, a daemon, then ends with the launcher)."""
        self.close_write_end()
        self._thread.join(JOIN_SECONDS)
        if not self._thread.is_alive() and self._read_end is not None:
            with contextlib.suppress(OSError):
                os.close(self._read_end)
            self._read_end = None

    def lines(self, secrets: Iterable[str]) -> list[str]:
        """The kept end, sanitized and bounded (``sanitize``)."""
        with self._lock:
            data = b"".join(self._tail)
            dropped = self._dropped
        if len(data) > TAIL_BYTES:
            data = data[-TAIL_BYTES:]
            dropped = True
        return sanitize(data, secrets, cut_at_front=dropped)
