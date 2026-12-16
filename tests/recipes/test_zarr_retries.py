"""A Zarr read that fails for a reason that can pass is made again before the store is called unread.

A timeout, a connection dropped before an answer, and an answer of 429 or 5xx are transient: the
transport makes the request again after each wait of ``RETRY_DELAYS_S`` (at most three more times),
so a store that answers on a later try is read in full and has its digest, and only a store that
cannot be read lands in ``stores_unread`` as ``read_failed``. Any other answer (a 404, a redirect the
allowlist refuses, a reply past its limit) is the request's answer at once.

The stores are the stand-in's real stores served over real HTTP (``tests/zarr_support``); the
stand-in's policy makes the data host answer one store's root with a status, or drop the connection,
a set number of times. Everything else is the recipe's own source, transport and reader.
"""

from __future__ import annotations

import http.client
import socket
import ssl
import threading
import time
import urllib.error

import pytest
import zarr_support as z
from eegprep_lean import TransportError
from nemar_process.common import zarr_hosts, zarr_input
from nemar_process.common.errors import RecordingError
from zarr_support import served  # noqa: F401  fixture

ROOT = "/{}/zarr/{}/zarr.json".format(z.DATASET, z.zarr_name(z.EEG_ONE))
NO_WAIT = (0.0, 0.0, 0.0)


@pytest.fixture
def quick(monkeypatch):
    """The same number of tries with no wait between them, so a test does not sleep for seconds."""
    monkeypatch.setattr(zarr_input, "RETRY_DELAYS_S", NO_WAIT)


def failing(times: int, action: tuple[str, str | None]):
    """A policy under which the data host answers the store's root with ``action`` the first
    ``times`` times it is asked, and as NEMAR's hosts do after that and for everything else."""
    left = [times]

    def policy(host: str, path: str) -> tuple[str, str | None]:
        if host == z.DATA_HOST and path == ROOT and left[0] > 0:
            left[0] -= 1
            return action
        return z.default_policy(host, path)

    return policy


def source_over(served, policy):  # noqa: F811
    """A source over the stand-in, opened and scoped to the one store, with ``policy`` in force for
    every read after the index."""
    fetch = z.StandIn(served.port)
    served.policy = z.default_policy
    source = zarr_input.ZarrSource(
        z.ORIGIN,
        z.DATASET,
        z.VERSION,
        zarr_input.attest(z.SOURCE_COMMIT),
        fetch=fetch.fetch,
        max_bytes=z.TEST_MAX_BYTES,
    )
    source.open()
    source.select([z.EEG_ONE])
    served.requested.clear()
    served.hosts.clear()
    served.policy = policy
    return source


def tries(served) -> int:  # noqa: F811
    """How many times the data host was asked for the store's root (the Zarr host redirects each)."""
    asked = zip(served.requested, served.hosts, strict=True)
    return sum(1 for (path, _, _), host in asked if path == ROOT and host == z.DATA_HOST)


@pytest.fixture
def restore(served):  # noqa: F811
    yield served
    served.policy = z.default_policy


@pytest.mark.parametrize(
    "action",
    [("status", "503"), ("status", "500"), ("status", "429"), ("reset", None)],
    ids=["503", "500", "429", "a dropped connection"],
)
def test_a_store_that_answers_on_a_later_try_is_read_in_full(restore, quick, action):
    source = source_over(restore, failing(2, action))
    source.load(z.EEG_ONE)
    assert tries(restore) == 3  # two transient failures, then the answer
    assert z.EEG_ONE in source.contents
    nemar = z.source_input(source)
    assert [row["path"] for row in nemar["stores_content"]] == [z.EEG_ONE]
    assert nemar["stores_unread"] == []
    assert nemar["stores_unread_rows"] == []


def test_a_store_that_keeps_failing_is_tried_four_times_and_then_is_unavailable(restore, quick):
    """Retries that ran out are not a store that cannot be read: the code is ``read_unavailable``,
    which the platform treats as transient, never ``read_failed``."""
    source = source_over(restore, failing(100, ("status", "503")))
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert (raised.value.code, raised.value.detail) == ("read_unavailable", "TransportError")
    assert tries(restore) == 1 + len(NO_WAIT)
    assert source.transport.unavailable == 1
    nemar = z.source_input(source)
    assert nemar["stores_content"] == []
    assert nemar["stores_unread_rows"] == [
        {"path": z.EEG_ONE, "group": "eeg_250hz", "code": "read_unavailable"}
    ]


def test_a_dropped_connection_that_keeps_dropping_is_raised_as_it_came(restore, quick):
    source = source_over(restore, failing(100, ("reset", None)))
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert raised.value.code == "read_unavailable"
    assert tries(restore) == 1 + len(NO_WAIT)


@pytest.mark.parametrize("status", ["404", "403", "400"])
def test_an_answer_that_will_not_change_is_not_asked_again(restore, quick, status):
    source = source_over(restore, failing(1, ("status", status)))
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert raised.value.code == "read_failed"  # a permanent answer is the store's own
    assert source.transport.unavailable == 0
    assert tries(restore) == 1
    assert z.source_input(source)["stores_unread"] == [z.EEG_ONE]


def test_the_mains_survey_refuses_a_store_still_unavailable_and_counts_one_it_cannot_read(
    restore, quick
):
    """The floor's survey reads a store as a recording's run does: one whose retries ran out is a
    failure a rerun might not meet, so the survey ends the run with its code rather than decide the
    mains without it; one the host refuses for good gives no vote and is counted by its code."""
    from nemar_process.common.recipe import PrepareRefused
    from nemar_process.nemar_floor import mains

    source = source_over(restore, failing(100, ("status", "503")))
    with pytest.raises(PrepareRefused) as refused:
        mains.survey([(lambda: source.load(z.EEG_ONE), ())])
    assert refused.value.word == "read_unavailable"
    assert isinstance(refused.value.__cause__, RecordingError)
    source = source_over(restore, failing(1, ("status", "404")))
    block = mains.survey([(lambda: source.load(z.EEG_ONE), ())])
    assert (block["unopened"], block["surveyed"], block["basis"]) == (
        {"read_failed": 1},
        0,
        "undetermined",
    )


def test_every_try_is_a_request_in_the_counts(restore, quick):
    """A retried request is counted each time it is made, so the dataset's request and host counts
    are what was asked of the hosts."""
    plain = source_over(restore, z.default_policy)
    plain.load(z.EEG_ONE)
    retried = source_over(restore, failing(2, ("status", "503")))
    retried.load(z.EEG_ONE)
    assert retried.transport.requests == plain.transport.requests + 2
    assert retried.transport.bytes_read == plain.transport.bytes_read  # a 503 has no body
    assert retried.contents[z.EEG_ONE] == plain.contents[z.EEG_ONE]


def test_the_transport_waits_between_tries(restore, monkeypatch):
    monkeypatch.setattr(zarr_input, "RETRY_DELAYS_S", (0.2, 0.2, 0.2))
    source = source_over(restore, failing(2, ("status", "503")))
    began = time.monotonic()
    source.load(z.EEG_ONE)
    assert time.monotonic() - began >= 0.4
    assert tries(restore) == 3


def test_the_waits_are_bounded():
    assert len(zarr_input.RETRY_DELAYS_S) == 3
    assert sum(zarr_input.RETRY_DELAYS_S) <= 10.0
    statuses = zarr_input.RETRY_STATUSES
    assert statuses == frozenset({429, *range(500, 600)})


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        TimeoutError(110, "timed out"),
        ConnectionResetError(),
        ConnectionRefusedError(),
        http.client.RemoteDisconnected("closed"),
        http.client.IncompleteRead(b"", 10),
        urllib.error.URLError(TimeoutError("timed out")),
        urllib.error.URLError(ConnectionResetError()),
        ssl.SSLEOFError(8, "EOF occurred in violation of protocol"),
        ssl.SSLZeroReturnError(6, "TLS/SSL connection has been closed"),
        urllib.error.URLError(ssl.SSLEOFError(8, "EOF")),
        socket.gaierror(socket.EAI_AGAIN, "temporary failure in name resolution"),
        urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "try again")),
    ],
    ids=[
        "a timeout",
        "a timeout with an errno",
        "a reset",
        "a refusal",
        "closed with no answer",
        "an answer cut short",
        "a timeout wrapped by urllib",
        "a reset wrapped by urllib",
        "a TLS connection cut short",
        "a TLS connection closed",
        "a TLS connection cut short wrapped by urllib",
        "a lookup to try again",
        "a lookup to try again wrapped by urllib",
    ],
)
def test_what_can_pass_is_transient(error):
    assert zarr_input.transient(error)


@pytest.mark.parametrize(
    "error",
    [
        zarr_input.ResponseTooLarge("too long"),
        zarr_input.RedirectRefused("elsewhere"),
        urllib.error.URLError("unknown url type"),
        urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "no name")),
        urllib.error.URLError(ssl.SSLCertVerificationError("bad certificate")),
        zarr_hosts.NetworkRefused("a lookup of a host that is not allowed was refused"),
        urllib.error.URLError(zarr_hosts.NetworkRefused("a connection was refused")),
        socket.gaierror(socket.EAI_NONAME, "no such name"),
        ValueError("anything else"),
    ],
    ids=[
        "a reply past its limit",
        "a refused redirect",
        "a scheme urllib has no handler for",
        "a name that does not resolve",
        "a certificate that does not verify",
        "the fence's refusal",
        "the fence's refusal wrapped by urllib",
        "a name that does not exist, unwrapped",
        "anything else",
    ],
)
def test_what_will_not_pass_is_not_transient(error):
    assert not zarr_input.transient(error)


# ---- the fence is never retried ------------------------------------------------------------------


class Fenced:
    """The external hosts as the fence leaves them: every request refused by the socket-level hook
    (``zarr_hosts.NetworkRefused``, as urllib wraps it)."""

    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, url, headers, timeout, limit):
        self.calls += 1
        raise urllib.error.URLError(zarr_hosts.NetworkRefused("a connection was refused"))


def test_a_request_the_fence_refuses_is_made_once_and_counted_as_no_outage(quick):
    fenced = Fenced()
    transport = zarr_input.GuardedTransport(z.ORIGIN, fenced.fetch)
    with pytest.raises(urllib.error.URLError):
        transport._get_blocking(z.INDEX_URL, None, None, None)
    assert fenced.calls == 1
    assert transport.unavailable == 0


# ---- the circuit breaker ----------------------------------------------------------------------------
#
# The breaker's constants are made short here (a probe every few hundredths of a second, an outage cap
# of a fraction of a second, no wait between retries) so that an outage of seconds runs in a moment; the
# transport, its breaker and the waiting are the recipe's own.


@pytest.fixture
def short_breaker(monkeypatch, quick):
    monkeypatch.setattr(zarr_input, "BREAKER_PROBE_S", 0.05)
    monkeypatch.setattr(zarr_input, "BREAKER_OUTAGE_S", 30.0)


def down_until(seconds: float):
    """A policy under which the data host drops every connection for ``seconds`` from now, then
    serves as NEMAR's hosts do."""
    until = time.monotonic() + seconds

    def policy(host: str, path: str) -> tuple[str, str | None]:
        if host == z.DATA_HOST and time.monotonic() < until:
            return ("reset", None)
        return z.default_policy(host, path)

    return policy


def test_a_host_down_for_a_while_opens_the_breaker_and_later_stores_are_still_read(
    restore, short_breaker
):
    """The first reads run out of their retries and open the breaker; the next store's requests wait
    for the probes instead of failing, and once the host answers the store is read in full."""
    source = source_over(restore, down_until(0.6))
    failed, codes = 0, []
    while z.EEG_ONE not in source.contents:
        try:
            source.load(z.EEG_ONE)
        except RecordingError as error:
            codes.append(error.code)
            failed += 1
        assert failed <= zarr_input.BREAKER_AFTER, "a store failed while the breaker was open"
    assert failed == zarr_input.BREAKER_AFTER  # the reads that opened the breaker, and no other
    assert codes == ["read_unavailable"] * failed
    assert source.transport.unavailable >= zarr_input.BREAKER_AFTER
    assert z.source_input(source)["stores_unread"] == []


def test_a_host_down_past_the_outage_cap_fails_later_stores_at_once(restore, quick, monkeypatch):
    """With the breaker open past ``BREAKER_OUTAGE_S`` (here at once) and no probe due, a store's read
    fails at once as unavailable, and nothing more is asked of the host."""
    monkeypatch.setattr(zarr_input, "BREAKER_PROBE_S", 3600.0)
    monkeypatch.setattr(zarr_input, "BREAKER_OUTAGE_S", 0.0)
    source = source_over(restore, failing(10_000, ("reset", None)))
    for _ in range(zarr_input.BREAKER_AFTER):
        with pytest.raises(RecordingError):
            source.load(z.EEG_ONE)
    asked = tries(restore)
    raised: list[RecordingError] = []

    def load() -> None:
        try:
            source.load(z.EEG_ONE)
        except RecordingError as error:
            raised.append(error)

    # in a thread with a deadline, so that a breaker that waits forever fails here and never hangs
    reader = threading.Thread(target=load, daemon=True)
    reader.start()
    reader.join(timeout=10)
    assert not reader.is_alive(), "the read waited on an open breaker past its outage cap"
    (error,) = raised
    assert (error.code, error.detail) == ("read_unavailable", "ReadUnavailable")
    assert tries(restore) == asked


class Blackholed:
    """A host that never answers: every request times out (the stand-in raises the timeout a socket
    would after ``TIMEOUT_S``, after a short pause), and the most requests in flight at once is kept."""

    def __init__(self) -> None:
        self.calls = 0
        self.flying = 0
        self.most = 0
        self.lock = threading.Lock()

    def fetch(self, url, headers, timeout, limit):
        with self.lock:
            self.calls += 1
            self.flying += 1
            self.most = max(self.most, self.flying)
        time.sleep(0.02)
        with self.lock:
            self.flying -= 1
        raise TimeoutError("timed out")


def test_an_open_breaker_lets_one_probe_through_at_a_time(short_breaker, monkeypatch):
    """Eight readers against a host that is down: once the breaker is open they wait, one of them
    probes at a time, and when the outage cap is reached they all fail at once."""
    monkeypatch.setattr(zarr_input, "BREAKER_OUTAGE_S", 0.5)
    host = Blackholed()
    transport = zarr_input.GuardedTransport(z.ORIGIN, host.fetch)
    for _ in range(zarr_input.BREAKER_AFTER):
        with pytest.raises(TimeoutError):
            transport._get_blocking(z.INDEX_URL, None, None, None)
    opened = host.calls
    host.most = 0
    outcomes = []

    def read():
        try:
            transport._get_blocking(z.INDEX_URL, None, None, None)
        except (TimeoutError, zarr_input.ReadUnavailable) as error:
            outcomes.append(type(error).__name__)

    readers = [threading.Thread(target=read) for _ in range(8)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(timeout=30)
    assert len(outcomes) == 8
    assert host.most == 1  # never two probes at once
    assert host.calls > opened  # the probes were made
    assert "ReadUnavailable" in outcomes  # and the cap ended the waits


def test_an_open_breaker_probes_once_and_closes_when_the_host_answers(quick, monkeypatch):
    state = {"down": True, "calls": 0}

    def fetch(url, headers, timeout, limit):
        state["calls"] += 1
        if state["down"]:
            raise TimeoutError("timed out")
        return zarr_input.Reply(200, {}, b"{}")

    monkeypatch.setattr(
        zarr_input, "BREAKER_PROBE_S", 0.0
    )  # a probe is due as soon as the breaker opens
    # the outage is already past its cap, so a probe that fails is the request's answer
    monkeypatch.setattr(zarr_input, "BREAKER_OUTAGE_S", 0.0)
    transport = zarr_input.GuardedTransport(z.ORIGIN, fetch)
    for _ in range(zarr_input.BREAKER_AFTER):
        with pytest.raises(TimeoutError):
            transport._get_blocking(z.INDEX_URL, None, None, None)
    before = state["calls"]
    with pytest.raises(TimeoutError):  # the probe is one attempt, with no retry
        transport._get_blocking(z.INDEX_URL, None, None, None)
    assert state["calls"] == before + 1
    state["down"] = False
    assert transport._get_blocking(z.INDEX_URL, None, None, None).body == b"{}"
    # closed again: a later failure gets its retries
    state["down"] = True
    before = state["calls"]
    with pytest.raises(TimeoutError):
        transport._get_blocking(z.INDEX_URL, None, None, None)
    assert state["calls"] == before + 1 + len(NO_WAIT)


def test_a_probe_answered_429_leaves_the_breaker_open(quick, monkeypatch):
    replies = iter([TimeoutError("timed out")] * (zarr_input.BREAKER_AFTER * 4) + [429, 200])

    def fetch(url, headers, timeout, limit):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return zarr_input.Reply(reply, {}, b"{}")

    monkeypatch.setattr(zarr_input, "BREAKER_PROBE_S", 0.0)
    monkeypatch.setattr(zarr_input, "BREAKER_OUTAGE_S", 0.0)
    transport = zarr_input.GuardedTransport(z.ORIGIN, fetch)
    for _ in range(zarr_input.BREAKER_AFTER):
        with pytest.raises(TimeoutError):
            transport._get_blocking(z.INDEX_URL, None, None, None)
    with pytest.raises(TransportError):  # the probe's 429 is the request's answer, and not retried
        transport._get_blocking(z.INDEX_URL, None, None, None)
    assert transport._opened  # still open
    assert transport._get_blocking(z.INDEX_URL, None, None, None).status == 200
    assert not transport._opened


def test_the_breaker_is_bounded():
    assert zarr_input.BREAKER_AFTER == 3
    assert zarr_input.BREAKER_PROBE_S == 30.0
    assert zarr_input.BREAKER_OUTAGE_S == 15 * 60.0
