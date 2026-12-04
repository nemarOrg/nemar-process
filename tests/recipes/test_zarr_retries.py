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
import time
import urllib.error

import pytest
import zarr_support as z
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
        z.ORIGIN, z.DATASET, z.VERSION, zarr_input.attest(z.SOURCE_COMMIT), fetch=fetch.fetch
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
    nemar = source.dataset_extras()["input"]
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
    nemar = source.dataset_extras()["input"]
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
    assert source.dataset_extras()["input"]["stores_unread"] == [z.EEG_ONE]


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


class Blackholed:
    """A host that never answers: every request times out (the stand-in raises the timeout a socket
    would after ``TIMEOUT_S``, without the wait)."""

    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, url, headers, timeout, limit):
        self.calls += 1
        raise TimeoutError("timed out")


def test_a_host_that_keeps_timing_out_opens_the_breaker_and_later_requests_fail_at_once(quick):
    host = Blackholed()
    transport = zarr_input.GuardedTransport(z.ORIGIN, host.fetch)
    rounds = zarr_input.BREAKER_AFTER
    for _ in range(rounds):
        with pytest.raises(TimeoutError):
            transport._get_blocking(z.INDEX_URL, None, None, None)
    assert host.calls == rounds * (1 + len(NO_WAIT))
    # the breaker is open: the next requests are refused with no request made
    for _ in range(10):
        with pytest.raises(zarr_input.ReadUnavailable):
            transport._get_blocking(z.INDEX_URL, None, None, None)
    assert host.calls == rounds * (1 + len(NO_WAIT))
    assert transport.unavailable == rounds + 10


def test_an_open_breaker_probes_once_and_closes_when_the_host_answers(quick, monkeypatch):
    state = {"down": True, "calls": 0}

    def fetch(url, headers, timeout, limit):
        state["calls"] += 1
        if state["down"]:
            raise TimeoutError("timed out")
        return zarr_input.Reply(200, {}, b"{}")

    transport = zarr_input.GuardedTransport(z.ORIGIN, fetch)
    for _ in range(zarr_input.BREAKER_AFTER):
        with pytest.raises(TimeoutError):
            transport._get_blocking(z.INDEX_URL, None, None, None)
    monkeypatch.setattr(zarr_input, "BREAKER_PROBE_S", 0.0)  # a probe is due at once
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


def test_a_store_read_through_an_open_breaker_is_read_unavailable(restore, quick):
    """Once the data host's breaker is open, a store's read fails at once, and as unavailable."""
    source = source_over(restore, failing(1000, ("reset", None)))
    for _ in range(zarr_input.BREAKER_AFTER):
        with pytest.raises(RecordingError):
            source.load(z.EEG_ONE)
    asked = tries(restore)
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert (raised.value.code, raised.value.detail) == ("read_unavailable", "ReadUnavailable")
    assert tries(restore) == asked  # nothing more was asked of the host


def test_the_breaker_is_bounded():
    assert zarr_input.BREAKER_AFTER == 3
    assert zarr_input.BREAKER_PROBE_S == 120.0
