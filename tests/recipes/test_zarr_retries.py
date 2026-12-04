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
from nemar_process.common import zarr_input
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


def test_a_store_that_keeps_failing_is_tried_four_times_and_then_is_unread(restore, quick):
    source = source_over(restore, failing(100, ("status", "503")))
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert (raised.value.code, raised.value.detail) == ("read_failed", "TransportError")
    assert tries(restore) == 1 + len(NO_WAIT)
    nemar = source.dataset_extras()["input"]
    assert nemar["stores_content"] == []
    assert nemar["stores_unread_rows"] == [
        {"path": z.EEG_ONE, "group": "eeg_250hz", "code": "read_failed"}
    ]


def test_a_dropped_connection_that_keeps_dropping_is_raised_as_it_came(restore, quick):
    source = source_over(restore, failing(100, ("reset", None)))
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert raised.value.code == "read_failed"
    assert tries(restore) == 1 + len(NO_WAIT)


@pytest.mark.parametrize("status", ["404", "403", "400"])
def test_an_answer_that_will_not_change_is_not_asked_again(restore, quick, status):
    source = source_over(restore, failing(1, ("status", status)))
    with pytest.raises(RecordingError) as raised:
        source.load(z.EEG_ONE)
    assert raised.value.code == "read_failed"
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
        ValueError("anything else"),
    ],
    ids=[
        "a reply past its limit",
        "a refused redirect",
        "a scheme urllib has no handler for",
        "a name that does not resolve",
        "a certificate that does not verify",
        "anything else",
    ],
)
def test_what_will_not_pass_is_not_transient(error):
    assert not zarr_input.transient(error)
