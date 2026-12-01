"""One file the Worker staged for the job, fetched through a job-token route and checked.

The serving index (``serving_index.py``) and each stored derivative file (``derivative_input.py``) are
fetched the same way, before the container runs and before the job's network is fenced: ``POST`` a
route under ``<api_base>/compute/jobs/<job_id>/`` with the job token (and a runner's lease) returns a
short-lived presigned GET of the copy the Worker kept (the open ``{url, expires_at}`` answer of the
schema's ``$defs``), which is downloaded to node-local scratch with the same retry, size and SHA-256
checks as a dataset file. Where the file lands and how its directory is made read-only is the caller's;
the caller's ``prepare`` (which creates that directory) runs only once the route answered with an
address of the right shape that is HTTPS, so a refusal leaves nothing behind in scratch.

Every failure is ``dataset_fetch_failed``: a size or SHA-256 that is not the specification's is the
caller's ``mismatch`` word; the route's refusal, a transport fault, an expired or missing address, or
an answer of the wrong shape is ``fetch_failed`` or ``bad_response``, as for the bundle; a file that
cannot be written is ``disk_error``. Nothing here logs the token or a presigned address.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from . import net, spec
from .codes import Failure
from .provenance import Log


def fail(detail: str, message: str) -> Failure:
    return Failure("dataset_fetch_failed", detail, message)


def fetch(
    job: spec.Spec,
    *,
    route: str,
    body: dict[str, Any],
    response: str,
    target: str,
    size: int,
    sha256: str,
    mismatch: str,
    label: str,
    prepare: Callable[[], None],
    sleep: net.Sleep,
    log: Log,
    stop: threading.Event | None = None,
    lease: str | None = None,
) -> None:
    """Ask ``route`` (a path under the job's routes) with ``body``, read its answer against the
    ``$defs`` entry ``response``, run ``prepare`` (which creates ``target``'s directory and raises a
    ``Failure`` when it cannot), and download the address into ``target``, checked against ``size``
    and ``sha256``. ``label`` names the file in the log."""

    def retry_note(attempt: int, failure: net.HttpFailure, delay: float) -> None:
        log.warning(
            "{} route attempt {} failed ({}); retrying in {:.1f}s".format(
                label, attempt, failure.word, delay
            )
        )

    url = "{}/compute/jobs/{}/{}".format(job.api_base.rstrip("/"), job.job_id, route)
    log.info("{}: asking {}".format(label, net.redact(url)))
    try:
        _status, answer = net.retrying(
            lambda _n: net.post_json(url, body, job.job_token, lease),
            attempts=net.ATTEMPTS,
            sleep=sleep,
            on_retry=retry_note,
        )
    except net.HttpFailure as failure:
        log.error("{} route failed ({})".format(label, net.describe(failure)))
        raise fail(net.transport_detail(failure), "{} route failed".format(label)) from None
    if spec.validate(answer, spec.schema_def(response)):
        raise fail("bad_response", "{} route answered with the wrong shape".format(label))
    download_url = answer["url"]
    if not net.url_allowed(download_url):
        raise fail("bad_response", "the {} address is not https".format(label))
    prepare()
    log.info("{}: downloading {}".format(label, net.redact(download_url)))
    checker = net.Checker(size, "SHA256", sha256)

    def download_note(attempt: int, word: str, delay: float) -> None:
        log.warning(
            "{} download attempt {} failed ({}); retrying in {:.1f}s".format(
                label, attempt, word, delay
            )
        )

    try:
        net.download(download_url, target, checker, sleep=sleep, stop=stop, on_retry=download_note)
    except net.Download as failure:
        log.error("{} download failed ({})".format(label, failure.original))
        if failure.word in ("checksum_mismatch", "size_mismatch"):
            detail = mismatch
        elif failure.word == "file_not_found":
            detail = "fetch_failed"  # a presigned address that is gone is a fault of the exchange
        else:
            detail = failure.word
        raise fail(detail, "{} download failed".format(label)) from None
