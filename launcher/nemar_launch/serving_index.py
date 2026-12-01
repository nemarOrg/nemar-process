"""The serving index the Worker staged for the job (``serving_index`` of ``nemar.launch-spec.v3``).

A recipe run of the archive copy is handed the serving copy's ``index.json`` as a file
(``--serving-index``), and the job's network admits no host, so the launcher fetches it here, before the
container runs, exactly as it fetches the bundle: ``POST <api_base>/compute/jobs/<job_id>/serving-index``
with the job token returns a ten-minute presigned GET of the copy the Worker kept, which is downloaded
to node-local scratch with the same retry, size and SHA-256 checks as a dataset file
(``staged_file.fetch``, shared with the stored derivative files of ``derivative_input.py``).

The file is placed at ``<scratch>/serving-index/index.json``, the file read-only (0444) and the
directory read-only (0555), and that directory is bound read-only at ``/data/serving-index``
(``codes.CONTAINER_SERVING_INDEX``), the path the Worker names in the job's arguments. A dataset id is
two letters and six digits, so the name never collides with a dataset's mount.

Every failure ends the job ``dataset_fetch_failed`` before the container runs: a size or SHA-256 that
is not the specification's is ``serving_index_mismatch``; the route's refusal, a transport fault or an
answer of the wrong shape is ``fetch_failed`` or ``bad_response``, as for the bundle; a file that cannot
be written is ``disk_error``. Nothing here logs the token or a presigned address.
"""

from __future__ import annotations

import os
import threading

from . import net, spec, staged_file
from .codes import SERVING_INDEX_DIR_NAME, SERVING_INDEX_FILE_NAME
from .provenance import Log

MISMATCH = "serving_index_mismatch"
ROUTE = "serving-index"


def fetch(
    job: spec.Spec,
    scratch: str,
    *,
    sleep: net.Sleep,
    log: Log,
    stop: threading.Event | None = None,
    lease: str | None = None,
) -> str | None:
    """Fetch and verify the staged serving index under ``scratch``; return the directory to bind, or
    None when the specification names none."""
    staged = job.serving_index
    if staged is None:
        return None
    directory = os.path.join(scratch, SERVING_INDEX_DIR_NAME)
    target = os.path.join(directory, SERVING_INDEX_FILE_NAME)

    def prepare() -> None:  # once the route answered with an https address, as before
        try:
            os.makedirs(directory, exist_ok=False)
        except OSError:
            raise staged_file.fail(
                "disk_error", "the serving index directory could not be created"
            ) from None

    staged_file.fetch(
        job,
        route=ROUTE,
        body={},
        response="serving_index_response",
        target=target,
        size=staged["size"],
        sha256=staged["sha256"],
        mismatch=MISMATCH,
        label="serving index",
        prepare=prepare,
        sleep=sleep,
        log=log,
        stop=stop,
        lease=lease,
    )
    try:
        os.chmod(target, 0o444)
        os.chmod(directory, 0o555)  # noqa: S103 - a directory the job reads, as the bundle's
    except OSError:
        raise staged_file.fail(
            "disk_error", "the serving index could not be made read-only"
        ) from None
    log.info("serving index: {} bytes, sha256 verified".format(staged["size"]))
    return directory
