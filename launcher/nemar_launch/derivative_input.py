"""The stored derivative files the Worker staged for the job (``derivative_inputs`` of
``nemar.launch-spec.v3``, nemar-cli ADR 0148).

A recipe that starts from another recipe's stored product (``nemar-ica`` from ``nemar-floor``'s
decisions file) is handed each such file as a path in its arguments, and the job's network admits no
host, so the launcher fetches them here, after the serving index and before the container runs, as it
fetches the serving index (``staged_file.fetch``): for each entry, ``POST
<api_base>/compute/jobs/<job_id>/derivative-input`` with the job token and the body ``{sha256}`` (the
closed ``derivative_input_request``) returns a short-lived presigned GET of the copy the Worker staged
(``derivative_input_response``), downloaded to node-local scratch and checked against the entry's size
and SHA-256.

Each file is placed at ``<scratch>/derived/<recipe>/<path>``, read-only (0444), in read-only
directories (0555), and ``<scratch>/derived`` is bound read-only at ``/data/derived``
(``codes.CONTAINER_DERIVED``), so the job reads the file at ``/data/derived/<recipe>/<path>``
(``container_path``), the path the Worker writes after the recipe's flag (``--floor-decisions``) in
the specification's ``args``. The launcher never adds an argument of its own. A dataset id is two
letters and six digits, so the name never collides with a dataset's mount.

No two entries may name one file (the same recipe and path): the schema cannot state it, so
``spec.parse_text`` refuses such a specification (``invalid_spec``), and ``fetch`` refuses it again
before anything is created.

Every failure ends the job ``dataset_fetch_failed`` before the container runs: a size or SHA-256 that
is not the specification's is ``derivative_input_mismatch`` (the platform's); the route's refusal, a
transport fault, an expired or missing address or an answer of the wrong shape is ``fetch_failed`` or
``bad_response``; a file that cannot be written is ``disk_error``. Nothing here logs the token or a
presigned address.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from . import net, spec, staged_file
from .codes import CONTAINER_DERIVED, DERIVATIVE_INPUT_DIR_NAME, Failure
from .provenance import Log

MISMATCH = "derivative_input_mismatch"
ROUTE = "derivative-input"
# The schema's patterns for an entry's recipe and path (nemar-cli: ``COMPUTE_RECIPE_NAME_RE`` and
# ``COMPUTE_DERIVATIVE_INPUT_PATH_RE``), checked again here before either is joined to a path, so a
# caller that bypassed ``spec.parse_text`` cannot name ``..`` or a separator.
_RECIPE = re.compile(r"[a-z][a-z0-9-]{0,63}\Z")
_PATH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def container_path(entry: Mapping[str, Any]) -> str:
    """Where the job reads one entry's file: ``/data/derived/<recipe>/<path>``."""
    return "{}/{}/{}".format(CONTAINER_DERIVED, entry["recipe"], entry["path"])


def repeated(entries: Iterable[Mapping[str, Any]]) -> int:
    """The index of the first entry whose recipe and path an earlier entry already named, or -1
    (nemar-cli: ``repeatedDerivativeInput``)."""
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(entries):
        place = (entry["recipe"], entry["path"])
        if place in seen:
            return index
        seen.add(place)
    return -1


def fetch(
    job: spec.Spec,
    scratch: str,
    *,
    sleep: net.Sleep,
    log: Log,
    stop: threading.Event | None = None,
    lease: str | None = None,
) -> str | None:
    """Fetch and verify every staged derivative file under ``scratch``; return the directory to bind
    at ``/data/derived``, or None when the specification names none."""
    entries = job.derivative_inputs
    if not entries:
        return None
    if repeated(entries) >= 0:  # spec.parse_text refuses it first; never two files in one place
        raise Failure("runtime_error", "invalid_spec", "two derivative inputs name one file")
    for entry in entries:  # the schema's patterns again, before any name is joined to a path
        if not (_RECIPE.match(entry["recipe"]) and _PATH.match(entry["path"])):
            raise Failure(
                "runtime_error", "invalid_spec", "a derivative input names an unsafe path"
            )
    root = os.path.join(scratch, DERIVATIVE_INPUT_DIR_NAME)
    directories: list[str] = []
    for entry in entries:
        directory = os.path.join(root, entry["recipe"])
        target = os.path.join(directory, entry["path"])

        def prepare(directory: str = directory) -> None:
            # once the route answered with an https address, as for the serving index
            for wanted in (root, directory):
                if wanted in directories:
                    continue
                try:
                    os.mkdir(wanted)
                except OSError:
                    raise staged_file.fail(
                        "disk_error", "the derivative input directory could not be created"
                    ) from None
                directories.append(wanted)

        staged_file.fetch(
            job,
            route=ROUTE,
            body={"sha256": entry["sha256"]},
            response="derivative_input_response",
            target=target,
            size=entry["size"],
            sha256=entry["sha256"],
            mismatch=MISMATCH,
            label="derivative input {}/{}".format(entry["recipe"], entry["path"]),
            prepare=prepare,
            sleep=sleep,
            log=log,
            stop=stop,
            lease=lease,
        )
        try:
            os.chmod(target, 0o444)
        except OSError:
            raise staged_file.fail(
                "disk_error", "a derivative input could not be made read-only"
            ) from None
        log.info(
            "derivative input {}/{}: {} bytes, sha256 verified".format(
                entry["recipe"], entry["path"], entry["size"]
            )
        )
    try:
        for directory in reversed(directories):  # the recipes' directories, then the root
            os.chmod(directory, 0o555)  # noqa: S103 - a directory the job reads, as the bundle's
    except OSError:
        raise staged_file.fail(
            "disk_error", "the derivative input directory could not be made read-only"
        ) from None
    return root
