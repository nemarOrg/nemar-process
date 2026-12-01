"""The floor's decisions on one recording, as one document: ``nemar.floor-decisions.v1``.

A later recipe that starts from a stored floor product (nemar-ica, nemar-process#137) needs what the
floor decided, not the samples it read: how the recording ended (its row of the recordings table),
the channel table, the bad windows as sample indices, the filters it applied, the metrics it measured
and the plan as executed. They are already in the product, spread over the recording's files, its
signalJourney record and the recordings table; this module gathers them into one document.

``from_product`` reads a recording the floor succeeded on: each file it reads must have the size and
SHA-256 its record states (``extensions.nemar.outputs``), the record's plan hash must match its steps,
and the table row must name the record (its ``record_content_sha256`` and ``plan_hash``).
``from_row`` describes a recording the floor failed or skipped: only its row, every other field null.

``verify`` holds a document to itself: each file is rendered again from the document's content, as
the floor's writer renders it (``files.tsv_text``, ``files.json_text`` with the recipe stamp), and
must have the size and SHA-256 the document lists, so a document whose content was changed after it
was read (a shifted window, a changed metric, a changed reason) is refused. ``loads`` and
``replay.replay`` call it.

The document is canonical JSON (``determinism.canonical_json``: keys sorted, no spaces, ASCII, no
NaN) followed by one newline, so two runs over the same product give the same bytes. The run's
clock and id are not in it: the record enters by its ``content_sha256`` (``records.content_sha256``),
never by the SHA-256 of its bytes, which hold the clock.

Verification of v1 depends on ``files.tsv_text`` and ``files.json_text`` staying byte-stable: a
change to either changes the floor's files and is a ``nemar-floor`` version (docs/recipes.md).

Every refusal is a ``DecisionsError`` with one fixed word. This is library code: no recipe writes the
document yet, and the floor's product is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

from nemar_process.common import errors, files, plan, qc, records
from nemar_process.common.determinism import canonical_json
from nemar_process.nemar_floor import outputs

FORMAT = "nemar.floor-decisions.v1"
SUCCEEDED = "succeeded"

# The files of a recording's product the document is made from, by their role in the record's
# ``outputs``: the segment table in seconds is the sample-index table divided by the rate, so it is
# not read. ``samplemask.tsv`` is absent when the window step was skipped.
CHANNELS_ROLE = "channels.tsv"
SAMPLEMASK_ROLE = "samplemask.tsv"
FILTERS_ROLE = "filters.json"
QC_ROLE = "qc.json"
REQUIRED_ROLES = (CHANNELS_ROLE, FILTERS_ROLE, QC_ROLE)

# The label and reason ``_samplemask.tsv`` gives the window step's own rows (``outputs.mask_rows``).
WINDOW_LABEL = "bad_window"
WINDOW_REASON = "clean_windows"
# The keys ``_filters.json`` and ``_qc.json`` carry beside the floor's content (``outputs.write_product``).
STAMP = ("recipe", "recipeVersion")
# What the document keeps of the recording's row of the recordings table, and what a row of a
# recording that did not succeed may say: one of the command's codes (``errors.Code``), a step id
# (``errors.REASON``) and a detail that is a fixed word or an exception's class name, never a message
# (``cli.outcome_of``).
ROW_KEYS = ("status", "code", "step", "detail", "line_hz")
CODES = frozenset(get_args(errors.Code))
DETAIL = re.compile(r"[A-Za-z0-9_]{1,64}")

KEYS = (
    "format",
    "recording",
    "row",
    "recipe",
    "plan_hash",
    "dataset",
    "inputs",
    "record",
    "files",
    "mask_grid",
    "rules",
    "skipped_steps",
    "steps",
    "channels",
    "bad_windows",
    "filters",
    "metrics",
)
# The keys a recording the floor did not succeed on has; every other key is null.
OUTCOME_KEYS = ("format", "recording", "row")


class DecisionsError(ValueError):
    """A product, or a document, the decisions cannot be read from: ``reason`` is one fixed word."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def succeeded(document: Mapping[str, Any]) -> bool:
    return document["row"]["status"] == SUCCEEDED


def _row(row: Mapping[str, Any]) -> dict[str, Any]:
    try:
        kept = {key: row.get(key) for key in ROW_KEYS}
    except AttributeError as error:
        raise DecisionsError("row_format") from error
    status, code, step, detail = (kept[key] for key in ("status", "code", "step", "detail"))
    if status == SUCCEEDED:
        if (code, step, detail) != (None, None, None):
            raise DecisionsError("row_format")
        line_hz = kept["line_hz"]
        if line_hz is not None and line_hz not in qc.LINE_FREQUENCIES:
            raise DecisionsError("row_format")
        return kept
    if status not in ("failed", "skipped") or code not in CODES or kept["line_hz"] is not None:
        raise DecisionsError("row_format")
    if step is not None and not (isinstance(step, str) and errors.REASON.fullmatch(step)):
        raise DecisionsError("row_format")
    if detail is not None and not (isinstance(detail, str) and DETAIL.fullmatch(detail)):
        raise DecisionsError("row_format")
    return kept


def _verified_bytes(directory: Path, entry: Mapping[str, Any]) -> bytes:
    """The bytes of one output, refused unless they have the size and SHA-256 the record states."""
    try:
        data = (directory / entry["location"]).read_bytes()
    except FileNotFoundError as error:
        raise DecisionsError("file_missing") from error
    if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise DecisionsError("file_digest")
    return data


def _table(data: bytes, columns: tuple[str, ...]) -> list[dict[str, str | None]]:
    """A table ``files.tsv_text`` wrote, read back: ``n/a`` is None, every other cell its text."""
    try:
        lines = data.decode("utf-8").split("\n")
    except UnicodeDecodeError as error:
        raise DecisionsError("table_format") from error
    if lines[-1] != "" or lines[0].split("\t") != list(columns):
        raise DecisionsError("table_format")
    rows = []
    for line in lines[1:-1]:
        cells = line.split("\t")
        if len(cells) != len(columns):
            raise DecisionsError("table_format")
        rows.append(
            {
                column: None if cell == files.MISSING else cell
                for column, cell in zip(columns, cells, strict=True)
            }
        )
    return rows


def _unstamped(data: bytes, info: Mapping[str, Any]) -> dict[str, Any]:
    """The content of ``_filters.json`` or ``_qc.json`` without the recipe stamp, which must be the
    record's recipe."""
    try:
        content = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecisionsError("file_format") from error
    if not isinstance(content, dict):
        raise DecisionsError("file_format")
    if {key: content.get(key) for key in STAMP} != {
        "recipe": info["id"],
        "recipeVersion": info["version"],
    }:
        raise DecisionsError("stamp")
    return {key: value for key, value in content.items() if key not in STAMP}


def _bad_windows(rows: list[dict[str, str | None]], n_samples: int) -> list[list[int]]:
    """The rows of ``_samplemask.tsv`` as ``[start, stop)`` sample indices. A floor product holds only
    the window step's rows, maximal runs in time order that never touch or overlap."""
    windows: list[list[int]] = []
    for row in rows:
        if (row["label"], row["nemar_reason"]) != (WINDOW_LABEL, WINDOW_REASON):
            raise DecisionsError("bad_windows")
        try:
            start, stop = int(row["start_sample"] or ""), int(row["stop_sample"] or "")
        except ValueError as error:
            raise DecisionsError("bad_windows") from error
        if not 0 <= start < stop <= n_samples or (windows and start <= windows[-1][1]):
            raise DecisionsError("bad_windows")
        windows.append([start, stop])
    return windows


def from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The document of a recording the floor failed or skipped: its row, and nothing else."""
    kept = _row(row)
    if kept["status"] == SUCCEEDED:
        raise DecisionsError("row_status")
    document: dict[str, Any] = dict.fromkeys(KEYS)
    document.update(
        format=FORMAT,
        recording={"path": row["path"], "datatype": row.get("datatype")},
        row=kept,
    )
    verify(document)
    return document


def from_product(directory: Path, record_path: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """The decisions of one recording the floor succeeded on, read from its product in ``directory``.

    ``record_path`` is the record's place in the product (``RecordingProduct.record_path``) and
    ``row`` the recording's row of the recordings table. Every file read is held to its entry in the
    record's ``outputs``, the record's plan hash to its steps and the row to the record; a product
    that fails any is refused (``DecisionsError``).
    """
    kept = _row(row)
    if kept["status"] != SUCCEEDED:
        raise DecisionsError("row_status")
    try:
        record_bytes = (directory / record_path).read_bytes()
    except FileNotFoundError as error:
        raise DecisionsError("record_missing") from error
    try:
        record = json.loads(record_bytes.decode("utf-8"))
        return _from_record(directory, record_path, record, row, kept)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        raise DecisionsError("record_format") from error


def _from_record(
    directory: Path,
    record_path: str,
    record: dict[str, Any],
    row: Mapping[str, Any],
    kept: dict[str, Any],
) -> dict[str, Any]:
    # the fields every check below reads; one that is absent is a record that is not one
    extensions = record.get("extensions") if isinstance(record, dict) else None
    nemar = extensions.get("nemar") if isinstance(extensions, dict) else None
    if not isinstance(nemar, dict) or not isinstance(record.get("processingSteps"), list):
        raise DecisionsError("record_format")
    if any(
        key not in nemar
        for key in ("plan_hash", "recipe", "recording", "outputs", "mask_grid", "inputs")
    ):
        raise DecisionsError("record_format")
    if plan.verify(record):
        raise DecisionsError("plan_hash")
    content_sha256 = records.content_sha256(record)
    if (
        row.get("path") != nemar["recording"]["path"]
        or row.get("record_content_sha256") != content_sha256
        or row.get("plan_hash") != nemar["plan_hash"]
    ):
        raise DecisionsError("row_mismatch")
    info = nemar["recipe"]
    by_role = {entry["role"]: entry for entry in nemar["outputs"]}
    if not all(role in by_role for role in REQUIRED_ROLES):
        raise DecisionsError("file_missing")
    read = {role: _verified_bytes(directory, by_role[role]) for role in REQUIRED_ROLES}
    windows_ran = any(step["stepId"] == "bad_windows" for step in record["processingSteps"])
    grid = nemar["mask_grid"]
    bad_windows: list[list[int]] | None = None
    if windows_ran:
        if SAMPLEMASK_ROLE not in by_role:
            raise DecisionsError("file_missing")
        read[SAMPLEMASK_ROLE] = _verified_bytes(directory, by_role[SAMPLEMASK_ROLE])
        rows = _table(read[SAMPLEMASK_ROLE], outputs.MASK_COLUMNS)
        bad_windows = _bad_windows(rows, int(grid["n_samples"]))
    document = {
        "format": FORMAT,
        "recording": dict(nemar["recording"]),
        "row": kept,
        "recipe": {"id": info["id"], "version": info["version"]},
        "plan_hash": nemar["plan_hash"],
        "dataset": dict(nemar["dataset"]),
        "inputs": list(nemar["inputs"]),
        "record": {"location": record_path, "content_sha256": content_sha256},
        "files": [dict(by_role[role]) for role in by_role if role in read],
        "mask_grid": dict(grid),
        "rules": list(nemar["rules"]),
        "skipped_steps": list(nemar["skipped_steps"]),
        "steps": [
            {
                "step_id": step["stepId"],
                "function": step["name"],
                "description": step["description"],
                "parameters": step["parameters"],
                "quality": step["qualityMetrics"],
            }
            for step in record["processingSteps"]
        ],
        "channels": _table(read[CHANNELS_ROLE], outputs.CHANNEL_COLUMNS),
        "bad_windows": bad_windows,
        "filters": _unstamped(read[FILTERS_ROLE], info),
        "metrics": _unstamped(read[QC_ROLE], info),
    }
    verify(document)
    return document


def rendered(document: Mapping[str, Any]) -> dict[str, str]:
    """Each file of a succeeded recording's document, by role, rendered from the document's content
    as the floor's writer renders it (``outputs.write_product``)."""
    stamp = {"recipe": document["recipe"]["id"], "recipeVersion": document["recipe"]["version"]}
    texts = {
        CHANNELS_ROLE: files.tsv_text(
            outputs.CHANNEL_COLUMNS,
            [[row[column] for column in outputs.CHANNEL_COLUMNS] for row in document["channels"]],
        ),
        FILTERS_ROLE: files.json_text({**stamp, **document["filters"]}),
        QC_ROLE: files.json_text({**stamp, **document["metrics"]}),
    }
    if document["bad_windows"] is not None:
        texts[SAMPLEMASK_ROLE] = files.tsv_text(
            outputs.MASK_COLUMNS,
            [[start, stop, WINDOW_LABEL, WINDOW_REASON] for start, stop in document["bad_windows"]],
        )
    return texts


def verify(document: Mapping[str, Any]) -> None:
    """Hold a document to itself: its keys and format, and for a succeeded recording each file
    rendered again from its content against the size and SHA-256 it lists. Refused with
    ``DecisionsError``."""
    if not isinstance(document, Mapping) or tuple(sorted(document)) != tuple(sorted(KEYS)):
        raise DecisionsError("format")
    if document["format"] != FORMAT:
        raise DecisionsError("format")
    row = document["row"]
    if not isinstance(row, Mapping) or tuple(sorted(row)) != tuple(sorted(ROW_KEYS)):
        raise DecisionsError("row_format")
    _row(row)
    if not succeeded(document):
        if any(document[key] is not None for key in KEYS if key not in OUTCOME_KEYS):
            raise DecisionsError("format")
        return
    try:
        texts = rendered(document)
        listed = {entry["role"]: entry for entry in document["files"]}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DecisionsError("format") from error
    if set(listed) != set(texts):
        raise DecisionsError("content_digest")
    for role, text in texts.items():
        data = text.encode("utf-8")
        entry = listed[role]
        if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise DecisionsError("content_digest")


def text(document: Mapping[str, Any]) -> str:
    """The document's bytes as text: canonical JSON and one newline."""
    verify(document)
    return canonical_json(document) + "\n"


def write(path: Path, document: Mapping[str, Any]) -> None:
    files.write_text(path, text(document))


def loads(data: bytes) -> dict[str, Any]:
    """A document from its bytes, refused unless the bytes are its canonical form (``text``) and the
    document holds to itself (``verify``)."""
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecisionsError("format") from error
    if not isinstance(document, dict) or text(document).encode("utf-8") != data:
        raise DecisionsError("format")
    return document


def read(path: Path) -> dict[str, Any]:
    return loads(path.read_bytes())


def plan_of(document: Mapping[str, Any]) -> dict[str, Any]:
    """The resolved plan the document states (``plan.resolved_plan`` of its record)."""
    return {
        "recipe": document["recipe"]["id"],
        "recipe_version": document["recipe"]["version"],
        "steps": [
            {"step_id": s["step_id"], "function": s["function"], "parameters": s["parameters"]}
            for s in document["steps"]
        ],
        "skipped": [dict(skip) for skip in document["skipped_steps"]],
    }
