"""The floor's decisions on one recording, as one document: ``nemar.floor-decisions.v1``.

A later recipe that starts from a stored floor product (nemar-ica, nemar-process#137) needs what the
floor decided, not the samples it read: the channel table, the bad windows as sample indices, the
filters it applied, the metrics it measured and the plan as executed. They are already in the
product, spread over the recording's files and its signalJourney record; this module gathers them
into one document, with each file it read checked against the size and SHA-256 its record states
(``extensions.nemar.outputs``) and the record's own plan hash checked against its steps. ``replay.py``
rebuilds the floor's working copy from a loaded recording and this document.

The document is canonical JSON (``determinism.canonical_json``: keys sorted, no spaces, ASCII, no
NaN) followed by one newline, so two runs over the same product give the same bytes. The run's
clock and id are not in it: the record enters by its ``content_sha256`` (``records.content_sha256``),
never by the SHA-256 of its bytes, which hold the clock.

This is library code: no recipe writes the document yet, and the floor's product is unchanged.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nemar_process.common import files, plan, records
from nemar_process.common.determinism import canonical_json
from nemar_process.nemar_floor import outputs

FORMAT = "nemar.floor-decisions.v1"

# The files of a recording's product the document is made from, by their role in the record's
# ``outputs``: the segment table in seconds is the sample-index table divided by the rate, so it is
# not read. ``samplemask.tsv`` is absent when the window step was skipped.
CHANNELS_ROLE = "channels.tsv"
SAMPLEMASK_ROLE = "samplemask.tsv"
FILTERS_ROLE = "filters.json"
QC_ROLE = "qc.json"
REQUIRED_ROLES = (CHANNELS_ROLE, FILTERS_ROLE, QC_ROLE)

# The reason ``_samplemask.tsv`` gives the window step's own rows (``outputs.mask_rows``); a row with
# another reason is a span an embedding recipe flagged, which is not a floor decision.
WINDOW_REASON = "clean_windows"
# The keys ``_filters.json`` and ``_qc.json`` carry beside the floor's content (``outputs.write_product``).
STAMP = ("recipe", "recipeVersion")

KEYS = (
    "format",
    "recipe",
    "plan_hash",
    "recording",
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


class DecisionsError(ValueError):
    """A product, or a document, the decisions cannot be read from: ``reason`` is one fixed word."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _verified_bytes(directory: Path, entry: Mapping[str, Any]) -> bytes:
    """The bytes of one output, refused unless they have the size and SHA-256 the record states."""
    path = directory / entry["location"]
    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise DecisionsError("file_missing") from error
    if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise DecisionsError("file_digest")
    return data


def _table(text: str, columns: tuple[str, ...]) -> list[dict[str, str | None]]:
    """A table ``files.tsv_text`` wrote, read back: ``n/a`` is None, every other cell its text."""
    lines = text.split("\n")
    if lines[-1] != "" or lines[0].split("\t") != list(columns):
        raise DecisionsError("table_columns")
    rows = []
    for line in lines[1:-1]:
        cells = line.split("\t")
        if len(cells) != len(columns):
            raise DecisionsError("table_row")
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
    content = json.loads(data.decode("utf-8"))
    if {key: content.get(key) for key in STAMP} != {
        "recipe": info["id"],
        "recipeVersion": info["version"],
    }:
        raise DecisionsError("stamp")
    return {key: value for key, value in content.items() if key not in STAMP}


def _bad_windows(rows: list[dict[str, str | None]], n_samples: int) -> list[list[int]]:
    """The window step's rows of ``_samplemask.tsv`` as ``[start, stop)`` sample indices."""
    windows: list[list[int]] = []
    for row in rows:
        if row["nemar_reason"] != WINDOW_REASON:
            continue
        start, stop = int(row["start_sample"] or ""), int(row["stop_sample"] or "")
        if not 0 <= start < stop <= n_samples or (windows and start <= windows[-1][1]):
            # maximal runs in time order never touch or overlap
            raise DecisionsError("bad_windows")
        windows.append([start, stop])
    return windows


def from_product(directory: Path, record_path: str) -> dict[str, Any]:
    """The decisions of one recording, read from its product in ``directory``.

    ``record_path`` is the record's place in the product (``RecordingProduct.record_path``). Every
    file read is held to its entry in the record's ``outputs``, and the record's plan hash to its
    steps; a product that fails either is refused (``DecisionsError``).
    """
    record_bytes = (directory / record_path).read_bytes()
    record = json.loads(record_bytes.decode("utf-8"))
    if plan.verify(record):
        raise DecisionsError("plan_hash")
    nemar = record["extensions"]["nemar"]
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
        mask_bytes = _verified_bytes(directory, by_role[SAMPLEMASK_ROLE])
        rows = _table(mask_bytes.decode("utf-8"), outputs.MASK_COLUMNS)
        bad_windows = _bad_windows(rows, int(grid["n_samples"]))
        read[SAMPLEMASK_ROLE] = mask_bytes
    channels = _table(read[CHANNELS_ROLE].decode("utf-8"), outputs.CHANNEL_COLUMNS)
    return {
        "format": FORMAT,
        "recipe": {"id": info["id"], "version": info["version"]},
        "plan_hash": nemar["plan_hash"],
        "recording": dict(nemar["recording"]),
        "dataset": dict(nemar["dataset"]),
        "inputs": list(nemar["inputs"]),
        "record": {
            "location": record_path,
            "content_sha256": records.content_sha256(record),
        },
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
        "channels": channels,
        "bad_windows": bad_windows,
        "filters": _unstamped(read[FILTERS_ROLE], info),
        "metrics": _unstamped(read[QC_ROLE], info),
    }


def text(document: Mapping[str, Any]) -> str:
    """The document's bytes as text: canonical JSON and one newline."""
    if tuple(sorted(document)) != tuple(sorted(KEYS)) or document["format"] != FORMAT:
        raise DecisionsError("format")
    return canonical_json(document) + "\n"


def write(path: Path, document: Mapping[str, Any]) -> None:
    files.write_text(path, text(document))


def loads(data: bytes) -> dict[str, Any]:
    """A document from its bytes, refused unless the bytes are its canonical form (``text``)."""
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
