"""The floor's decisions on one recording, as one document: ``nemar.floor-decisions.v1``.

A later recipe that starts from a stored floor product (nemar-ica, nemar-process#137) needs what the
floor decided, not the samples it read: how the recording ended (its row of the recordings table),
the channel table, the bad windows as sample indices, the filters it applied, the metrics it measured
and the plan as executed. They are already in the product, spread over the recording's files, its
signalJourney record and the recordings table; this module gathers them into one document.

``from_product`` reads a recording the floor succeeded on from its signalJourney record, the canonical
carrier of the floor's decisions: the record holds the exact text of ``_channels.tsv``,
``_samplemask.tsv``, ``_filters.json`` and ``_qc.json`` inline, on the steps that wrote them
(``outputs.floor_decisions``, ``records.inline_problems``), and the document is read from that text.
The files are projections held to it: each must exist and be the same bytes, which are the size and
SHA-256 the record states (``extensions.nemar.outputs``). The record's plan hash must match its steps,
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

Every refusal is a ``DecisionsError`` with one fixed word.

``nemar-floor`` writes the documents of every recording of a run into one file at the root of its
product, ``desc-nemarfloor_decisions.json`` (``for_dataset``, format word
``nemar.floor-decisions-dataset.v1``): the run's recipe, dataset, engine, input and recordings table,
and one document per row of the table, in its order, so a recording the floor failed or skipped is
in it too (``from_row``). The command builds it after the last recording and before the dataset
record, which lists it (``Recipe.dataset_documents``); it is canonical JSON like a document, with no
clock, so two runs give the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, get_args

from nemar_process.common import errors, files, naming, plan, qc, records
from nemar_process.common.determinism import canonical_json
from nemar_process.common.recipe import DETAIL_RE, STEP_RE
from nemar_process.nemar_floor import linenoise, outputs, steps

FORMAT = "nemar.floor-decisions.v1"
SUCCEEDED = "succeeded"

# The files of a recording's product the document is made from, by their role in the record's
# ``outputs``, each carried inline by the record (``outputs.INLINE_ABOUT``): the segment table in
# seconds is the sample-index table divided by the rate, so it is neither carried nor read.
# ``samplemask.tsv`` is absent when the window step was skipped.
CHANNELS_ROLE = outputs.CHANNELS_ROLE
SAMPLEMASK_ROLE = outputs.SAMPLEMASK_ROLE
FILTERS_ROLE = outputs.FILTERS_ROLE
QC_ROLE = outputs.QC_ROLE
REQUIRED_ROLES = (CHANNELS_ROLE, FILTERS_ROLE, QC_ROLE)

# The label and reason ``_samplemask.tsv`` gives the window step's own rows (``outputs.mask_rows``),
# and those it gives the flat stretches of the flatline step (``outputs.flat_rows``), which the document
# keeps where the floor recorded them: the flatline step's ``flatAllChannels`` and ``flatMostChannels``.
WINDOW_LABEL = "bad_window"
WINDOW_REASON = "clean_windows"
FLAT_LABEL = steps.FLAT_ALL_LABEL
FLAT_REASON = steps.FLAT_ALL_REASON
FLAT_QUALITY = "flatAllChannels"
SHARED_REASON = steps.FLAT_SHARED_REASON
SHARED_QUALITY = "flatMostChannels"
# The keys ``_filters.json`` and ``_qc.json`` carry beside the floor's content (``outputs.write_product``).
STAMP = ("recipe", "recipeVersion")
# What the document keeps of the recording's row of the recordings table, and what a row of a
# recording that did not succeed may say: one of the command's codes (``errors.Code``), a step word
# (``recipe.STEP_RE``) and a detail that is a fixed word or an exception's class name, never a message
# (``recipe.DETAIL_RE``); the command writes nothing else (``cli.row_for``).
ROW_KEYS = ("status", "code", "step", "detail", "line_hz")
CODES = frozenset(get_args(errors.Code))
DETAIL = DETAIL_RE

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
    # every value is type-checked before a set lookup: an unhashable value is a row that is not one
    if not isinstance(status, str):
        raise DecisionsError("row_format")
    if status == SUCCEEDED:
        if (code, step, detail) != (None, None, None):
            raise DecisionsError("row_format")
        line_hz = kept["line_hz"]
        if line_hz is not None and not (
            isinstance(line_hz, int)
            and not isinstance(line_hz, bool)
            and line_hz in qc.LINE_FREQUENCIES
        ):
            raise DecisionsError("row_format")
        return kept
    if (
        status not in ("failed", "skipped")
        or not isinstance(code, str)
        or code not in CODES
        or kept["line_hz"] is not None
    ):
        raise DecisionsError("row_format")
    if step is not None and not (isinstance(step, str) and STEP_RE.fullmatch(step)):
        raise DecisionsError("row_format")
    if detail is not None and not (isinstance(detail, str) and DETAIL.fullmatch(detail)):
        raise DecisionsError("row_format")
    return kept


def _inline_texts(record: Mapping[str, Any]) -> dict[str, bytes]:
    """The files the record carries inline, by location, as UTF-8 bytes. Refused ``inline_mismatch``
    unless every block holds to its file's ``outputs`` entry (``records.inline_problems``)."""
    if records.inline_problems(record):
        raise DecisionsError("inline_mismatch")
    return {
        target["location"]: target["data"].encode("utf-8")
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == records.INLINE
    }


def _carried(directory: Path, entry: Mapping[str, Any], inline: Mapping[str, bytes]) -> bytes:
    """The decisions of one output as the record carries them, with the file held to them: the
    record must carry the file's text (``inline_missing``), the file must lie inside the product
    (``file_location``), exist (``file_missing``) and be those bytes, the size and SHA-256 the record
    states (``file_digest``)."""
    carried = inline.get(entry["location"])
    if carried is None:
        raise DecisionsError("inline_missing")
    path = directory / entry["location"]
    # resolve() follows symbolic links, deliberately: a link that leads out of the product is
    # refused like a location that does
    if not path.resolve().is_relative_to(directory.resolve()):
        raise DecisionsError("file_location")
    try:
        data = path.read_bytes()
    except OSError as error:  # absent, a directory, or unreadable: no file to hold to the record
        raise DecisionsError("file_missing") from error
    if len(data) != entry.get("size") or hashlib.sha256(data).hexdigest() != entry.get("sha256"):
        raise DecisionsError("file_digest")
    return carried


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


def _bad_windows(
    rows: list[dict[str, str | None]], n_samples: int, flat: list[list[Any]], windows_ran: bool
) -> list[list[int]] | None:
    """The window step's rows of ``_samplemask.tsv`` as ``[start, stop)`` sample indices (None when the
    step was skipped): maximal runs in time order that never touch or overlap. A floor product holds
    them and the flat stretches of the flatline step, which must be the ones that step recorded
    (``flat``, ``flat_mask_rows``), and nothing else."""
    windows: list[list[int]] = []
    stretches: list[list[Any]] = []
    for row in rows:
        kind = (row["label"], row["nemar_reason"])
        if kind not in (
            (WINDOW_LABEL, WINDOW_REASON),
            (FLAT_LABEL, FLAT_REASON),
            (FLAT_LABEL, SHARED_REASON),
        ):
            raise DecisionsError("bad_windows")
        try:
            start, stop = int(row["start_sample"] or ""), int(row["stop_sample"] or "")
        except ValueError as error:
            raise DecisionsError("bad_windows") from error
        if kind[0] == WINDOW_LABEL:
            windows.append([start, stop])
        else:
            stretches.append([start, stop, *kind])
    if stretches != flat or (windows and not windows_ran):
        raise DecisionsError("bad_windows")
    if not windows_ran:
        return None
    _hold_windows(windows, n_samples)
    return windows


def flat_segments(steps_listed: Any) -> list[list[int]]:
    """The all-channel flat stretches the flatline step recorded (its ``flatAllChannels``), as
    ``[start, stop)`` pairs; none when the step recorded none. ``DecisionsError`` (``format``) when
    what it recorded is not a list of pairs of whole numbers."""
    return _recorded(steps_listed, FLAT_QUALITY, 2)


def shared_segments(steps_listed: Any) -> list[list[int]]:
    """The stretches most channels share that the flatline step recorded (its ``flatMostChannels``), as
    ``[start, stop, channels]`` rows, read like ``flat_segments``."""
    return _recorded(steps_listed, SHARED_QUALITY, 3)


def _recorded(steps_listed: Any, name: str, width: int) -> list[list[int]]:
    """The rows of ``width`` whole numbers, a start before a stop first, that the flatline step records
    under ``name``."""
    found: Any = []
    for step in steps_listed if isinstance(steps_listed, list) else []:
        if isinstance(step, Mapping) and step.get("step_id", step.get("stepId")) == "flatline":
            quality = step.get("quality", step.get("qualityMetrics"))
            found = quality.get(name, []) if isinstance(quality, Mapping) else []
    if not isinstance(found, list) or not all(
        isinstance(row, list) and len(row) == width and all(map(_whole, row)) and row[0] < row[1]
        for row in found
    ):
        raise DecisionsError("format")
    return [list(row) for row in found]


def flat_mask_rows(steps_listed: Any) -> list[list[Any]]:
    """The rows of ``_samplemask.tsv`` the flatline step's stretches make, in the file's order."""
    return outputs.mask_order(
        [[start, stop, FLAT_LABEL, FLAT_REASON] for start, stop in flat_segments(steps_listed)]
        + [
            [start, stop, FLAT_LABEL, SHARED_REASON]
            for start, stop, _channels in shared_segments(steps_listed)
        ]
    )


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _hold_windows(windows: Any, n_samples: int) -> None:
    """Bad windows as the floor writes them, on a grid of ``n_samples``: ``[start, stop)`` pairs of
    whole numbers inside the grid, in time order, never touching or overlapping (``bad_windows``)."""
    if not isinstance(windows, list):
        raise DecisionsError("bad_windows")
    previous_stop: int | None = None
    for window in windows:
        if not (isinstance(window, list) and len(window) == 2 and all(map(_whole, window))):
            raise DecisionsError("bad_windows")
        start, stop = window
        if not 0 <= start < stop <= n_samples or (
            previous_stop is not None and start <= previous_stop
        ):
            raise DecisionsError("bad_windows")
        previous_stop = stop


def from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The document of a recording the floor failed or skipped: its row, and nothing else."""
    kept = _row(row)
    if kept["status"] == SUCCEEDED:
        raise DecisionsError("row_status")
    document: dict[str, Any] = dict.fromkeys(KEYS)
    document.update(
        format=FORMAT,
        recording={"path": row.get("path"), "datatype": row.get("datatype")},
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
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecisionsError("record_format") from error
    return _from_record(directory, record_path, record, row, kept)


# The fields of a record ``_from_record`` reads, and the ones the record's own checks read
# (``plan.verify``, ``records.inline_problems``, ``records.content_sha256``).
RECORD_NEMAR_MAPPINGS = ("recipe", "recording", "mask_grid", "dataset")
RECORD_NEMAR_LISTS = ("outputs", "inputs", "rules", "skipped_steps")
RECORD_STEP_KEYS = ("stepId", "name", "description", "parameters", "qualityMetrics")


def _record_nemar(record: Any) -> dict[str, Any]:
    """The record's ``extensions.nemar``, once every field read from the record is there in the shape
    it is read as; otherwise the record is not one (``record_format``). Checked before anything is
    read, so a fault in the checks the record is then held to is never reported as its format."""
    extensions = record.get("extensions") if isinstance(record, dict) else None
    nemar = extensions.get("nemar") if isinstance(extensions, dict) else None
    if not isinstance(nemar, dict) or "plan_hash" not in nemar:
        raise DecisionsError("record_format")
    info, steps = record.get("pipelineInfo"), record.get("processingSteps")
    if not (isinstance(info, dict) and "name" in info and "version" in info):
        raise DecisionsError("record_format")
    if not isinstance(steps, list) or not all(_record_step(step) for step in steps):
        raise DecisionsError("record_format")
    if not all(isinstance(nemar.get(key), dict) for key in RECORD_NEMAR_MAPPINGS):
        raise DecisionsError("record_format")
    if not all(isinstance(nemar.get(key), list) for key in RECORD_NEMAR_LISTS):
        raise DecisionsError("record_format")
    if not all(
        isinstance(skip, dict) and all(isinstance(skip.get(key), str) for key in SKIP_KEYS)
        for skip in nemar["skipped_steps"]
    ):
        raise DecisionsError("record_format")
    if not isinstance(nemar.get("report", {}), dict):
        raise DecisionsError("record_format")
    if not all(
        isinstance(entry, dict)
        and isinstance(entry.get("role"), str)
        and isinstance(entry.get("location"), str)
        for entry in nemar["outputs"]
    ):
        raise DecisionsError("record_format")
    if not (
        "id" in nemar["recipe"]
        and "version" in nemar["recipe"]
        and "path" in nemar["recording"]
        and _whole(nemar["mask_grid"].get("n_samples"))
    ):
        raise DecisionsError("record_format")
    return nemar


def _record_step(step: Any) -> bool:
    """A step of ``processingSteps`` with the fields read from it, its targets each a mapping."""
    if not isinstance(step, dict) or not all(key in step for key in RECORD_STEP_KEYS):
        return False
    if not all(isinstance(step[key], dict) for key in ("parameters", "qualityMetrics")):
        return False
    targets = step.get("outputTargets")
    return isinstance(targets, list) and all(
        isinstance(target, dict) and "targetType" in target for target in targets
    )


def _from_record(
    directory: Path,
    record_path: str,
    record: dict[str, Any],
    row: Mapping[str, Any],
    kept: dict[str, Any],
) -> dict[str, Any]:
    nemar = _record_nemar(record)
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
    inline = _inline_texts(record)
    read = {role: _carried(directory, by_role[role], inline) for role in REQUIRED_ROLES}
    windows_ran = any(step["stepId"] == "bad_windows" for step in record["processingSteps"])
    flat = flat_mask_rows(record["processingSteps"])
    grid = nemar["mask_grid"]
    bad_windows: list[list[int]] | None = None
    if windows_ran or flat:
        if SAMPLEMASK_ROLE not in by_role:
            raise DecisionsError("file_missing")
        read[SAMPLEMASK_ROLE] = _carried(directory, by_role[SAMPLEMASK_ROLE], inline)
        rows = _table(read[SAMPLEMASK_ROLE], outputs.MASK_COLUMNS)
        bad_windows = _bad_windows(rows, int(grid["n_samples"]), flat, windows_ran)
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
    flat = flat_mask_rows(document["steps"])
    if document["bad_windows"] is not None or flat:
        spans = outputs.mask_order(
            [
                [start, stop, WINDOW_LABEL, WINDOW_REASON]
                for start, stop in document["bad_windows"] or []
            ]
            + flat
        )
        texts[SAMPLEMASK_ROLE] = files.tsv_text(outputs.MASK_COLUMNS, spans)
    return texts


def verify(document: Mapping[str, Any]) -> None:
    """Hold a document to itself: its keys and format, the recording it names, its row, and for a
    succeeded recording each file rendered again from its content against the size and SHA-256 it
    lists (``content_digest``), its bad windows on its mask grid (``bad_windows``), and the shapes
    replay reads (``format``). Refused with ``DecisionsError``."""
    if not isinstance(document, Mapping) or tuple(sorted(document)) != tuple(sorted(KEYS)):
        raise DecisionsError("format")
    if document["format"] != FORMAT:
        raise DecisionsError("format")
    recording = document["recording"]
    if not (
        isinstance(recording, Mapping)
        and _text(recording.get("path"))
        and (recording.get("datatype") is None or isinstance(recording.get("datatype"), str))
    ):
        raise DecisionsError("recording_format")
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
    except DecisionsError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DecisionsError("format") from error
    if set(listed) != set(texts):
        raise DecisionsError("content_digest")
    for role, text in texts.items():
        data = text.encode("utf-8")
        try:
            size, sha256 = listed[role]["size"], listed[role]["sha256"]
        except (KeyError, TypeError) as error:
            raise DecisionsError("format") from error
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise DecisionsError("content_digest")
    _hold_shapes(document)
    if document["bad_windows"] is not None:
        _hold_windows(document["bad_windows"], document["mask_grid"]["n_samples"])


# What replay reads of a succeeded recording's steps and skipped steps, by key.
STEP_KEYS = ("description", "function", "parameters", "quality", "step_id")
SKIP_KEYS = ("function", "reason", "step_id")
GRID_KEYS = ("n_samples", "profile", "rate")


def _hold_shapes(document: Mapping[str, Any]) -> None:
    """The parts of a succeeded recording's document that no file digest covers, or that replay
    reads by key, in the shape the floor writes them (``format``): the mask grid, the steps, the
    skipped steps, the rules, the inputs, the channel table (exactly its columns, each text or
    null), the filters' drift and line-noise blocks (each excess null or a finite number) and the
    metrics' good channels and samples."""
    grid = document["mask_grid"]
    if not (
        isinstance(grid, Mapping)
        and tuple(sorted(grid)) == GRID_KEYS
        and _whole(grid["n_samples"])
        and grid["n_samples"] > 0
        and isinstance(grid["rate"], float)
        and grid["profile"] in outputs.PROFILES
    ):
        raise DecisionsError("format")
    steps = document["steps"]
    if not isinstance(steps, list) or not all(
        isinstance(step, Mapping)
        and tuple(sorted(step)) == STEP_KEYS
        and all(_text(step[key]) for key in ("step_id", "function"))
        and isinstance(step["description"], str)
        and all(isinstance(step[key], Mapping) for key in ("parameters", "quality"))
        for step in steps
    ):
        raise DecisionsError("format")
    skipped = document["skipped_steps"]
    if not isinstance(skipped, list) or not all(
        isinstance(skip, Mapping)
        and tuple(sorted(skip)) == SKIP_KEYS
        and all(_text(skip[key]) for key in SKIP_KEYS)
        for skip in skipped
    ):
        raise DecisionsError("format")
    rules, inputs = document["rules"], document["inputs"]
    if not isinstance(rules, list) or not all(_text(rule) for rule in rules):
        raise DecisionsError("format")
    if not isinstance(inputs, list) or not all(isinstance(entry, Mapping) for entry in inputs):
        raise DecisionsError("format")
    rows = document["channels"]
    if not isinstance(rows, list) or not all(
        isinstance(row, Mapping)
        and tuple(sorted(row)) == tuple(sorted(outputs.CHANNEL_COLUMNS))
        and all(value is None or isinstance(value, str) for value in row.values())
        for row in rows
    ):
        raise DecisionsError("format")
    line_noise = document["filters"].get("lineNoise")
    if "drift" not in document["filters"] or not isinstance(line_noise, Mapping):
        raise DecisionsError("format")
    for key in ("beforeDb", "afterDb"):
        stated = line_noise.get(key)
        if not isinstance(stated, Mapping) or not all(
            str(frequency) in stated and _measure(stated[str(frequency)])
            for frequency in qc.LINE_FREQUENCIES
        ):
            raise DecisionsError("format")
    _hold_line(line_noise, document["row"])
    metrics = document["metrics"]
    channels, samples = metrics.get("channels"), metrics.get("samples", MISSING_METRIC)
    if not (
        isinstance(channels, Mapping) and _measure(channels.get("percentGood", MISSING_METRIC))
    ):
        raise DecisionsError("format")
    if samples is not None and not (
        isinstance(samples, Mapping) and _measure(samples.get("percentGood", MISSING_METRIC))
    ):
        raise DecisionsError("format")


def _hold_line(line_noise: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    """The line-noise block as the floor writes it (``pipeline.line_block``): the dataset's mains (50,
    60 or null) with a basis that agrees with it, the row's ``line_hz``; one status word of the nine;
    the rounds kept, at most the rounds fitted, with one entry per fitted round in order (kept or
    undone, ``linenoise.ROUND_KEYS``); a detail only where a bin of no power made the recording not
    measurable; and stored stages if and only if a round was kept."""
    mains, basis, status = (line_noise.get(key) for key in ("mainsHz", "mainsBasis", "status"))
    if not (isinstance(basis, str) and basis in steps.MAINS_BASES) or (mains is None) != (
        basis == steps.MAINS_BASES[-1]
    ):
        raise DecisionsError("format")
    if mains is not None and not (_whole(mains) and mains in qc.LINE_FREQUENCIES):
        raise DecisionsError("format")
    if mains != row["line_hz"]:
        raise DecisionsError("format")
    if not (isinstance(status, str) and status in steps.LINE_STATUSES):
        raise DecisionsError("format")
    fitted, kept = line_noise.get("roundsFitted"), line_noise.get("roundsKept")
    if not (isinstance(fitted, int) and isinstance(kept, int) and _whole(fitted) and _whole(kept)):
        raise DecisionsError("format")
    if not 0 <= kept <= fitted <= steps.MAX_ROUNDS:
        raise DecisionsError("format")
    rounds = line_noise.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != fitted:
        raise DecisionsError("format")
    if not all(
        isinstance(entry, Mapping)
        and tuple(sorted(entry)) == tuple(sorted(linenoise.ROUND_KEYS))
        and entry["round"] == number
        and isinstance(entry["kept"], bool)
        for number, entry in enumerate(rounds, start=1)
    ):
        raise DecisionsError("format")
    if sum(1 for entry in rounds if entry["kept"]) != kept:
        raise DecisionsError("format")
    detail = line_noise.get("detail")
    if (detail is not None and detail not in steps.LINE_NOT_MEASURABLE_DETAILS) or (
        detail is not None and status != steps.LINE_NOT_MEASURABLE
    ):
        raise DecisionsError("format")
    if "zapline" not in line_noise:
        raise DecisionsError("format")
    stored = line_noise["zapline"]
    if (stored is not None) != (status in steps.LINE_KEPT) or (kept > 0) != (stored is not None):
        raise DecisionsError("format")


# What a metric that is not there reads as (``_measure`` refuses it).
MISSING_METRIC = object()


def _measure(value: Any) -> bool:
    """A measurement as the floor records it (``determinism.rounded``): null, or a finite number."""
    if value is None:
        return True
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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


# ---- the dataset's decisions file: ``desc-nemarfloor_decisions.json`` ---------------------------

# The file ``nemar-floor`` writes at the root of its product (``Recipe.dataset_documents``): one
# document per row of the recordings table, in the table's order, each ``from_product`` for a
# recording that succeeded and ``from_row`` for one that failed or was skipped, so it is made from the
# files and rows the run wrote and cannot disagree with them.
DATASET_FORMAT = "nemar.floor-decisions-dataset.v1"
DATASET_SUFFIX = "decisions"
DATASET_KEYS = (
    "format",
    "recipe",
    "dataset",
    "engine",
    "image_digest",
    "input",
    "recordings_table",
    "recordings",
)
# The digest of the image the floor ran in, as its caller stated it (``--image-digest``), or null: what a
# recipe that starts from the floor records as the image of its parent (nemar-ica's ``floor`` lineage).
IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
TABLE_KEYS = ("location", "sha256", "size")
RECORD_SUFFIX = "signalJourney"


def for_dataset(
    directory: Path,
    label: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    recipe: Mapping[str, str],
    dataset: Mapping[str, Any],
    engine: Mapping[str, Any],
    input_kind: str,
    table: Mapping[str, Any],
    image_digest: str | None = None,
) -> dict[str, Any]:
    """The dataset's decisions file from a product in ``directory``: every row of its recordings table
    (``rows``, typed, in the table's order), each recording's document read from the files the run
    wrote under its ``label``. ``recipe`` is the run's ``{"id", "version"}``, ``dataset`` its
    ``{"id", "version", "source_commit"}``, ``engine`` the engine stamp (its ``package`` and
    ``version`` are kept), ``image_digest`` the image the run stated it ran in (or None),
    ``input_kind`` what it read (``bids`` or ``zarr``) and ``table`` the
    recordings table's ``location``, ``sha256`` and ``size``. A recording whose files disagree with
    its row or record is refused (``DecisionsError``), and so is the whole file."""
    documents = []
    for typed in rows:
        row = untexted(typed)
        if row.get("status") == SUCCEEDED:
            record_path = naming.product_path(row["path"], label, RECORD_SUFFIX, "json")
            document = from_product(directory, record_path, row)
            if document["recipe"] != dict(recipe):
                raise DecisionsError("recipe")
        else:
            document = from_row(row)
        documents.append(document)
    found = {
        "format": DATASET_FORMAT,
        "recipe": {"id": recipe["id"], "version": recipe["version"]},
        "dataset": {key: dataset.get(key) for key in ("id", "version", "source_commit")},
        "engine": {"package": engine["package"], "version": engine["version"]},
        "image_digest": image_digest,
        "input": input_kind,
        "recordings_table": {key: table[key] for key in TABLE_KEYS},
        "recordings": documents,
    }
    verify_dataset(found)
    return found


# The table's ``text`` columns among the row keys: the table reader keeps a missing value as the word
# ``n/a`` there (``recipe.Column``), where the row the run returned held None.
TEXT_ROW_KEYS = ("code", "step", "detail")


def untexted(row: Mapping[str, Any]) -> dict[str, Any]:
    """A row read back from the table, with ``n/a`` in its text columns as the None the run wrote."""
    return {
        key: None if key in TEXT_ROW_KEYS and value == files.MISSING else value
        for key, value in row.items()
    }


HEX64 = frozenset("0123456789abcdef")


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _shape(value: Any, keys: tuple[str, ...]) -> Mapping[str, Any]:
    """``value`` as a mapping with exactly ``keys``, or ``DecisionsError("format")``."""
    if not isinstance(value, Mapping) or tuple(sorted(value)) != tuple(sorted(keys)):
        raise DecisionsError("format")
    return value


def verify_dataset(found: Mapping[str, Any]) -> None:
    """Hold a dataset's decisions file to itself: its keys and format word; the shapes of ``recipe``
    (``id`` and ``version``, text), ``engine`` (``package`` and ``version``, text), ``dataset``
    (``id``, ``version`` and ``source_commit``, text or null), ``image_digest`` (``sha256:`` and 64
    lowercase hex digits, or null) and ``recordings_table`` (``location``
    a file name beside the file, ``sha256`` 64 lowercase hex digits, ``size`` a whole number); each recording's document
    (``verify``), a succeeded one made by the file's recipe on the file's dataset; and each recording
    once (in the table's order: path order on a dataset directory, the index's order on the Zarr
    input). ``read_product`` also holds ``recordings_table`` to the table beside the file."""
    _shape(found, DATASET_KEYS)
    if found["format"] != DATASET_FORMAT or found["input"] not in ("bids", "zarr"):
        raise DecisionsError("format")
    recipe = _shape(found["recipe"], ("id", "version"))
    engine = _shape(found["engine"], ("package", "version"))
    dataset = _shape(found["dataset"], ("id", "version", "source_commit"))
    table = _shape(found["recordings_table"], TABLE_KEYS)
    if not all(_text(value) for value in (*recipe.values(), *engine.values())):
        raise DecisionsError("format")
    if not all(value is None or _text(value) for value in dataset.values()):
        raise DecisionsError("format")
    digest = found["image_digest"]
    if digest is not None and not (isinstance(digest, str) and IMAGE_DIGEST.fullmatch(digest)):
        raise DecisionsError("format")
    sha256, size = table["sha256"], table["size"]
    location = table["location"]
    if (
        not _text(location)
        or "/" in location
        or location in (".", "..")
        or not (isinstance(sha256, str) and len(sha256) == 64 and set(sha256) <= HEX64)
        or not (isinstance(size, int) and not isinstance(size, bool) and size >= 0)
    ):
        raise DecisionsError("format")
    recordings = found["recordings"]
    if not isinstance(recordings, list):
        raise DecisionsError("format")
    paths = []
    for document in recordings:
        verify(document)
        if succeeded(document):
            if document["recipe"] != recipe:
                raise DecisionsError("recipe")
            if document["dataset"] != dataset:
                raise DecisionsError("dataset")
        paths.append(document["recording"]["path"])
    if len(set(paths)) != len(paths):
        raise DecisionsError("format")


def dataset_text(found: Mapping[str, Any]) -> str:
    """The file's bytes as text: canonical JSON and one newline."""
    verify_dataset(found)
    return canonical_json(found) + "\n"


def loads_dataset(data: bytes) -> dict[str, Any]:
    """A dataset's decisions file from its bytes, refused unless the bytes are its canonical form
    (``dataset_text``) and it holds to itself (``verify_dataset``)."""
    try:
        found = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecisionsError("format") from error
    if not isinstance(found, dict) or dataset_text(found).encode("utf-8") != data:
        raise DecisionsError("format")
    return found


def read_dataset(path: Path) -> dict[str, Any]:
    return loads_dataset(path.read_bytes())


def read_product(directory: Path, label: str = "nemarfloor") -> dict[str, Any]:
    """The decisions file of the product in ``directory``, held to itself and to the recordings table
    beside it: the table's size and SHA-256 must be the ones the file names (``table_digest``)."""
    try:
        found = read_dataset(directory / naming.dataset_path(label, DATASET_SUFFIX, "json"))
    except FileNotFoundError as error:
        raise DecisionsError("file_missing") from error
    table = found["recordings_table"]
    try:
        data = (directory / table["location"]).read_bytes()
    except FileNotFoundError as error:
        raise DecisionsError("table_digest") from error
    if len(data) != table["size"] or hashlib.sha256(data).hexdigest() != table["sha256"]:
        raise DecisionsError("table_digest")
    return found


def recording_of(found: Mapping[str, Any], path: str) -> dict[str, Any]:
    """The document of the recording at ``path`` in a dataset's decisions file; ``DecisionsError``
    ``recording_absent`` when the file has none (the run did not discover it)."""
    for document in found["recordings"]:
        if document["recording"]["path"] == path:
            return document
    raise DecisionsError("recording_absent")
