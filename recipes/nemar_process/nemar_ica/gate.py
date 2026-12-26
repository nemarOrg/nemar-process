"""What nemar-ica's data gate ruled out and what it warned of, for the step that plans what to do next
(nemarOrg/nemar-process#145).

The gate (``pipeline.eligibility``, the pre-check ``ica_eligibility``) skips a recording whose rank is
under ``steps.MIN_RANK`` (``rank_too_low``) or that has too few frames for its rank
(``insufficient_data``: K = frames / rank² under ``steps.MIN_FRAMES_PER_SQUARED_RANK``). Neither is a
failure: running the recording again gives the same answer. Only ``insufficient_data`` may be helped
by concatenating several floor-cleaned recordings (#145); more frames do not raise a rank.

``outcome`` is ``ica_data_gated`` (exit 17) when no recording succeeded and the gate ruled out every
recording not skipped for its format. Any other mix (a recording that failed, or was skipped for
another reason, beside gated ones) keeps its exit (4 when none succeeded), and so does a run with one
success (0).

A recording whose line noise the floor left in (Zapline-plus does not run under 8 s) is not gated (the
owner's ruling of 2026-12-02): it is decomposed and its record warns ``line_noise_beyond_floor``
(``pipeline.line_noise_warning``), which this document and the dataset record count.

``render`` writes ``desc-nemarica_datagate.json`` at the root of the product on every run (a
``DatasetDocument``, rebuilt by ``aggregate`` from the merged product): canonical JSON, format word
``nemar.ica-data-gate.v1``, read from the recordings table's rows, the recordings' records and the run's
stored floor, never by running anything again. ``summary`` is what the dataset record says of it
(``extensions.nemar.data_gate``), read back from the document the command has just written, so the
recordings' records are read once. A record that cannot be read is ``GateRecordUnreadable``, which the
command reports as ``internal_error: DatasetDocumentRefused desc-nemarica_datagate.json <word>``; an
input's gate document a merge cannot read (``merge_inputs``) is ``GateRecordUnreadable`` with the word
``gate_document_unreadable`` and the input's position, which ``aggregate`` refuses as unusable (exit 6).

A merge (``aggregate``) runs no recording, so its document states the stored floor's lineage only when
every input states the same floor (``merge_inputs``): the floor the dataset record names, and each gated
recording's lineage as its input's gate document gives it. When the inputs disagree, or one states no
floor, the merge states none (``floor`` null) and each recording's ``floor`` is null.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nemar_process.common import naming
from nemar_process.common.determinism import canonical_json
from nemar_process.common.errors import (
    ICA_INELIGIBLE,
    INSUFFICIENT_DATA,
    RANK_TOO_LOW,
    UNSUPPORTED_FORMAT,
)
from nemar_process.common.recipe import DatasetDocument, Recipe, RunContext
from nemar_process.nemar_ica import floor_source, options, steps

FORMAT = "nemar.ica-data-gate.v1"
SUFFIX = "datagate"
LABEL = naming.label(steps.RECIPE_ID)
GATED_DETAILS = (INSUFFICIENT_DATA, RANK_TOO_LOW)
# the one detail concatenating recordings can help: more frames raise K, never a rank
CONCATENATION_HELPS = (INSUFFICIENT_DATA,)
DATA_GATED = "ica_data_gated"
OUTCOMES = (DATA_GATED,)
WARNINGS = (
    steps.LINE_NOISE_BEYOND_FLOOR,
    steps.SOURCE_NOTCHED,
    steps.MOST_ROWS_WITHOUT_UNIT,
    steps.FEW_CHANNELS_JUDGED,
    steps.LONG_SHARED_FLAT,
)
# Onton and Makeig's ideal, beside the gate's minimum (the owner's ruling of 2026-12-01)
IDEAL_FRAMES_PER_SQUARED_RANK = 30.0


def gated(row: Mapping[str, Any]) -> bool:
    return row.get("code") == ICA_INELIGIBLE and row.get("detail") in GATED_DETAILS


def outcome(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """The run's gated end, or None when the run ends as it otherwise would (module docstring)."""
    tried = [row for row in rows if row.get("code") != UNSUPPORTED_FORMAT]
    if not tried or any(row.get("status") == "succeeded" for row in rows):
        return None
    return DATA_GATED if all(gated(row) for row in tried) else None


def frames_needed(frames: int, rank: int) -> int:
    """The frames a recording of this rank lacks to reach the gate's K, zero when it has them."""
    return max(0, math.ceil(steps.MIN_FRAMES_PER_SQUARED_RANK * rank * rank) - frames)


class GateRecordUnreadable(ValueError):
    """A succeeded recording's record the gate document cannot read its warnings from: ``reason`` is
    ``record_missing`` or ``record_unreadable`` (not JSON, or no ``extensions.nemar.ica.warnings``
    list). Or, from ``merge_inputs``, an input's gate document a merge cannot read: ``reason`` is
    ``gate_document_unreadable`` and ``position`` the input's place (from 0) in what the merge was
    given, which ``aggregate`` refuses as unusable (exit 6)."""

    def __init__(self, reason: str, position: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.position = position


def warnings_of(out: Path, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The warnings of every succeeded recording's record (``extensions.nemar.ica.warnings``), each with
    the recording's path, in the table's order; ``GateRecordUnreadable`` when a record is missing or
    does not hold them."""
    found = []
    for row in rows:
        if row.get("status") != "succeeded":
            continue
        location = naming.product_path(row["path"], LABEL, "signalJourney", "json")
        try:
            text = (out / location).read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise GateRecordUnreadable("record_missing") from error
        except (OSError, UnicodeDecodeError) as error:
            raise GateRecordUnreadable("record_unreadable") from error
        try:
            warnings = json.loads(text)["extensions"]["nemar"]["ica"]["warnings"]
            if not isinstance(warnings, list) or not all(isinstance(w, dict) for w in warnings):
                raise TypeError("warnings")
        except (ValueError, KeyError, TypeError) as error:
            raise GateRecordUnreadable("record_unreadable") from error
        for warning in warnings:
            found.append({"path": row["path"], **warning})
    return found


def _floor_of(stored: floor_source.StoredFloor | None, path: str) -> dict[str, Any] | None:
    """The floor derivative a gated recording came from: its key in the stored floor's decisions file
    (the recording's path) with the floor record's content digest and plan hash; None when the floor
    ran in the job (there is no derivative) or the run's floor is not known (a merge)."""
    if stored is None or stored.found is None:
        return None
    index = stored.by_path.get(path)
    if index is None:
        return None
    document = stored.found["recordings"][index]
    record = document.get("record") or {}
    return {
        "file_sha256": stored.sha256,
        "path": path,
        "record_content_sha256": record.get("content_sha256"),
        "plan_hash": document.get("plan_hash"),
    }


def _floor_facts(context: RunContext) -> dict[str, Any] | None:
    if "ica_engine" not in context.options:  # a merge: the floor its inputs agree on, or none
        return context.merged.get(MERGED_FLOOR)
    stored = context.options.get(options.FLOOR_DECISIONS.name)
    return floor_source.in_job_facts() if stored is None else stored.facts()


MERGED_FLOOR = "floor"
MERGED_LINEAGE = "gate_floors"


def merge_inputs(inputs: Sequence[tuple[Mapping[str, Any], Path]]) -> dict[str, Any]:
    """What a merge carries over: the floor every input's dataset record states
    (``extensions.nemar.floor``), and each gated recording's lineage from its input's gate document,
    by path; nothing when the inputs disagree on the floor or one states none."""
    floors = [nemar.get("floor") for nemar, _ in inputs]
    if not floors or floors[0] is None or any(floor != floors[0] for floor in floors):
        return {}
    lineage: dict[str, Any] = {}
    for position, (_, directory) in enumerate(inputs):
        location = directory / naming.dataset_path(LABEL, SUFFIX, "json")
        # the whole document is read inside the refusal: an entry with no ``path`` or ``floor``, a
        # ``path`` that is not a string, a ``floor`` that is neither null nor an object, or a
        # ``recordings`` that is not a list, is as unreadable as a missing file
        try:
            entries = json.loads(location.read_text(encoding="utf-8"))["recordings"]
            if not isinstance(entries, list):
                raise TypeError("recordings")
            read = {entry["path"]: entry["floor"] for entry in entries}
            if not all(isinstance(path, str) for path in read):
                raise TypeError("path")
            if not all(floor is None or isinstance(floor, dict) for floor in read.values()):
                raise TypeError("floor")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise GateRecordUnreadable("gate_document_unreadable", position) from error
        lineage.update(read)
    return {MERGED_FLOOR: floors[0], MERGED_LINEAGE: lineage}


def _pooled(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The recordings concatenation can help (``insufficient_data``) taken together: their frames, their
    ranks and the K the whole would reach at the smallest and the largest of them (a concatenation's
    common rank is at most the smallest, when it keeps the channels good in all)."""
    pool = [entry for entry in entries if entry["concatenation_helps"]]
    if not pool:
        return None
    frames = sum(entry["frames"] for entry in pool)
    low = min(entry["rank"] for entry in pool)
    high = max(entry["rank"] for entry in pool)
    at_low = round(frames / (low * low), 4)
    at_high = round(frames / (high * high), 4)
    return {
        "recordings": len(pool),
        "frames": frames,
        "rank_min": low,
        "rank_max": high,
        "frames_per_squared_rank_at_rank_min": at_low,
        "frames_per_squared_rank_at_rank_max": at_high,
        "clears_min_at_rank_min": at_low >= steps.MIN_FRAMES_PER_SQUARED_RANK,
        "clears_min_at_rank_max": at_high >= steps.MIN_FRAMES_PER_SQUARED_RANK,
    }


def _counts(found: Sequence[Mapping[str, Any]], key: str, words: Sequence[str]) -> dict[str, int]:
    counts = dict.fromkeys(words, 0)
    for item in found:
        counts[item[key]] += 1
    return counts


def _candidate(ended: str | None, details: Sequence[Any]) -> bool:
    """Whether the dataset is for the concatenation step: it ended gated, and at least one of its
    recordings has a detail concatenation can help."""
    return ended is not None and any(detail in CONCATENATION_HELPS for detail in details)


def document(rows: Sequence[Mapping[str, Any]], context: RunContext, out: Path) -> dict[str, Any]:
    """The gate document of a run's product, in the table's order."""
    stored = context.options.get(options.FLOOR_DECISIONS.name)
    entries = []
    for row in rows:
        if not gated(row):
            continue
        frames, rank = int(row["frames"]), int(row["rank"])
        helps = row["detail"] in CONCATENATION_HELPS
        entries.append(
            {
                "path": row["path"],
                "detail": row["detail"],
                "concatenation_helps": helps,
                "n_good_channels": row["n_good_channels"],
                "frames": frames,
                "rank": rank,
                "frames_per_squared_rank": row.get("frames_per_squared_rank"),
                "frames_needed": frames_needed(frames, rank) if helps else None,
                "floor": (
                    _floor_of(stored, row["path"])
                    if "ica_engine" in context.options
                    else context.merged.get(MERGED_LINEAGE, {}).get(row["path"])
                ),
            }
        )
    ended = outcome(rows)
    warned = warnings_of(out, rows)
    return {
        "format": FORMAT,
        "outcome": ended,
        "concatenation_candidate": _candidate(ended, [e["detail"] for e in entries]),
        "min_rank": steps.MIN_RANK,
        "min_frames_per_squared_rank": steps.MIN_FRAMES_PER_SQUARED_RANK,
        "ideal_frames_per_squared_rank": IDEAL_FRAMES_PER_SQUARED_RANK,
        "floor": _floor_facts(context),
        "counts": _counts(entries, "detail", GATED_DETAILS),
        "recordings": entries,
        "pooled": _pooled(entries),
        "warning_counts": _counts(warned, "warning", WARNINGS),
        "warnings": warned,
    }


def render(
    recipe: Recipe,
    out: Path,
    rows: Sequence[Mapping[str, Any]],
    context: RunContext,
    table_info: Mapping[str, Any],
) -> str:
    return canonical_json(document(rows, context, out)) + "\n"


def summary(rows: Sequence[Mapping[str, Any]], out: Path) -> dict[str, Any]:
    """What the dataset record says of the gate (``extensions.nemar.data_gate``): the outcome, whether
    the dataset is for the concatenation step, the counts of each gated detail and of each warning, and
    the document's name, read from the document the command wrote just before (``render``)."""
    location = naming.dataset_path(LABEL, SUFFIX, "json")
    found = json.loads((out / location).read_text(encoding="utf-8"))
    return {
        "outcome": found["outcome"],
        "concatenation_candidate": found["concatenation_candidate"],
        **found["counts"],
        "warnings": found["warning_counts"],
        "document": location,
    }


DOCUMENT = DatasetDocument(SUFFIX, "json", render)
