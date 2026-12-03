"""What nemar-ica's data gate ruled out, for the agent that plans what to do with it (nemar-process#145).

The gate (``pipeline.eligibility``, the pre-check ``ica_eligibility``) skips a recording that has too
few frames for its rank (``insufficient_data``: K = frames / rank² under
``steps.MIN_FRAMES_PER_SQUARED_RANK``) or whose line noise the floor left in (``line_noise_not_removed``).
Neither is a failure: running the recording again gives the same answer. A recording with too few
frames may still be decomposed by concatenating several floor-cleaned recordings (#145); one whose line
was left in may not, because concatenating does not remove its line.

``outcome`` is the run's end when the gate ruled out everything it could try (no recording succeeded,
and every recording not skipped for its format was gated):

* ``ica_needs_concatenation`` (exit 17) when at least one of them is ``insufficient_data``: the
  dataset is for the concatenation agent, which reads the gate document;
* ``ica_line_noise_not_removed`` (exit 18) when every one is ``line_noise_not_removed``: concatenation
  does not help, so the dataset is not for that agent.

Any other mix (a recording that failed, or was skipped for another reason, beside gated ones) keeps
its exit (4 when none succeeded), and so does a run with one success (0).

``render`` writes ``desc-nemarica_datagate.json`` at the root of the product on every run (a
``DatasetDocument``, rebuilt by ``aggregate`` from the merged rows): canonical JSON, format word
``nemar.ica-data-gate.v1``, read from the recordings table's rows and the run's stored floor, never by
running anything again. ``summary`` is what the dataset record says of it (``extensions.nemar.data_gate``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nemar_process.common import naming
from nemar_process.common.determinism import canonical_json
from nemar_process.common.errors import (
    ICA_INELIGIBLE,
    INSUFFICIENT_DATA,
    LINE_NOISE_NOT_REMOVED,
    UNSUPPORTED_FORMAT,
)
from nemar_process.common.recipe import DatasetDocument, Recipe, RunContext
from nemar_process.nemar_ica import floor_source, options, steps

FORMAT = "nemar.ica-data-gate.v1"
SUFFIX = "datagate"
GATED_DETAILS = (INSUFFICIENT_DATA, LINE_NOISE_NOT_REMOVED)
NEEDS_CONCATENATION = "ica_needs_concatenation"
LINE_NOISE_LEFT = "ica_line_noise_not_removed"
OUTCOMES = (NEEDS_CONCATENATION, LINE_NOISE_LEFT)
# Onton and Makeig's ideal, beside the gate's minimum (the owner's ruling of 2026-12-01)
IDEAL_FRAMES_PER_SQUARED_RANK = 30.0


def gated(row: Mapping[str, Any]) -> bool:
    return row.get("code") == ICA_INELIGIBLE and row.get("detail") in GATED_DETAILS


def outcome(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """The run's gated end, or None when the run ends as it otherwise would (module docstring)."""
    tried = [row for row in rows if row.get("code") != UNSUPPORTED_FORMAT]
    if not tried or any(row.get("status") == "succeeded" for row in rows):
        return None
    if not all(gated(row) for row in tried):
        return None
    if any(row["detail"] == INSUFFICIENT_DATA for row in tried):
        return NEEDS_CONCATENATION
    return LINE_NOISE_LEFT


def frames_needed(frames: int, rank: int) -> int:
    """The frames a recording of this rank lacks to reach the gate's K, zero when it has them."""
    return max(0, math.ceil(steps.MIN_FRAMES_PER_SQUARED_RANK * rank * rank) - frames)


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
        "decisions_file_sha256": stored.sha256,
        "path": path,
        "record_content_sha256": record.get("content_sha256"),
        "plan_hash": document.get("plan_hash"),
    }


def _floor_facts(context: RunContext) -> dict[str, Any] | None:
    if "ica_engine" not in context.options:  # a merge: it ran no recording and states no floor
        return None
    stored = context.options.get(options.FLOOR_DECISIONS.name)
    return floor_source.in_job_facts() if stored is None else stored.facts()


def _pooled(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The ``insufficient_data`` recordings concatenated: their frames, their ranks and the K the
    whole would reach at the smallest and the largest of them (a concatenation's common rank is at
    most the smallest, when it keeps the channels good in all)."""
    pool = [entry for entry in entries if entry["detail"] == INSUFFICIENT_DATA]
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


def document(rows: Sequence[Mapping[str, Any]], context: RunContext) -> dict[str, Any]:
    """The gate document of a run's rows, in the table's order."""
    stored = context.options.get(options.FLOOR_DECISIONS.name)
    entries = []
    for row in rows:
        if not gated(row):
            continue
        frames, rank = int(row["frames"]), int(row["rank"])
        entries.append(
            {
                "path": row["path"],
                "detail": row["detail"],
                "n_good_channels": row["n_good_channels"],
                "frames": frames,
                "rank": rank,
                "frames_per_squared_rank": row["frames_per_squared_rank"],
                "frames_needed": frames_needed(frames, rank),
                "floor": _floor_of(stored, row["path"]),
            }
        )
    return {
        "format": FORMAT,
        "outcome": outcome(rows),
        "min_frames_per_squared_rank": steps.MIN_FRAMES_PER_SQUARED_RANK,
        "ideal_frames_per_squared_rank": IDEAL_FRAMES_PER_SQUARED_RANK,
        "floor": _floor_facts(context),
        "recordings": entries,
        "pooled": _pooled(entries),
    }


def render(
    recipe: Recipe,
    out: Path,
    rows: Sequence[Mapping[str, Any]],
    context: RunContext,
    table_info: Mapping[str, Any],
) -> str:
    return canonical_json(document(rows, context)) + "\n"


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the dataset record says of the gate (``extensions.nemar.data_gate``)."""
    counts = dict.fromkeys(GATED_DETAILS, 0)
    for row in rows:
        if gated(row):
            counts[row["detail"]] += 1
    return {
        "outcome": outcome(rows),
        **counts,
        "document": naming.dataset_path(naming.label(steps.RECIPE_ID), SUFFIX, "json"),
    }


DOCUMENT = DatasetDocument(SUFFIX, "json", render)
