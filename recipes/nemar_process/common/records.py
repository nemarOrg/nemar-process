"""signalJourney records: one per recording and one for the dataset, built from the plan and the table.

A record is data: ``build_recording_record`` turns the resolved plan (``plan.py``), the files the
recording produced (with their size and SHA-256) and the identity of the run into a document that
validates against the schema packaged with the validator; ``build_dataset_record`` does the same for the recordings
table. Both are recipe-agnostic: a recipe supplies its description, the steps of its dataset-level
record and the distributions to summarize (``recipe.py``).

What the schema cannot say goes in ``extensions.nemar`` (docs/upstream.md; signalJourney/signalJourney#7 to #9): the
checksum of every output file (``outputTargets`` has no checksum field), the identity of the run,
the engine, the plan hash, the recording's quality views (``views`` and ``views_skipped``,
neuroschema 0.6.0 declarations, ADR 0137) and its recipe metrics (``metrics``, neuroschema
``qualityMetric`` objects whose producer is the recipe). The PyPI validator checks neither timestamps nor non-finite
numbers nor references, and knows nothing of views or metrics, so ``check`` does (``TIMESTAMP``; the
writer refuses NaN; ``references_problems``; ``views_problems``; ``metrics_problems``).

A record can carry a file's exact text itself, as an ``inlineData`` output target of the step that
wrote the file (``InlineTarget``): the floor's record carries its decisions that way and is their
canonical form, the files being projections of the same text. ``inline_problems`` holds each such
block to its file: UTF-8 text, on the step of a file target of the same location, whose bytes are the
size and SHA-256 the ``outputs`` entry of that file states.
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nemar_process.common import build, contract, files, naming, views
from nemar_process.common import plan as plans
from nemar_process.common.determinism import canonical_json, rounded, utc_now
from nemar_process.common.errors import TIME_BUDGET
from nemar_process.common.io import Recording
from nemar_process.common.recipe import BARE_METRIC_RE, Recipe, RecipeInfo, RecipeMetric, RunContext

SJ_VERSION = "0.1.0"
SCHEMA_VERSION = "0.1.0"
IN_MEMORY_FORMAT = "EEGLAB EEG dict (float64)"

# The date-time format the PyPI validator does not check (signalJourney/signalJourney#9).
TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")

# The dataset record is at most 256 KB; rows are added while it stays at or under the budget, and
# the rest live only in the table file. Both caps are deterministic.
RECORD_BYTES_LIMIT = 262_144
RECORD_BYTES_BUDGET = 200_000
REPORT_RECORDS_CAP = 200
# The most plan variants the dataset record lists in ``plan_hashes``: the most frequent first (ties by
# hash), the rest counted in ``plan_hashes_truncated``, so the record does not grow with the recordings.
PLAN_HASHES_CAP = 200

# The most bytes of one recording's record (4 MiB). nemar-cli reads a recording's record at most this far
# (``QUALITY_RECORD_MAX_BYTES`` in its ``shared/contract/quality-route.ts``, the same 4 MiB as one view
# file) and refuses a longer one as ``record_too_large``; ``tests/contract/test_progress_drift.py`` holds
# the two equal at the pin. The floor's record carries its decisions inline and grows with the bad
# windows, so its writer refuses a record over the limit (``RECORD_TOO_LARGE``) rather than write one
# nemar-cli would not read; nothing of the recording is kept, and no block is dropped to make it fit.
RECORDING_RECORD_BYTES_LIMIT = 4 * 1024 * 1024
RECORD_TOO_LARGE = "record_too_large"


@dataclass(frozen=True)
class FileTarget:
    """A file a step produced: where it is (relative to the product root) and what it is."""

    step_id: str
    location: str
    format: str
    description: str


@dataclass(frozen=True)
class InlineTarget:
    """A file's exact text, carried in the record on the step that produced the file.

    It becomes an output target ``{"targetType": "inlineData", "description", "location", "data",
    "encoding": "utf-8", "formatDescription"}`` placed after that step's file targets: ``data`` is
    the file's whole text, so its UTF-8 bytes are the file's bytes (``inline_problems``), and
    ``location`` names the file target it is the text of.
    """

    step_id: str
    location: str
    description: str
    format_description: str
    text: str


INLINE = "inlineData"
INLINE_ENCODING = "utf-8"


def output_entry(root: Path, location: str, role: str, **optional: Any) -> dict[str, Any]:
    """An ``extensions.nemar.outputs`` entry: the size and SHA-256 of the bytes on disk.

    The optional keys (``shape``, ``dtype``, ``rowLabels``, ``columnLabels``, ``encoding``) are for
    matrices; a key whose value is None is left out.
    """
    size, digest = files.size_and_sha256(root / location)
    entry = {"location": location, "role": role, "size": size, "sha256": digest}
    entry.update({key: value for key, value in optional.items() if value is not None})
    return entry


def _in_memory(step: plans.PlanStep) -> str:
    return "EEG working copy after {}".format(step.step_id)


def plan_step(plan: plans.Plan, step_id: str) -> plans.PlanStep:
    """The executed step ``step_id`` of ``plan``."""
    return next(step for step in plan.steps if step.step_id == step_id)


def _processing_steps(
    plan: plans.Plan,
    recording: Recording,
    label: str,
    file_targets: Sequence[FileTarget],
    inline_targets: Sequence[InlineTarget] = (),
) -> list[dict[str, Any]]:
    entities = naming.product_entities(recording.path, label)
    steps: list[dict[str, Any]] = []
    previous: plans.PlanStep | None = None
    for step in plan.steps:
        sources: list[dict[str, Any]]
        if previous is None:
            sources = [
                {
                    "sourceType": "file",
                    "location": recording.path,
                    "format": recording.format.upper(),
                    "entityLabels": dict(recording.entities),
                }
            ]
        else:
            # the step just before, or the earlier step whose working copy this one takes
            read = previous if step.reads is None else plan_step(plan, step.reads)
            sources = [
                {
                    "sourceType": "previousStepOutput",
                    "stepId": read.step_id,
                    "outputId": _in_memory(read),
                }
            ]
        targets: list[dict[str, Any]] = [
            {"targetType": "in-memory", "description": _in_memory(step), "format": IN_MEMORY_FORMAT}
        ]
        targets += [
            {
                "targetType": "file",
                "description": target.description,
                "location": target.location,
                "format": target.format,
                "entityLabels": dict(entities),
            }
            for target in file_targets
            if target.step_id == step.step_id
        ]
        targets += [
            {
                "targetType": INLINE,
                "description": target.description,
                "location": target.location,
                "data": target.text,
                "encoding": INLINE_ENCODING,
                "formatDescription": target.format_description,
            }
            for target in inline_targets
            if target.step_id == step.step_id
        ]
        entry: dict[str, Any] = {
            "stepId": step.step_id,
            "name": step.function,
            "description": step.description,
            "software": step.software
            if step.software is not None
            else plans.software_of(step.function),
            "parameters": step.parameters,
            "inputSources": sources,
            "outputTargets": targets,
            "executionDateTime": step.executed_at,
            "qualityMetrics": step.quality,
        }
        if previous is not None:
            entry["dependsOn"] = [previous.step_id if step.reads is None else step.reads]
        steps.append(entry)
        previous = step
    return steps


def provenance() -> tuple[dict[str, Any], str | None]:
    """What ``extensions.nemar`` says about the build: its ``process`` block and the image's tag.

    Read from the image's build file and flavor file (``common/build.py``), so the version, the commit
    and the tag are the image's own and never an argument a caller can give.
    """
    info, tag = build.image_provenance()
    return dict(info), tag


def build_recording_record(
    recipe: RecipeInfo,
    plan: plans.Plan,
    *,
    recording: Recording,
    file_targets: Sequence[FileTarget],
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    summary_metrics: dict[str, Any],
    context: RunContext,
    nemar_extra: Mapping[str, Any] | None = None,
    inline_targets: Sequence[InlineTarget] = (),
) -> dict[str, Any]:
    """The per-recording record: the plan as executed, its hash, and what was read and written.

    ``inline_targets`` are files whose exact text the record carries (``InlineTarget``), each on
    the step of its file target; ``inline_problems`` holds them to ``outputs``.

    ``nemar_extra`` are keys a recipe adds to ``extensions.nemar`` (where a remote input came from);
    one the record already has is refused, and so is ``plugins``: the plugins' entries come from the
    plan (``Plan.plugin_outcomes``), the same place as the identities its hash holds, and are written
    only when a plugin ran or was skipped.
    """
    if "plugins" in (nemar_extra or {}):
        raise ValueError("plugins is written from the plan, never given")
    identity = context.identity
    process, tag = provenance()
    record = {
        "sj_version": SJ_VERSION,
        "schema_version": SCHEMA_VERSION,
        "description": recipe.recording_description,
        "pipelineInfo": {
            "name": recipe.id,
            "description": recipe.pipeline_description,
            "version": recipe.version,
            "pipelineType": recipe.pipeline_type,
            "executionDate": utc_now(),
        },
        "processingSteps": _processing_steps(
            plan, recording, recipe.label, file_targets, inline_targets
        ),
        "summaryMetrics": summary_metrics,
        "extensions": {
            "nemar": {
                "profile": "recording",
                "recipe": {"id": recipe.id, "version": recipe.version},
                "dataset": {
                    "id": identity.dataset_id,
                    "version": identity.dataset_version,
                    "source_commit": identity.source_commit,
                },
                "recording": {
                    "path": recording.path,
                    "datatype": "eeg",
                    "format": recording.format,
                },
                "inputs": inputs,
                "engine": context.engine,
                "process": process,
                "image": {"digest": identity.image_digest, "tag": tag},
                "seeds": context.seeds,
                "rules": plan.rules,
                "skipped_steps": plan.skipped,
                "plan_hash": plan.hash(),
                "outputs": outputs,
                "run_id": identity.run_id,
            }
        },
    }
    if plan.plugin_outcomes:
        record["extensions"]["nemar"]["plugins"] = [dict(e) for e in plan.plugin_outcomes]
    add_extras(record["extensions"]["nemar"], nemar_extra)
    return record


def add_extras(nemar: dict[str, Any], extra: Mapping[str, Any] | None) -> None:
    """Add a recipe's keys to ``extensions.nemar``, refusing one the record already has."""
    for name, value in (extra or {}).items():
        if name in nemar:
            raise ValueError("{} is a key the record already has".format(name))
        nemar[name] = value


# The run facts of ``extensions.nemar.ica`` that depend on how many recordings the job decomposed at
# once (docs/recipes.md, "Recordings at once"): the width the recording started under, and the
# allocator limit of its fit. Records written before the runner file (``runner_facts``) held them;
# ``content_sha256`` leaves them out only so that those records keep their digests. A record written
# now holds neither: both are runner facts.
WIDTH_FACTS = ("parallel_width", "gpu_allocator_limit_mb")


def content_sha256(record: Mapping[str, Any]) -> str:
    """The SHA-256 of a record's content with the clock, the run id and the width facts left out.

    A record holds the time it was written and the id of the run (``executionDate``, every
    ``executionDateTime``, ``extensions.nemar.run_id``, and the report's start and finish). Those are
    the only things that differ between two runs of the same recipe on the same data and the same
    device, one at a time or several at once. ``WIDTH_FACTS`` under ``extensions.nemar.ica`` are left
    out too, only so that a ``nemar-ica`` record written before the runner file, which held them,
    keeps its digest; a record written now holds neither. Hashing what is left gives a record an identity that such runs share, so the recordings
    table, which carries it, is byte-identical between them. It is not the hash of the file's bytes:
    the launcher's manifest holds that.
    """
    stripped = copy.deepcopy(dict(record))
    stripped.get("pipelineInfo", {}).pop("executionDate", None)
    for step in stripped.get("processingSteps", []):
        step.pop("executionDateTime", None)
    nemar = stripped.get("extensions", {}).get("nemar", {})
    nemar.pop("run_id", None)
    for key in ("started_utc", "finished_utc"):
        nemar.get("report", {}).pop(key, None)
    ica = nemar.get("ica")
    if isinstance(ica, dict):
        for key in WIDTH_FACTS:
            ica.pop(key, None)
    return hashlib.sha256(canonical_json(stripped).encode("utf-8")).hexdigest()


# ---- checks the PyPI validator does not make ----------------------------------------------


def timestamp_problems(record: Mapping[str, Any]) -> list[str]:
    """Every timestamp in a record that is not ``YYYY-MM-DDTHH:MM:SSZ`` (UTC, to the second)."""
    found = [("pipelineInfo.executionDate", record.get("pipelineInfo", {}).get("executionDate"))]
    for step in record.get("processingSteps", []):
        if "executionDateTime" in step:
            found.append((step["stepId"] + ".executionDateTime", step["executionDateTime"]))
    report = record.get("extensions", {}).get("nemar", {}).get("report", {})
    for key in ("started_utc", "finished_utc"):
        if key in report:
            found.append(("report." + key, report[key]))
    return [
        "{} is not a UTC timestamp: {!r}".format(where, value)
        for where, value in found
        if not (isinstance(value, str) and TIMESTAMP.fullmatch(value))
    ]


def references_problems(record: Mapping[str, Any]) -> list[str]:
    """Every ``dependsOn`` and ``previousStepOutput`` that does not name an earlier step and one of
    its in-memory or file outputs (signalJourney/signalJourney#9: the validator does not resolve references)."""
    outputs: dict[str, set[str]] = {}
    problems = []
    for step in record.get("processingSteps", []):
        for name in step.get("dependsOn", []):
            if name not in outputs:
                problems.append(
                    "{} depends on {}, which is not an earlier step".format(step["stepId"], name)
                )
        for source in step.get("inputSources", []):
            if source.get("sourceType") != "previousStepOutput":
                continue
            if source.get("outputId") not in outputs.get(source.get("stepId"), set()):
                problems.append(
                    "{} reads {!r} of {}, which is not one of its outputs".format(
                        step["stepId"], source.get("outputId"), source.get("stepId")
                    )
                )
        outputs[step["stepId"]] = {t["description"] for t in step.get("outputTargets", [])}
    return problems


def _view_targets(declaration: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The files a declaration names: its data entries and its file inputs."""
    named: list[Mapping[str, Any]] = list(declaration.get("data", []))
    named += [item["file"] for item in declaration.get("inputs", []) if "file" in item]
    return named


def views_problems(record: Mapping[str, Any]) -> list[str]:
    """What is wrong with a record's views (ADR 0137), or nothing when it declares none.

    ``views`` and ``views_skipped`` are lists of at most 32; each declaration is valid against the
    bundle's ``view.schema.json#/$defs/view`` and is a recording view (no ``scope``), each skipped view
    against ``dataQuality``'s ``viewSkipped``; the record checks pass (``views.record_findings``: unique
    keys, a recipe source that is the record's recipe); and every file a view names is a file output of
    a step of the record (``outputTargets``) whose ``extensions.nemar.outputs`` entry has the declared
    size and SHA-256, so a declaration never names bytes the product does not hold.
    """
    nemar = record.get("extensions", {}).get("nemar", {})
    if "views" not in nemar and "views_skipped" not in nemar:
        return []
    declared, skipped = nemar.get("views"), nemar.get("views_skipped", [])
    if not isinstance(declared, list) or len(declared) > views.MAX_VIEWS:
        return ["views is not a list of at most {}".format(views.MAX_VIEWS)]
    if not isinstance(skipped, list) or len(skipped) > views.MAX_VIEWS:
        return ["views_skipped is not a list of at most {}".format(views.MAX_VIEWS)]
    problems: list[str] = []
    validator = views.contract.bundle_validator(views.VIEW_SKIPPED_ID)
    for index, item in enumerate(skipped):
        if not validator.is_valid(item):
            problems.append("views_skipped[{}] is not a skipped view".format(index))
    for index, declaration in enumerate(declared):
        if views.declaration_errors(declaration) or "scope" in declaration:
            problems.append("views[{}] is not a valid recording view".format(index))
    if problems:
        return problems
    recipe = nemar.get("recipe", {}).get("id")
    for finding in views.record_findings(recipe, {"views": declared, "views_skipped": skipped}):
        problems.append("{} at {}".format(finding["word"], finding["at"]))
    targets = {
        target.get("location")
        for step in record.get("processingSteps", [])
        for target in step.get("outputTargets", [])
        if target.get("targetType") == "file"
    }
    written = {
        entry["location"]: (entry["size"], entry["sha256"]) for entry in nemar.get("outputs", [])
    }
    for index, declaration in enumerate(declared):
        for target in _view_targets(declaration):
            location = target["location"]
            if location not in targets:
                problems.append("views[{}] names {}, no step's output".format(index, location))
            elif written.get(location) != (target["size"], target["sha256"]):
                problems.append("views[{}] names {} with other bytes".format(index, location))
    return problems


def inline_problems(record: Mapping[str, Any]) -> list[str]:
    """What is wrong with the files a record carries inline (``InlineTarget``), or nothing.

    Each ``inlineData`` target is UTF-8 text (``data`` a string, ``encoding`` ``utf-8``), names by
    ``location`` a file target of its own step, is the only block that names it, and its bytes have
    the size and SHA-256 that file's ``extensions.nemar.outputs`` entry states, so the block and the
    file are the same bytes and neither can change without the other.
    """
    nemar = record.get("extensions", {}).get("nemar", {})
    written = {
        entry.get("location"): (entry.get("size"), entry.get("sha256"))
        for entry in nemar.get("outputs", [])
        if isinstance(entry, Mapping)
    }
    problems: list[str] = []
    seen: set[Any] = set()
    for step in record.get("processingSteps", []):
        targets = [t for t in step.get("outputTargets", []) if isinstance(t, Mapping)]
        files_here = {t.get("location") for t in targets if t.get("targetType") == "file"}
        for target in targets:
            if target.get("targetType") != INLINE:
                continue
            location, data = target.get("location"), target.get("data")
            where = "{} carries {}".format(step.get("stepId"), location)
            try:
                encoded = data.encode("utf-8") if isinstance(data, str) else None
            except UnicodeEncodeError:
                encoded = None
            if encoded is None or target.get("encoding") != INLINE_ENCODING:
                problems.append("{} as other than UTF-8 text".format(where))
            elif not isinstance(location, str) or location not in files_here:
                problems.append("{}, no file target of its step".format(where))
            elif location in seen:
                problems.append("{} a second time".format(where))
            elif written.get(location) != (len(encoded), hashlib.sha256(encoded).hexdigest()):
                problems.append("{} with other bytes than its outputs entry".format(where))
            seen.add(location)
    return problems


def problems_of(record: Mapping[str, Any], validator: Any) -> list[tuple[str, str]]:
    """Everything wrong with a record, each as (category, text): the schema, the timestamps, the
    references, the views, the metrics, the inline files, the plan hash. The category is a fixed
    word; the text can quote the record."""
    found = [
        ("schema", str(problem))
        for problem in validator.validate(dict(record), raise_exceptions=False)
    ]
    found += [("timestamp", problem) for problem in timestamp_problems(record)]
    found += [("reference", problem) for problem in references_problems(record)]
    found += [("views", problem) for problem in views_problems(record)]
    found += [("metrics", problem) for problem in metrics_problems(record)]
    found += [("inline", problem) for problem in inline_problems(record)]
    if record.get("extensions", {}).get("nemar", {}).get("profile") == "recording":
        found += [("plan_hash", problem) for problem in plans.verify(dict(record))]
    return found


def check(record: Mapping[str, Any], validator: Any) -> list[str]:
    """The text of everything wrong with a record (see ``problems_of``); empty when it is sound."""
    return [text for _, text in problems_of(record, validator)]


# ---- the dataset record -----------------------------------------------------------------------


def distribution(
    values: Sequence[float | None],
    edges: Sequence[float],
    unit: str,
    description: str | None = None,
) -> dict[str, Any]:
    """The count, min, median and max of the values, their unit, and a histogram with fixed edges.

    A value belongs to the bin ``[edge_i, edge_i+1)``; the last bin is closed; a value outside the
    edges is counted under ``underflow`` or ``overflow``, and a value that is missing (None) or not
    finite is in no bin and not in ``n``, counted under ``missing``. So ``n`` is the sum of the bins,
    ``underflow`` and ``overflow``, and min, median and max are None exactly when ``n`` is 0
    (neuroschema 0.6.0 ``dataQuality`` ``distribution``). The median is rounded to four decimals and
    kept within min and max.
    """
    present: list[float] = []
    missing = 0
    for value in values:
        if value is None or not math.isfinite(value):
            missing += 1
        else:
            present.append(value)
    counts = [0] * (len(edges) - 1)
    underflow = overflow = 0
    for value in present:
        if value < edges[0]:
            underflow += 1
        elif value > edges[-1]:
            overflow += 1
        else:
            counts[min(bisect.bisect_right(edges, value) - 1, len(counts) - 1)] += 1
    low: float | None = None
    high: float | None = None
    median: float | None = None
    if present:
        low, high = min(present), max(present)
        # rounded to four decimals, and never past the extremes the rounding could carry it over
        # (a share of 0.00004 and 0.00006 has the median 0.0001 rounded, above both)
        middle = rounded(statistics.median(present), 4)
        median = high if middle is None else min(max(middle, low), high)
    summary: dict[str, Any] = {
        "n": len(present),
        "unit": unit,
        "min": low,
        "median": median,
        "max": high,
        "histogram": {
            "edges": list(edges),
            "counts": counts,
            "underflow": underflow,
            "overflow": overflow,
            "missing": missing,
        },
    }
    if description is not None:
        summary["description"] = description
    return summary


def recipe_metrics(
    metrics: Sequence[tuple[RecipeMetric, Any]], recipe_id: str, recipe_version: str
) -> dict[str, dict[str, Any]]:
    """``extensions.nemar.metrics``: each recipe metric with its value as a neuroschema
    ``qualityMetric`` whose producer is the recipe (ADR 0137 C6).

    A value is a finite number or None (could not be computed); a bool, a text, a non-finite number
    or a value outside the metric's bounds is a fault of the recipe (``ValueError``), and so is a
    name given twice.
    """
    found: dict[str, dict[str, Any]] = {}
    for metric, value in metrics:
        if metric.name in found:
            raise ValueError("{} is given twice".format(metric.name))
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("{} is not a number".format(metric.name))
            if not math.isfinite(value):
                raise ValueError("{} is not finite".format(metric.name))
            low, high = metric.bounds if metric.bounds is not None else (None, None)
            if (low is not None and value < low) or (high is not None and value > high):
                raise ValueError("{} is outside its bounds".format(metric.name))
        entry: dict[str, Any] = {
            "value": value,
            "unit": metric.unit,
            "description": metric.description,
            "recipe": {"name": recipe_id, "version": recipe_version},
        }
        if metric.bounds is not None:
            entry["bounds"] = {"min": metric.bounds[0], "max": metric.bounds[1]}
        found[metric.name] = entry
    return found


def metrics_problems(record: Mapping[str, Any]) -> list[str]:
    """What is wrong with a record's recipe metrics (``extensions.nemar.metrics``), or nothing when
    it has none: each is a neuroschema ``qualityMetric`` under a bare name whose producer is the
    record's recipe, name and version (the record checks' ``metric_producer_mismatch`` and more)."""
    nemar = record.get("extensions", {}).get("nemar", {})
    if "metrics" not in nemar:
        return []
    metrics = nemar["metrics"]
    if not isinstance(metrics, dict):
        return ["metrics is not an object"]
    recipe = nemar.get("recipe", {})
    producer = {"name": recipe.get("id"), "version": recipe.get("version")}
    problems: list[str] = []
    for name, metric in metrics.items():
        if not isinstance(name, str) or not BARE_METRIC_RE.fullmatch(name) or len(name) > 128:
            problems.append("metric {!r} is not a bare metric name".format(name))
        elif contract.quality_metric_errors(metric):
            problems.append("metric {} is not a quality metric".format(name))
        elif metric.get("recipe") != producer:
            problems.append("metric_producer_mismatch at metrics/{}".format(name))
    return problems


def skipped_by_step(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """For each step, how many succeeded recordings skipped it for each reason."""
    found: dict[str, dict[str, int]] = {}
    for row in rows:
        if row.get("status") != "succeeded" or not row.get("skipped_steps"):
            continue
        for item in str(row["skipped_steps"]).split(","):
            step_id, _, reason = item.partition(":")
            counts = found.setdefault(step_id, {})
            counts[reason] = counts.get(reason, 0) + 1
    return {step: dict(sorted(counts.items())) for step, counts in sorted(found.items())}


def _summary(recipe: Recipe, rows: Sequence[Mapping[str, Any]], counts: Mapping[str, int]) -> dict:
    metrics: dict[str, Any] = {
        "recordingsDiscovered": counts["discovered"],
        "recordingsSucceeded": counts["succeeded"],
        "recordingsFailed": counts["failed"],
        "recordingsSkipped": counts["skipped"],
    }
    succeeded = [row for row in rows if row["status"] == "succeeded"]
    for spec in recipe.distributions:
        values = [row.get(spec.column) for row in succeeded]
        metrics[spec.name] = distribution(values, spec.edges, spec.unit, spec.description)
    return metrics


def _dataset_steps(
    recipe: Recipe, rows: Sequence[Mapping[str, Any]], identity: Any, succeeded: int
) -> list[dict[str, Any]]:
    skipped = skipped_by_step(rows)
    location = "nemar:dataset/{}@{}".format(
        identity.dataset_id or "unknown", identity.dataset_version or "unknown"
    )
    outcome = "Annotations of every recording (see the recordings table)"
    steps: list[dict[str, Any]] = []
    previous: str | None = None
    for definition in recipe.dataset_steps():
        if previous is None:
            sources = [
                {
                    "sourceType": "resource",
                    "location": location,
                    "description": "Dataset version as staged for the job",
                }
            ]
        else:
            sources = [
                {"sourceType": "previousStepOutput", "stepId": previous, "outputId": outcome}
            ]
        entry: dict[str, Any] = {
            "stepId": definition.step_id,
            "name": definition.function,
            "description": definition.description,
            "software": plans.software_of(definition.function),
            "parameters": plans.typed(definition.function, definition.parameters),
            "inputSources": sources,
            "outputTargets": [
                {"targetType": "in-memory", "description": outcome, "format": "per-recording state"}
            ],
            "qualityMetrics": {
                "recordingsSucceeded": succeeded,
                "recordingsWithStepSkipped": skipped.get(definition.step_id, {}),
            },
        }
        if previous is not None:
            entry["dependsOn"] = [previous]
        steps.append(entry)
        previous = definition.step_id
    return steps


def _row_cells(recipe: Recipe, row: Mapping[str, Any]) -> list[Any]:
    cells = []
    for column in recipe.columns:
        value = row.get(column.name)
        cells.append(files.MISSING if value is None and column.kind == "text" else value)
    return cells


def _engine_version(recipe: Recipe, engine: Mapping[str, Any], identity: Any) -> str:
    return "{}@{}/{}=={}/{}".format(
        recipe.id,
        recipe.version,
        engine["package"],
        engine["version"],
        identity.image_digest or "unknown",
    )


def build_dataset_record(
    recipe: Recipe,
    *,
    rows: Sequence[Mapping[str, Any]],
    table_info: Mapping[str, Any],
    context: RunContext,
    ignored_datatypes: Mapping[str, int],
    started_utc: str,
    finished_utc: str,
    nemar_extra: Mapping[str, Any] | None = None,
    built_by: tuple[dict[str, Any] | None, str | None] | None = None,
) -> dict[str, Any]:
    """The dataset-level record: counts, distributions, plan variants, the report envelope, rows.

    ``rows`` are the typed rows of the recordings table; ``table_info`` is the table file's
    ``location``, ``sha256`` and ``size``. The record is at most 256 KB: rows are added in path order
    while it stays within the budget and the rest are counted in ``rows_truncated``.

    ``built_by`` is the ``process`` block and the image tag of the run that made the rows, when
    that was not this process (the aggregate); None means this process made them.
    """
    identity = context.identity
    counts = {"discovered": len(rows)}
    for status in ("succeeded", "failed", "skipped"):
        counts[status] = sum(1 for row in rows if row["status"] == status)
    hashes: dict[str, int] = {}
    for row in rows:
        if row["status"] == "succeeded" and row.get("plan_hash"):
            hashes[row["plan_hash"]] = hashes.get(row["plan_hash"], 0) + 1
    problems = [row for row in rows if row["status"] != "succeeded"]
    listed = problems[:REPORT_RECORDS_CAP]
    report = {
        "process": recipe.id,
        "engine_version": _engine_version(recipe, context.engine, identity),
        "source_commit": identity.source_commit,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "discovered_count": counts["discovered"],
        "succeeded_count": counts["succeeded"],
        "failed_count": counts["failed"],
        "pending_count": sum(1 for row in rows if row["code"] == TIME_BUDGET),
        "records": [
            {
                "path": row["path"],
                "status": row["status"],
                "code": row["code"],
                "step": row.get("step") or files.MISSING,
                "reason": row.get("detail") or files.MISSING,
                "attempts": 1,
            }
            for row in listed
        ],
        "records_truncated": len(problems) - len(listed),
    }
    cells = [_row_cells(recipe, row) for row in rows]
    kept_hashes = sorted(hashes.items(), key=lambda item: (-item[1], item[0]))[:PLAN_HASHES_CAP]
    process, tag = provenance() if built_by is None else built_by
    nemar: dict[str, Any] = {
        "profile": "dataset",
        "recipe": {"id": recipe.id, "version": recipe.version},
        "dataset": {
            "id": identity.dataset_id,
            "version": identity.dataset_version,
            "source_commit": identity.source_commit,
        },
        "engine": context.engine,
        "process": process,
        "image": {"digest": identity.image_digest, "tag": tag},
        "seeds": context.seeds,
        "counts": counts,
        "plan_hashes": dict(sorted(kept_hashes)),
        "plan_hashes_truncated": len(hashes) - len(kept_hashes),
        "ignored_datatypes": dict(ignored_datatypes),
        "report": report,
        "recordings_table": {
            **{key: table_info[key] for key in ("location", "sha256", "size")},
            "columns": [column.name for column in recipe.columns],
            "rows_in_record": len(cells),
            "rows_truncated": 0,
        },
        "recordings": cells,
        "run_id": identity.run_id,
    }
    add_extras(nemar, nemar_extra)
    record: dict[str, Any] = {
        "sj_version": SJ_VERSION,
        "schema_version": SCHEMA_VERSION,
        "description": recipe.info.dataset_description,
        "pipelineInfo": {
            "name": recipe.id,
            "description": recipe.info.dataset_pipeline_description,
            "version": recipe.version,
            "pipelineType": recipe.info.pipeline_type,
            "executionDate": finished_utc,
        },
        "processingSteps": _dataset_steps(recipe, rows, identity, counts["succeeded"]),
        "summaryMetrics": _summary(recipe, rows, counts),
        "extensions": {"nemar": nemar},
    }
    _fit(record, cells)
    return record


class DatasetRecordTooLarge(ValueError):
    """The dataset record is over ``RECORD_BYTES_LIMIT`` with no row of the table in it: what the
    recipe adds to ``extensions.nemar`` (``Recipe.dataset_extras``) is too large by itself. The Zarr
    input's per-store lists once did this past about 350 stores (nemarOrg/nemar-process#163); they now
    live in ``desc-<label>_inputstores.json``, so no extra grows with the stores, and this refusal is
    the guard for one that would. The command ends with exit 1 and the line
    ``internal_error: DatasetRecordTooLarge <bytes> <limit>``, and writes no dataset record."""

    def __init__(self, size: int) -> None:
        super().__init__("{} {}".format(size, RECORD_BYTES_LIMIT))
        self.size = size


def size_of(record: Mapping[str, Any]) -> int:
    """The bytes of a record as the writer writes it (``files.json_text``, UTF-8)."""
    return len(files.json_text(record).encode("utf-8"))


def _fit(record: dict[str, Any], cells: list[list[Any]]) -> None:
    """Keep the most rows, in path order, that leave the serialized record within the budget."""
    nemar = record["extensions"]["nemar"]

    def with_rows(count: int) -> int:
        nemar["recordings"] = cells[:count]
        nemar["recordings_table"]["rows_in_record"] = count
        nemar["recordings_table"]["rows_truncated"] = len(cells) - count
        return size_of(record)

    if with_rows(len(cells)) <= RECORD_BYTES_BUDGET:
        return
    low, high = 0, len(cells)  # `low` fits, `high` does not
    while high - low > 1:
        middle = (low + high) // 2
        if with_rows(middle) <= RECORD_BYTES_BUDGET:
            low = middle
        else:
            high = middle
    if with_rows(low) > RECORD_BYTES_LIMIT:
        raise DatasetRecordTooLarge(size_of(record))
