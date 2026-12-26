"""The ``nemar-recipe`` command: ``run`` a recipe on a dataset directory, ``aggregate`` product
directories into one, ``version``.

    nemar-recipe run <recipe> --dataset-dir DIR [--out DIR] [--recording PATH ...]
                              [--dataset-id ID] [--dataset-version TAG] [--source-commit SHA]
                              [--image-digest sha256:HEX] [--run-id ID]
                              [the recipe's own options, e.g. --time-budget-s N]
    nemar-recipe run <recipe> --input zarr --zarr-base https://HOST --dataset-id ID
                              --dataset-version TAG --source-commit SHA [--out DIR]
                              [--recording STORE ...] [...]
    nemar-recipe aggregate <recipe> --in DIR [--in DIR ...] --out DIR [--resume] [identity options]
    nemar-recipe version

``--input bids|zarr`` says what a recipe that reads more than one input reads (default ``bids``, a
dataset directory); it is the same recipe either way (``nemar-floor``), with one set of steps, one
name and one label. A name that was a recipe of its own (``nemar-floor-zarr``) is refused, exit 2,
with the command that replaces it.

The command is an argument vector, so a launch specification names it without a shell. It reads only
``--dataset-dir`` and writes only under ``--out`` (by default ``$NEMAR_OUT/product``), and, when
``--out`` is inside ``$NEMAR_OUT``, a small progress file at ``$NEMAR_OUT/.nemar-progress/`` that the
launcher reports live progress from and that is removed when the run ends (``common/progress.py``,
ADR 0134). It opens no
network connection, with one exception: a recipe run with ``--input zarr`` (``nemar-floor``)
reads the dataset's Zarr serving copy over HTTPS from the hosts in the allowlist of
``common/zarr_hosts.py`` only (the Zarr host and, after one redirect, the data bucket), refuses
``--dataset-dir``, and holds nothing on disk. Standard error gets
one line per recording, standard output one final JSON line with the counts (for people: NEMAR never
parses a job's output); a zarr recipe's line also has ``processed``, ``too_large``,
``read_failed``, ``convert_failed`` and ``other``, which add up to the stores found.

Exit codes (the launcher records any non-zero one as ``runtime_error``, ``entry_failed``; its own
numbers 10 to 16 are not used here):

    0  the run completed and the dataset record was written, whatever the mix of outcomes
    1  internal_error: an uncaught error in the program itself (the class name only); a dataset
       document the product cannot give (the floor's decisions file) is ``internal_error:
       DatasetDocumentRefused <file> <word>`` and no dataset record is written
    2  usage; a run the recipe's options cannot serve is ``run_refused: <word>`` (nemar-ica's stored
       floor that does not match the run: ``floor_decisions_unusable``, ``floor_version_refused``,
       ``floor_engine_differs``, ``floor_dataset_differs``, ``floor_input_differs``), and nothing is
       written
    3  no_recordings: no EEG recording was found (the dataset record is still written)
    4  no_recording_succeeded: recordings were found, at least one was not skipped for its format
       (it failed, or was skipped for another reason), and none succeeded (the record is written);
       not when a recipe's data gate ruled out every such recording (17)
    5  output_unusable: ``--out`` cannot be created or written, or already holds product files, or
       the dataset record cannot be written
    6  dataset_unreadable: ``--dataset-dir`` (or an ``--in``) is missing, not a directory, or cannot
       be listed; for a zarr recipe, the serving copy was refused (``--zarr-base`` or the index's
       ``data_base`` is off the allowlist, the index cannot be read, is malformed, or was built
       from another commit than ``--source-commit``): nothing is written
    7  no_compatible_recording: recordings were found, every one was skipped for its format
       (``unsupported_format``: the recipe does not load it), and none succeeded (the record is
       written); a requested file that is not an EEG recording (a ``scans.tsv``, an ``.edf``
       outside ``eeg/``) is skipped that way too, while a requested path that is not a file is
       ``file_not_found`` and exits 4
    8  engine_unavailable: the recipe's preflight found that its engine cannot run here; this is
       decided before anything is created, so nothing is written, and no other engine is used
    9  time_budget_exhausted: ``--time-budget-s`` left recordings out (skipped, ``time_budget``); the
       dataset record is written, and the dataset is not complete
   17  ica_data_gated: none succeeded, and the recipe's data gate ruled out every recording not
       skipped for its format (nemar-ica's ``insufficient_data`` and ``rank_too_low``); the record and
       ``desc-nemarica_datagate.json`` are written (``nemar_ica/gate.py``)

Each recording runs inside one failure boundary: its files are written into a private directory
under ``--out`` and moved into place only when every file and the record exist, so a failed
recording leaves no partial files, and its row is appended to the table in every case.
``aggregate`` reads and checks every input before it writes anything, stages its output under
``--out`` and moves it into place at the end. With ``--resume`` a run of the recordings that a time
budget left out (exit 9) completes the product it continues: its rows replace the ``time_budget``
rows of the other input, and any other recording that two inputs name is still an error.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
import warnings
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from nemar_process import sj
from nemar_process.common import (
    COMMON_VERSION,
    build,
    contract,
    dataquality,
    determinism,
    files,
    io,
    naming,
    plugins,
    progress,
    records,
    runner_facts,
    table,
    termination,
    versions,
    zarr_hosts,
    zarr_input,
)
from nemar_process.common import (
    width as width_rules,
)
from nemar_process.common.errors import (
    CONVERT_FAILED,
    CUDA,
    DISK_ERROR,
    DUPLICATE_RECORDING,
    INTERNAL_ERROR,
    OUT_OF_MEMORY,
    READ_FAILED,
    TIME_BUDGET,
    TOO_LARGE,
    UNSUPPORTED_FORMAT,
    Code,
    EngineUnavailable,
    RecordingError,
    RecordingSkipped,
    Status,
    is_cuda_out_of_memory,
)
from nemar_process.common.recipe import (
    DETAIL_RE,
    INPUTS,
    INVALID_DETAIL,
    INVALID_STEP,
    STEP_RE,
    Identity,
    Option,
    PrepareRefused,
    Recipe,
    RunContext,
    RunRefused,
)
from nemar_process.recipes import REGISTRY, RETIRED

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_NO_RECORDINGS = 3
EXIT_NONE_SUCCEEDED = 4
EXIT_OUTPUT_UNUSABLE = 5
EXIT_DATASET_UNREADABLE = 6
EXIT_NO_COMPATIBLE = 7
EXIT_ENGINE_UNAVAILABLE = 8
EXIT_TIME_BUDGET = 9
# A recipe's data gate ruled out every recording it could try (``Recipe.data_gate``): nemar-ica's
# ``gate.outcome``. Past the launcher's own 10 to 16, which the entry never uses.
EXIT_ICA_DATA_GATED = 17
GATED_EXITS = {
    "ica_data_gated": EXIT_ICA_DATA_GATED,
}

# The clock the time budget reads. A module attribute so that a test sets the time by hand.
CLOCK = time.monotonic
# A recording is not started when the time spent plus this many times the slowest recording that has
# finished would pass the budget.
BUDGET_MARGIN = 1.5

PARTIAL = ".partial"
# Matched whole with ``fullmatch``: a ``$`` would accept a trailing newline.
DATASET_ID = re.compile(r"(nm|on|xx)[0-9]{6}")
DATASET_VERSION = re.compile(r"latest|v[0-9]+\.[0-9]+\.[0-9]+")
SOURCE_COMMIT = re.compile(r"[0-9a-f]{40}")
IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
RUN_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


# ---- arguments --------------------------------------------------------------------------------


def matching(pattern: re.Pattern[str], what: str):
    def parse(value: str) -> str:
        if not pattern.fullmatch(value):
            raise argparse.ArgumentTypeError("not a valid {}".format(what))
        return value

    return parse


def add_identity(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-id", type=matching(DATASET_ID, "dataset id (nm, on or xx and six digits)")
    )
    parser.add_argument(
        "--dataset-version", type=matching(DATASET_VERSION, "data-plane tag (latest or vN.N.N)")
    )
    parser.add_argument("--source-commit", type=matching(SOURCE_COMMIT, "40-digit commit hash"))
    parser.add_argument(
        "--image-digest",
        type=matching(IMAGE_DIGEST, "image digest (sha256:<64 hex>)"),
        help="the digest of the image the job runs, as the caller states it; it is recorded and "
        "not verified",
    )
    parser.add_argument("--run-id", type=matching(RUN_ID, "run id"))


def every_recipe() -> Generator[Recipe]:
    """Every registered recipe, each followed by its variants (the same recipe on another input)."""
    for recipe in REGISTRY.values():
        yield recipe
        yield from recipe.variants


def recipe_name(value: str) -> str:
    """A registered recipe, or a name that was one (which the command then answers with its
    replacement, ``main``); anything else is a usage error as a choice not offered would be."""
    if value in REGISTRY or value in RETIRED:
        return value
    raise argparse.ArgumentTypeError(
        "invalid choice: {!r} (choose from {})".format(
            value, ", ".join(repr(name) for name in sorted(REGISTRY))
        )
    )


def declared_options() -> dict[str, Option]:
    """The options of every registered recipe (and its variants), by flag. A flag two recipes declare
    is one option: declared differently, it is refused, because ``--help`` and the parsing could not
    both be true."""
    found: dict[str, Option] = {}
    for recipe in every_recipe():
        for option in recipe.options:
            if found.setdefault(option.flag, option) != option:
                raise ValueError("{} is declared twice, differently".format(option.flag))
    return found


def add_options(run: argparse.ArgumentParser) -> None:
    """Add the recipes' options to ``run``. A flag is parsed for any recipe and refused, after
    parsing, for one that does not declare it (``option_values``)."""
    for option in declared_options().values():
        run.add_argument(
            option.flag,
            dest=option.name,
            type=option.parse,
            default=None,
            choices=option.choices,
            help=option.help,
            action="append" if option.repeatable else "store",
        )


def reading(recipe: Recipe, args: argparse.Namespace, parser: argparse.ArgumentParser) -> Recipe:
    """The recipe as it reads the input ``--input`` names, or itself when none is named."""
    named = getattr(args, "input", None)
    if named is None:
        return recipe
    try:
        return recipe.reading(named)
    except ValueError as error:
        parser.error("--input {}: {}".format(named, error))


def option_values(
    recipe: Recipe, args: argparse.Namespace, parser: argparse.ArgumentParser
) -> dict[str, Any]:
    """The values of the recipe's options; a flag the recipe does not declare is a usage error."""
    for option in declared_options().values():
        if getattr(args, option.name, None) is not None and option not in recipe.options:
            parser.error("{} is not an option of {}".format(option.flag, recipe.id))
    return recipe.option_values(vars(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nemar-recipe", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="run a recipe on a dataset directory or a Zarr serving copy"
    )
    run.add_argument("recipe", type=recipe_name, metavar="recipe", help=recipe_help())
    run.add_argument(
        "--dataset-dir",
        help="the dataset (read only); required, except with --input zarr, which refuses it",
    )
    run.add_argument("--out", help="the product directory (default: $NEMAR_OUT/product)")
    run.add_argument(
        "--recording",
        action="append",
        default=[],
        help="a recording, relative to the dataset (with --input zarr: a store of the index); "
        "repeatable",
    )
    add_identity(run)
    add_options(run)
    aggregate = commands.add_parser("aggregate", help="merge product directories into one")
    aggregate.add_argument("recipe", type=recipe_name, metavar="recipe", help=recipe_help())
    aggregate.add_argument(
        "--input",
        choices=INPUTS,
        help="what the recipe's product directories were made from; only bids can be merged",
    )
    aggregate.add_argument(
        "--in",
        dest="inputs",
        action="append",
        required=True,
        help="a product directory; repeatable",
    )
    aggregate.add_argument("--out", required=True)
    aggregate.add_argument(
        "--resume",
        action="store_true",
        help="a later run of the recordings a time budget left out replaces their time_budget rows "
        "(any other recording that two inputs name is still an error)",
    )
    add_identity(aggregate)
    commands.add_parser("version", help="print the versions as one JSON line")
    commands.add_parser("manifest", help="print this image's pipeline manifest as one JSON line")
    return parser


def recipe_help() -> str:
    return "one of: {}".format(", ".join(sorted(REGISTRY)))


def identity_of(args: argparse.Namespace, dataset_dir: Path | None) -> Identity:
    """Nothing is guessed: the dataset id is the directory's name only when that is an id."""
    dataset_id = args.dataset_id
    if dataset_id is None and dataset_dir is not None and DATASET_ID.fullmatch(dataset_dir.name):
        dataset_id = dataset_dir.name
    digest = args.image_digest or os.environ.get("NEMAR_IMAGE_DIGEST") or None
    if digest is not None and not IMAGE_DIGEST.fullmatch(digest):
        raise ValueError("NEMAR_IMAGE_DIGEST is not an image digest")
    return Identity(
        dataset_id=dataset_id,
        dataset_version=args.dataset_version,
        source_commit=args.source_commit,
        image_digest=digest,
        run_id=args.run_id or str(uuid.uuid4()),
    )


# ---- outcomes ---------------------------------------------------------------------------------


def outcome_of(error: BaseException) -> tuple[Status, Code, str | None, str | None]:
    """(status, code, step, class name) for an exception a recording ended with.

    Only a class name is ever kept: a message can hold a path.
    """
    if isinstance(error, RecordingError):
        return error.status, error.code, error.step, error.detail
    if isinstance(error, MemoryError):
        return "failed", OUT_OF_MEMORY, None, type(error).__name__
    if is_cuda_out_of_memory(error):
        return "failed", OUT_OF_MEMORY, None, CUDA
    if isinstance(error, OSError):
        return "failed", DISK_ERROR, None, type(error).__name__
    return "failed", INTERNAL_ERROR, None, type(error).__name__


def row_for(
    path: str, status: Status, code: Code, step: str | None = None, detail: str | None = None
) -> dict[str, Any]:
    """The table row of a recording that did not succeed: only a class name or a fixed word as detail.

    A step that is not a step word (``STEP_RE``) is written as ``invalid_step`` and a detail that is
    not a word (``DETAIL_RE``) as ``invalid_detail``: whatever a recipe raised, the row holds only
    words a reader of the table accepts, so one recording cannot make the dataset's files unreadable
    (the floor's decisions file reads every row)."""
    if step is not None and not (isinstance(step, str) and STEP_RE.fullmatch(step)):
        step = INVALID_STEP
    if detail is not None and not (isinstance(detail, str) and DETAIL_RE.fullmatch(detail)):
        detail = INVALID_DETAIL
    return {
        "path": path,
        "datatype": "eeg",
        "status": status,
        "code": code,
        "step": step,
        "detail": detail,
    }


def with_facts(recipe: Recipe, row: dict[str, Any], error: BaseException) -> dict[str, Any]:
    """``row`` with the numbers a recording's error measured (``RecordingError.facts``) that are columns
    of the recipe's table and not one of the row's own words; anything else is left out, and a value
    that is not a finite number (or is a bool) is too, so the row stays one the table writes.
    When an over-bound recording has no rate or duration, the existing detail carries its size."""
    facts = getattr(error, "facts", None) or {}
    columns = {column.name for column in recipe.columns} - set(row)
    for name, value in facts.items():
        if name not in columns or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        row[name] = value
    if (
        "channel_samples" in facts
        and row["detail"] == "exceeds_job_memory"
        and not {"n_channels", "srate_hz", "duration_s"} <= row.keys()
    ):
        detail = f"exceeds_job_memory_channel_samples_{facts['channel_samples']}"
        if DETAIL_RE.fullmatch(detail):
            row["detail"] = detail
    return row


def report(path: str, row: dict[str, Any]) -> None:
    line = "recording={} status={} code={}".format(path, row["status"], row["code"] or "n/a")
    if row.get("step"):
        line += " step={}".format(row["step"])
    if row.get("detail"):
        line += " error={}".format(row["detail"])
    print(line, file=sys.stderr, flush=True)


# ---- the product directory --------------------------------------------------------------------


def holds_product_files(out: Path, label: str) -> bool:
    return any(
        path.is_file() and "desc-{}".format(label) in path.name
        for path in out.rglob("*")
        if PARTIAL not in path.relative_to(out).parts
    )


class OutputUnusable(Exception):
    """``--out`` cannot be used; the message says why without naming a path."""


def prepare_out(out: Path, label: str) -> None:
    """Make ``out`` ready for a product, or raise ``OutputUnusable`` (exit 5)."""
    try:
        if out.exists() and not out.is_dir():
            raise OutputUnusable("it exists and is not a directory")
        out.mkdir(parents=True, exist_ok=True)
        if holds_product_files(out, label):
            raise OutputUnusable("it already holds product files")
        probe = out / ".write-probe-{}".format(os.getpid())
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as error:
        raise OutputUnusable("it cannot be written ({})".format(type(error).__name__)) from error


def process_recording(
    recipe: Recipe,
    recording: io.Recording,
    context: RunContext,
    out: Path,
    counter: int,
) -> dict[str, Any]:
    """Run one recording inside its failure boundary and return its table row, whatever happened."""
    row, written = stage_recording(recipe, recording, context, out, counter)
    return place_recording(out, counter, recording.path, row, written)


def stage_recording(
    recipe: Recipe,
    recording: io.Recording,
    context: RunContext,
    out: Path,
    counter: int,
) -> tuple[dict[str, Any], list[str] | None]:
    """The first half of the failure boundary: run the recording into its private directory under
    ``out`` and return its row with the files to move into place, or the row of its failure and
    None (the private directory then removed). A worker of a run of several recordings at once runs
    this half; the run's own process moves the files (``place_recording``), one recording at a time."""
    private = out / PARTIAL / str(counter)
    try:
        private.mkdir(parents=True)
        product = recipe.run_recording(recording, context, private)
        # a row the table refuses is this recording's failure, found while nothing is moved yet
        table.row_text(recipe.columns, product.row)
        # the recording's runner facts, which no file of its product holds: the job's runner file
        # states them, for a recording whose row succeeded (``finalize``)
        runner_facts.note_recording(recording.path, product.runner)
        return product.row, list(product.files)
    except Exception as error:  # noqa: BLE001  one recording's failure (a MemoryError too) never ends the run
        shutil.rmtree(private, ignore_errors=True)
        return with_facts(recipe, row_for(recording.path, *outcome_of(error)), error), None
    except BaseException:  # a SIGTERM's SystemExit: nothing of the recording stays
        shutil.rmtree(private, ignore_errors=True)
        raise


def place_recording(
    out: Path, counter: int, path: str, row: dict[str, Any], written: list[str] | None
) -> dict[str, Any]:
    """The second half: move a staged recording's files into place and return its row, or the row of
    the failure to move them; the private directory is removed in every case."""
    private = out / PARTIAL / str(counter)
    try:
        if written is not None:
            files.move_into_place(private, out, written)
        return row
    except Exception as error:  # noqa: BLE001  as in stage_recording
        return row_for(path, *outcome_of(error))
    finally:
        shutil.rmtree(private, ignore_errors=True)


def work_items(
    dataset_dir: Path, requested: list[str]
) -> tuple[list[tuple[str, io.Recording | RecordingError]], set[str] | None]:
    """What the run goes through, by path, and the subjects whose other datatypes it counts.

    The items are recordings, and requested paths that are not usable (each with its error). A run
    of the whole dataset counts every other datatype (``None``); a run of some recordings counts
    those of the subjects whose first recording it has, and of the subjects with no EEG recording
    if it has the dataset's first (``io.owned_subjects``), so that runs which split a dataset
    between them, and an ``aggregate`` that adds their counts, count each file once.
    """
    discovered = io.discover(dataset_dir)
    problems: list[tuple[str, RecordingError]] = []
    owned: set[str] | None = None
    if requested:
        chosen, problems = io.select(dataset_dir, requested, discovered)
        owned = io.owned_subjects(dataset_dir, discovered, chosen)
    else:
        chosen = discovered
    items: list[tuple[str, io.Recording | RecordingError]] = [
        (recording.path, recording) for recording in chosen
    ]
    items += problems
    return sorted(items, key=lambda item: item[0]), owned


def finalize(
    recipe: Recipe,
    out: Path,
    context: RunContext,
    ignored: dict[str, int],
    started_utc: str,
    built_by: tuple[dict[str, Any] | None, str | None] | None = None,
    resumed: int | None = None,
    merged_runner: tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int, str | None]:
    """Build and write the dataset record from the table in ``out``, its dataQuality document and the
    job's runner file.

    Returns the record, how many of the recordings in the table were skipped for their format, how
    many were left out by the time budget, and the outcome of the recipe's data gate (or None),
    which with the counts in the record tell the exit code apart (``exit_for``). ``built_by`` is
    the build of the rows when they were made elsewhere (the aggregate); a run states its own. ``resumed`` is how many ``time_budget`` rows a merge
    with ``--resume`` replaced (zero when it replaced none); it is None, and the record has no such
    field, for a run and for a merge that was not asked to resume.

    The runner file (``runner_facts``) is written before the dataset record, and no file names it. A
    run's holds its one job (what this process collected, ``runner_facts.job``, with the runner
    facts the recipe's dataset extras held, taken out of them here) and the facts of its recordings
    that succeeded; a merge's (``merged_runner``) holds its inputs' jobs and their recordings' facts.
    """
    label = recipe.label
    table_path = out / naming.dataset_path(label, "recordings", "tsv")
    rows = table.read_rows(table_path, recipe.columns)
    size, digest = files.size_and_sha256(table_path)
    table_info = {"location": table_path.name, "sha256": digest, "size": size}
    if context.source is not None:
        # every store in scope has a row: a store the run did not read takes its code from it; the
        # per-store lists go to their own file, which the record names by digest
        context.source.settle(rows)
        files.write_text(
            out / naming.dataset_path(label, zarr_input.STORES_SUFFIX, "json"),
            context.source.stores_text(),
        )
    # the runner facts of the extras (nemar-ica's width plan, its thread count and its device events'
    # measurements) are taken out before anything is built from them: the runner file states them
    extras, extras_facts = runner_facts.split(
        {**recipe.dataset_extras(context), **recipe.table_extras(rows)}
    )
    write_runner_file(recipe, out, context, rows, extras_facts, merged_runner)
    written = write_dataset_documents(recipe, out, rows, context, table_info)
    if written:
        extras = {**extras, "dataset_files": written}
    # after the dataset documents: a recipe's gate summary may read its own (nemar-ica's gate
    # document), so what the recordings' records say is read once
    gate = recipe.data_gate(rows, out)
    if gate is not None:
        if gate["outcome"] is not None and gate["outcome"] not in GATED_EXITS:
            raise RuntimeError("a data gate outcome the command has no exit for")
        extras = {**extras, "data_gate": gate}
    record = records.build_dataset_record(
        recipe,
        rows=rows,
        table_info=table_info,
        context=context,
        ignored_datatypes=ignored,
        started_utc=started_utc,
        finished_utc=determinism.utc_now(),
        nemar_extra=extras,
        built_by=built_by,
    )
    if resumed is not None:  # beside pending_count, which counts the budget rows still left
        record["extensions"]["nemar"]["report"]["resumed"] = resumed
    problems = records.check(record, context.validator)
    if problems:
        raise RuntimeError("the dataset record does not pass its checks")
    # a SIGTERM whose SystemExit a callback discarded above: a run that was ended writes no record
    termination.check()
    record_path = out / naming.dataset_path(label, "signalJourney", "json")
    # both documents or neither: a dataset record says that the run ended, so it never stays without
    # its dataQuality document
    try:
        files.write_json(record_path, record)
        dataquality.write(recipe, out, record, rows)  # it names the record by digest
        # as above, for a signal during these two writes; a run signaled after this is complete
        termination.check()
    except BaseException:
        for path in (record_path, out / dataquality.path(recipe)):
            # what ended the run is raised, not what its cleanup met
            with contextlib.suppress(BaseException):
                path.unlink(missing_ok=True)
        raise
    return (
        record,
        sum(1 for row in rows if row["code"] == UNSUPPORTED_FORMAT),
        sum(1 for row in rows if row["code"] == TIME_BUDGET),
        None if gate is None else gate["outcome"],
    )


def write_runner_file(
    recipe: Recipe,
    out: Path,
    context: RunContext,
    rows: list[dict[str, Any]],
    extras_facts: dict[str, Any] | None,
    merged_runner: tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None,
) -> None:
    """Write the job's runner file (``runner_facts``): its jobs, then the facts of the recordings of the
    table that succeeded. A run is one job: the facts it collected and its dataset extras' facts at
    the dataset record's path. A merge lists its inputs' jobs (``merged_runner``), and a job of its own
    only if its extras held a fact."""
    jobs: list[dict[str, Any]]
    if merged_runner is None:
        own: dict[str, Any] | None = runner_facts.job()
        jobs, by_recording = [], runner_facts.recordings()
    else:
        own = {} if extras_facts else None
        jobs, by_recording = list(merged_runner[0]), merged_runner[1]
    if own is not None:
        if extras_facts:
            extensions: dict[str, Any] = own.setdefault("extensions", {})
            nemar: dict[str, Any] = extensions.setdefault("nemar", {})
            if set(nemar) & set(extras_facts):
                raise RuntimeError("a dataset extra states a runner fact the job already states")
            nemar.update(extras_facts)
        jobs.append({"run_id": context.identity.run_id, **own})
    succeeded = [row["path"] for row in rows if row["status"] == "succeeded"]
    content = runner_facts.document(recipe.id, recipe.version, jobs, by_recording, succeeded)
    runner_facts.write(out, recipe.label, content)


class DatasetDocumentRefused(Exception):
    """A dataset document could not be built from the product (``Recipe.dataset_documents``): the
    run ends with exit 1 and the line ``internal_error: DatasetDocumentRefused <file> <word>``, and
    no dataset record is written."""

    def __init__(self, location: str, word: str) -> None:
        super().__init__("{} {}".format(location, word))
        self.location = location
        self.word = word


def write_dataset_documents(
    recipe: Recipe,
    out: Path,
    rows: list[dict[str, Any]],
    context: RunContext,
    table_info: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Write the recipe's dataset documents (``Recipe.dataset_documents``) into ``out`` and return the
    entries the dataset record lists for them: ``role``, ``location``, ``sha256`` and ``size``. Each is
    rendered from the files already in ``out`` and the table's rows, before the record that names it."""
    entries = []
    for document in recipe.dataset_documents:
        location = naming.dataset_path(recipe.label, document.suffix, document.extension)
        try:
            text = document.render(recipe, out, rows, context, table_info)
        except ValueError as error:
            # the product contradicts itself: the reason is a fixed word (a DecisionsError's), never a
            # value, or else the class name
            reason = getattr(error, "reason", None)
            word = reason if isinstance(reason, str) else type(error).__name__
            raise DatasetDocumentRefused(location, word) from error
        files.write_text(out / location, text)
        size, digest = files.size_and_sha256(out / location)
        entries.append(
            {
                "role": "{}.{}".format(document.suffix, document.extension),
                "location": location,
                "sha256": digest,
                "size": size,
            }
        )
    return entries


def dataset_files(recipe: Recipe) -> list[str]:
    """The files at the root of a product besides its table and its record: the recipe's dataset
    documents (``write_dataset_documents``), the dataset dataQuality document
    (``common/dataquality.py``) and the runner file (``runner_facts``), which every recipe writes.
    ``run`` writes them from the table, the recordings' files and the record, and ``aggregate`` writes
    them from the merged product and its inputs' runner files and never copies an input's."""
    return [
        *(
            naming.dataset_path(recipe.label, document.suffix, document.extension)
            for document in recipe.dataset_documents
        ),
        dataquality.path(recipe),
        runner_facts.path(recipe.label),
    ]


def result_line(
    recipe: Recipe, record: dict[str, Any], word: str, extra: dict[str, int] | None = None
) -> None:
    counts = record["extensions"]["nemar"]["counts"]
    summary: dict[str, Any] = {
        "recipe": recipe.id,
        "recipe_version": recipe.version,
        "counts": counts,
        "result": word,
        **(extra or {}),
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


def exit_for(
    counts: dict[str, int], unsupported: int, unfinished: int = 0, gated: str | None = None
) -> tuple[int, str]:
    """The exit code and its word for a run, or a merge, that wrote its record.

    ``unsupported`` is how many of the recordings found were skipped for their format. When none
    succeeded and that is all of them, the recipe had nothing it could try (exit 7); one recording
    that was not skipped for its format, whatever came of it, makes the run an ordinary failure
    (exit 4). ``unfinished`` is how many the time budget left out: the dataset is not complete, so
    that is exit 9 whatever else the counts say. ``gated`` is the recipe's data gate outcome
    (``Recipe.data_gate``): when none succeeded and the gate ruled out every recording not skipped
    for its format, the run exits with that outcome's code (``GATED_EXITS``) in place of 4.
    """
    if unfinished:
        return EXIT_TIME_BUDGET, "time_budget_exhausted"
    if counts["discovered"] == 0:
        return EXIT_NO_RECORDINGS, "no_recordings"
    if counts["succeeded"] == 0:
        if unsupported == counts["discovered"]:
            return EXIT_NO_COMPATIBLE, "no_compatible_recording"
        if gated is not None:
            return GATED_EXITS[gated], gated
        return EXIT_NONE_SUCCEEDED, "no_recording_succeeded"
    return EXIT_OK, "ok"


# ---- run --------------------------------------------------------------------------------------


@contextlib.contextmanager
def quiet() -> Generator[None]:
    """eegprep logs and warns a great deal about fields it does not need; the command reports its
    own line per recording."""
    saved = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(saved)


@contextlib.contextmanager
def terminated_as_exit() -> Generator[None]:
    """A SIGTERM ends the run through ``SystemExit``, so the private directory is removed and what
    was finished stays."""
    if not hasattr(signal, "SIGTERM"):  # pragma: no cover
        yield
        return

    def terminate(*_unused: object) -> None:
        termination.received()
        sys.exit(128 + signal.SIGTERM)

    termination.reset()
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, restorable(previous))
        termination.reset()


def restorable(previous: Any) -> Any:
    """What ``signal.signal`` can be given to put a handler back: it returns None for a handler that
    was installed in C before Python started, and refuses None, so that one comes back as the default."""
    return signal.SIG_DFL if previous is None else previous


class TimeBudget:
    """The seconds a run may take, and the rule that keeps it inside them.

    A recording is not started when the time spent plus ``BUDGET_MARGIN`` times the slowest recording
    that has finished (it succeeded or failed) would pass the budget; the rule can only get stricter
    as the run goes on, so once it refuses one recording it refuses the rest. With no budget it
    permits everything.
    """

    def __init__(self, seconds: float | None) -> None:
        self.seconds = seconds
        self.started = CLOCK()
        self.slowest = 0.0

    def permits(self) -> bool:
        if self.seconds is None:
            return True
        return (CLOCK() - self.started) + BUDGET_MARGIN * self.slowest <= self.seconds

    def finished(self, took: float) -> None:
        self.slowest = max(self.slowest, took)


def frozen(options: Mapping[str, Any]) -> MappingProxyType[str, Any]:
    """A copy of the options that a recording cannot change, nor change for the next one."""
    return MappingProxyType(copy.deepcopy(dict(options)))


def zarr_arguments(
    recipe: Recipe,
    args: argparse.Namespace,
    options: Mapping[str, Any],
    parser: argparse.ArgumentParser,
) -> zarr_input.Attestation:
    """What a zarr recipe needs from the command line, or a usage error (exit 2).

    ``--dataset-dir`` is refused, and the origin, the dataset id, the version and the commit the
    caller attests are required. The attestation is checked here, before any network is used.
    """
    command = "{} --input {}".format(recipe.id, recipe.input)
    if args.dataset_dir is not None:
        parser.error(
            "--dataset-dir is not an option of {}: it reads a Zarr serving copy".format(command)
        )
    named = (
        ("--zarr-base", options.get("zarr_base")),
        ("--dataset-id", args.dataset_id),
        ("--dataset-version", args.dataset_version),
        ("--source-commit", args.source_commit),
    )
    missing = [flag for flag, value in named if value is None]
    if missing:
        parser.error("{} requires {}".format(command, ", ".join(missing)))
    try:
        return zarr_input.attest(
            args.source_commit,
            options.get("tag_commit"),
            options.get("commit_equivalence"),
            options.get("commit_delta_paths", ()),
        )
    except ValueError as error:
        parser.error(str(error))


def open_source(
    args: argparse.Namespace,
    options: Mapping[str, Any],
    attestation: zarr_input.Attestation,
    bound: int,
) -> zarr_input.ZarrSource:
    """Read the index and check it against the attestation, or raise ``SourceRefused``."""
    source = zarr_input.ZarrSource(
        options["zarr_base"],
        args.dataset_id,
        args.dataset_version,
        attestation,
        max_bytes=bound * io.PEAK_BYTES_PER_CHANNEL_SAMPLE,
    )
    source.open()
    return source


def zarr_items(
    source: zarr_input.ZarrSource, requested: list[str], parser: argparse.ArgumentParser
) -> list[tuple[str, io.Recording | RecordingError]]:
    """The stores a run goes through, by source path: every EEG store, or those ``--recording`` names."""
    try:
        stores = source.select(requested)
    except ValueError as error:
        parser.error(str(error))
    items: list[tuple[str, io.Recording | RecordingError]] = []
    for store in stores:
        if source.producible(store.path):
            items.append((store.path, source.recording(store)))
        else:  # its products could not be named: a row, and nothing written
            items.append((store.path, RecordingSkipped(UNSUPPORTED_FORMAT)))
    return items


def zarr_counts(rows: list[dict[str, Any]], discovered: int) -> dict[str, int]:
    """What the final line of a zarr recipe adds: every store is in exactly one of these counts.

    ``processed`` succeeded; ``too_large`` failed at ``record`` because its record would be over
    ``records.RECORDING_RECORD_BYTES_LIMIT``; ``read_failed`` could not be
    read; ``convert_failed`` was read and could not be turned into the floor's input; ``other`` is
    everything else (the floor's own failures and skips, running out of memory), so that the five
    add up to ``discovered``.
    """
    counts = {
        "processed": sum(1 for row in rows if row["status"] == "succeeded"),
        "too_large": sum(1 for row in rows if row["code"] == TOO_LARGE),
        "read_failed": sum(1 for row in rows if row["code"] == READ_FAILED),
        "convert_failed": sum(1 for row in rows if row["code"] == CONVERT_FAILED),
    }
    counts["other"] = discovered - sum(counts.values())
    return counts


def network_fence(recipe: Recipe) -> zarr_hosts.Fence:
    """The socket-level fence of ``zarr_hosts``: the allowlist for a recipe whose input is ``zarr``,
    and an empty one (no lookup, no connection at all) for every other recipe."""
    return zarr_hosts.fence() if recipe.input == "zarr" else zarr_hosts.Fence(hosts=())


def run_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    recipe = reading(REGISTRY[args.recipe], args, parser)
    options = option_values(recipe, args, parser)
    budget = TimeBudget(options.get("time_budget_s"))  # the clock starts here
    if args.out:
        out = Path(args.out)
    elif os.environ.get("NEMAR_OUT"):
        out = Path(os.environ["NEMAR_OUT"]) / "product"
    else:
        parser.error("--out is required when NEMAR_OUT is not set")
    attestation = None
    if recipe.input == "zarr":
        attestation = zarr_arguments(recipe, args, options, parser)
        dataset_dir = Path(".")  # nothing is read from a directory
    else:
        if args.dataset_dir is None:
            parser.error("the following arguments are required: --dataset-dir")
        dataset_dir = Path(args.dataset_dir)
        if not dataset_dir.is_dir():
            print("the dataset directory is missing or not a directory", file=sys.stderr)
            return EXIT_DATASET_UNREADABLE
    try:
        identity = identity_of(args, dataset_dir if recipe.input == "bids" else None)
        # options that must agree with the identity (nemar-ica's attested serving index and its
        # stored floor), checked before anything is created: a contradiction is the caller's, a usage
        # error; a refusal with a fixed word (``RunRefused``) is reported as that word alone
        options = recipe.bind_options(options, identity)
    except RunRefused as error:
        print("run_refused: {}".format(error.word), file=sys.stderr)
        return EXIT_USAGE
    except ValueError as error:
        parser.error(str(error))
    validator = (
        sj.validator()
    )  # built once, before anything is written: it ends the run if it fails
    with (
        determinism.pinned_threads(recipe.threads_for(options)) as threads,
        quiet(),
        terminated_as_exit(),
        network_fence(recipe),
    ):
        # before anything is created: an engine that cannot run writes nothing
        try:
            recipe.preflight(options)
        except EngineUnavailable as error:
            print("engine_unavailable: {}".format(error.reason), file=sys.stderr)
            return EXIT_ENGINE_UNAVAILABLE
        except plugins.PluginLoadError as error:
            # a pinned plugin of the image that cannot be loaded as declared: a fault of the image,
            # named by the plugin and the loader's word
            print("plugin_unloadable: {} {}".format(error.name, error.word), file=sys.stderr)
            return EXIT_INTERNAL
        # the recipe's seeds and engine fields are checked before anything is created too: a hook
        # that is refused is a fault of the recipe, named by its hook and the class of the refusal
        try:
            seeds = determinism.run_seeds(recipe.seeds)
        except Exception as error:  # noqa: BLE001
            print("seeds refused: {}".format(type(error).__name__), file=sys.stderr)
            return EXIT_INTERNAL
        try:
            engine = determinism.engine_info(recipe.engine_extra(options))
            # the thread pin, the pools and the thread variables are runner facts: the job's runner
            # file states them at the engine stamp's path, and no record does
            runner_facts.begin(
                {"extensions": {"nemar": {"engine": determinism.thread_facts(threads)}}}
            )
        except build.BuildRefused as error:
            # the build file contradicts itself: its message names the part and no path or value
            print("the build file was refused: {}".format(error), file=sys.stderr)
            return EXIT_INTERNAL
        except Exception as error:  # noqa: BLE001
            print("engine_extra refused: {}".format(type(error).__name__), file=sys.stderr)
            return EXIT_INTERNAL
        physical = width_rules.physical_memory_bytes() or 0
        memory_mib = width_rules.job_memory_mib(physical=physical)
        memory_bytes = width_rules.job_memory_bytes(physical=physical, memory_mib=memory_mib)
        bound = recipe.admitted(options, memory_bytes // width_rules.MIB)
        memory_label = "unknown" if memory_mib is None else memory_mib
        print(f"load bound channel_samples={bound} memory_mib={memory_label}", file=sys.stderr)
        source = None
        if attestation is not None:
            # the one request that is not a recording's: a serving copy that does not match what the
            # caller attests is refused here, before anything is created
            try:
                source = open_source(args, options, attestation, bound)
            except zarr_input.SourceRefused as error:
                print("the Zarr serving copy was refused: {}".format(error), file=sys.stderr)
                return EXIT_DATASET_UNREADABLE
            # a store that is not one is a usage error, found while nothing is created
            items = zarr_items(source, args.recording, parser)
            ignored = source.ignored_modalities()
        try:
            prepare_out(out, recipe.label)
        except OutputUnusable as error:
            print("the output directory cannot be used: {}".format(error), file=sys.stderr)
            return EXIT_OUTPUT_UNUSABLE
        started = determinism.utc_now()
        context = RunContext(
            dataset_dir,
            identity,
            engine,
            seeds,
            validator,
            frozen(options),
            source=source,
            max_channel_samples=bound,
            granted_mib=memory_mib,
        )
        if source is None:
            try:
                items, owned = work_items(dataset_dir, args.recording)
                ignored = io.ignored_datatypes(dataset_dir, owned)
            except OSError as error:
                print(
                    "the dataset directory cannot be read: {}".format(type(error).__name__),
                    file=sys.stderr,
                )
                return EXIT_DATASET_UNREADABLE
        seen: set[str] = set()
        table_path = out / naming.dataset_path(recipe.label, "recordings", "tsv")
        # how many recordings run at once (a recipe's ``width``: nemar-floor on the CPU, nemar-ica on
        # a GPU; one for any other), decided once from the recordings that would be run
        runnable = [
            target for _, target in items if isinstance(target, io.Recording) and target.supported
        ]
        # the serving copy's recordings are its index's stores, whose sizes the index lists
        try:
            width = recipe.width(
                context.options,
                os.environ,
                runnable if source is None else [source.index.store(r.path) for r in runnable],
                memory_mib,
                bound,
            )
        except RunRefused as error:
            print("run_refused: {}".format(error.word), file=sys.stderr)
            return EXIT_USAGE
        # the local progress file the launcher reports live progress from (ADR 0134); it stays through
        # finalize (the `finally` below) and is removed once the dataset record is written or refused
        tracker = progress.begin(recipe, out, table_path)
        try:
            try:
                with table.TableWriter(table_path, recipe.columns) as writer:
                    if tracker is not None:
                        tracker.discovered(len(items))  # every item gets exactly one row
                    # what the recipe decides from the whole dataset before any recording
                    # (``Recipe.prepare``: the floor's survey of every recording for the dataset's
                    # mains), after the progress file exists, so the run is not silent meanwhile;
                    # every recording gets it. A refusal ends the run with no table and no record
                    try:
                        context = replace(context, prepared=frozen(recipe.prepare(context)))
                    except (PrepareRefused, OSError) as error:
                        writer.close()
                        table_path.unlink(missing_ok=True)
                        word = getattr(error, "word", type(error).__name__)
                        print("prepare_refused: {}".format(word), file=sys.stderr)
                        return EXIT_DATASET_UNREADABLE
                    if width > 1:
                        try:
                            run_at_once(
                                recipe, items, context, out, width, seen, budget, writer, tracker
                            )
                        except WorkerFailed as error:
                            print(
                                "internal_error: WorkerFailed {}".format(error.word),
                                file=sys.stderr,
                            )
                            return EXIT_INTERNAL
                    else:
                        for counter, (path, target) in enumerate(items):
                            if tracker is not None:
                                tracker.started(path)
                            row = run_one(recipe, target, path, context, out, counter, seen, budget)
                            writer.append(row)
                            if tracker is not None:
                                tracker.ended()
                            report(path, row)
            except OSError as error:
                print(
                    "the table cannot be written: {}".format(type(error).__name__),
                    file=sys.stderr,
                )
                return EXIT_OUTPUT_UNUSABLE
            finally:
                shutil.rmtree(out / PARTIAL, ignore_errors=True)
            try:
                termination.check()
                record, unsupported, unfinished, gated = finalize(
                    recipe, out, context, ignored, started
                )
            except OSError as error:
                print(
                    "the dataset record cannot be written: {}".format(type(error).__name__),
                    file=sys.stderr,
                )
                return EXIT_OUTPUT_UNUSABLE
        finally:
            progress.end()
    code, word = exit_for(record["extensions"]["nemar"]["counts"], unsupported, unfinished, gated)
    extra = None
    if source is not None:
        extra = zarr_counts(
            table.read_rows(
                out / naming.dataset_path(recipe.label, "recordings", "tsv"), recipe.columns
            ),
            record["extensions"]["nemar"]["counts"]["discovered"],
        )
    result_line(recipe, record, word, extra)
    return code


def screened(
    recipe: Recipe, target: io.Recording | RecordingError, path: str, seen: set[str]
) -> dict[str, Any] | None:
    """The row of an item that is not run (not usable, not supported, a duplicate), or None for a
    recording that would be run, which is then counted as seen."""
    if isinstance(target, RecordingError):
        return row_for(path, target.status, target.code)
    if not target.supported:
        return row_for(path, "skipped", UNSUPPORTED_FORMAT)
    key = naming.product_path(target.path, recipe.label, "signalJourney", "json")
    if key in seen:
        return row_for(path, "skipped", DUPLICATE_RECORDING)
    seen.add(key)
    return None


def run_one(
    recipe: Recipe,
    target: io.Recording | RecordingError,
    path: str,
    context: RunContext,
    out: Path,
    counter: int,
    seen: set[str],
    budget: TimeBudget,
) -> dict[str, Any]:
    skipped = screened(recipe, target, path, seen)
    if skipped is not None:
        return skipped
    assert isinstance(target, io.Recording)
    if not budget.permits():  # only a recording that would have been run is held back
        return row_for(path, "skipped", TIME_BUDGET)
    began = CLOCK()
    # each recording gets its own copy of the options: nothing it does reaches the next one
    own = replace(context, options=frozen(context.options))
    row = process_recording(recipe, target, own, out, counter)
    budget.finished(CLOCK() - began)
    return row


# ---- several recordings at once ---------------------------------------------------------------

# A worker is this interpreter run with ``-c``: never ``multiprocessing``, whose ``spawn`` runs the
# parent's main script again in each child when the command was started as a script.
WORKER_CODE = "import sys; from nemar_process.cli import worker_main; worker_main(*sys.argv[1:])"
# How long a worker that was asked to stop may take before it is terminated, then killed.
STOP_WAIT_S = 30.0
KILL_WAIT_S = 5.0
WORKER_EXITED = "WorkerExited"


class WorkerFailed(Exception):
    """A worker could not start serving recordings (it ended, or reported a failure, before it was
    ready): the run ends as an internal error, naming the class the worker ended with."""

    def __init__(self, word: str) -> None:
        super().__init__(word)
        self.word = word


@dataclass(frozen=True)
class WorkerSetup:
    """What every worker of a run is given once: enough to rebuild the run's context in its own
    process (the validator is built there again; a Zarr source from the verified index the run
    read, ``zarr_input.ZarrSource.adopt``), the run's starting width and its own process id."""

    recipe_id: str
    input: str
    dataset_dir: Path
    identity: Identity
    engine: dict[str, Any]
    seeds: dict[str, Any]
    options: dict[str, Any]
    out: Path
    parent: int
    width: int
    max_channel_samples: int
    source: zarr_input.Handoff | None = None
    prepared: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    """One recording handed to a worker, with the job's width and its move to the CPU, if any."""

    counter: int
    recording: io.Recording
    width: int
    moved: str | None


def die_with_parent(parent: int) -> None:
    """A worker never outlives the run's process: on Linux the kernel sends it SIGTERM when the
    parent ends (``PR_SET_PDEATHSIG``), and a parent that is already gone ends it at once. A worker
    in the parent's process group also gets the launcher's signal."""
    if sys.platform.startswith("linux"):
        import ctypes

        with contextlib.suppress(Exception):
            ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        os._exit(128 + signal.SIGTERM)


def worker_main(task_fd: str, result_fd: str) -> None:
    """A worker process: rebuild the run's context, say it is ready, then run each recording it is
    handed in its failure boundary's first half (``stage_recording``), sending each step start and
    each result to the run's process. It pins its threads, quiets eegprep and installs the network
    fence before anything is read, as the run does, and never moves a file into the product."""
    from multiprocessing.connection import Connection

    tasks = Connection(int(task_fd), writable=False)
    results = Connection(int(result_fd), readable=False)
    setup: WorkerSetup = tasks.recv()
    die_with_parent(setup.parent)
    try:
        recipe = REGISTRY[setup.recipe_id].reading(setup.input)
        options = setup.options
        with (
            determinism.pinned_threads(recipe.threads_for(options)),
            quiet(),
            network_fence(recipe),
        ):
            recipe.preflight(options)
            source = None
            if setup.source is not None:
                source = zarr_input.ZarrSource.adopt(setup.source, setup.width)
            context = RunContext(
                setup.dataset_dir,
                setup.identity,
                setup.engine,
                setup.seeds,
                sj.validator(),
                frozen(options),
                source=source,
                prepared=frozen(setup.prepared),
                max_channel_samples=setup.max_channel_samples,
            )
            results.send(("ready",))
            while True:
                try:
                    task: Task | None = tasks.recv()
                except EOFError:
                    return  # the run's process is gone
                if task is None:
                    return
                results.send(serve(recipe, context, setup.out, task, results))
    except (Exception, SystemExit) as error:  # noqa: BLE001  the class name, never a traceback
        with contextlib.suppress(OSError):
            results.send(("fatal", type(error).__name__))


def serve(
    recipe: Recipe, context: RunContext, out: Path, task: Task, results: Any
) -> tuple[Any, ...]:
    """Run one recording in a worker: its row, the files to move, the device counts and events it
    added (``common/device.py``'s lane), which the run's process takes into the job's, for the
    serving copy what its source read (``zarr_input.ZarrSource.report``), and the recording's runner
    facts (``runner_facts.taken``), which the run's runner file states. The GPU memory torch cached
    for the fit is handed back after it, so an idle worker holds none."""
    from collections import Counter

    from nemar_process.common import device

    device.enter_lane(task.width, task.moved)
    lane = device.lane()
    counted, listed = Counter(lane.devices), len(lane.fallbacks)
    source = context.source
    mark = None if source is None else source.mark()
    progress.relay(lambda step: results.send(("step", task.counter, step)))
    try:
        own = replace(context, options=frozen(context.options))
        row, written = stage_recording(recipe, task.recording, own, out, task.counter)
    finally:
        progress.relay(None)
        device.release_after_fit()
    added = dict(lane.devices - counted)
    events = [
        {key: value for key, value in entry.items() if key not in ("width_before", "width_after")}
        for entry in lane.fallbacks[listed:]
    ]
    read = None if mark is None else source.report(task.recording.path, mark)
    facts = runner_facts.taken(task.recording.path)
    return ("done", task.counter, row, written, added, events, read, facts)


class Workers:
    """The worker processes of one run, each in the run's process group, each reached by two pipes."""

    def __init__(self, setup: WorkerSetup, size: int) -> None:
        self._setup = setup
        self._slots: list[tuple[subprocess.Popen[bytes], Any, Any] | None] = [None] * size
        self.busy: dict[int, int] = {}  # slot -> the counter of the recording it runs
        self.ready: set[int] = set()  # slots whose worker rebuilt the run's context

    def start(self) -> None:
        for slot in range(len(self._slots)):
            self._start(slot)

    def _start(self, slot: int) -> None:
        from multiprocessing.connection import Connection

        task_read, task_write = os.pipe()
        result_read, result_write = os.pipe()
        environment = dict(os.environ)
        # the worker imports what this process imports, from where it imports it
        environment["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
        try:
            process = subprocess.Popen(
                [sys.executable, "-c", WORKER_CODE, str(task_read), str(result_write)],
                pass_fds=(task_read, result_write),
                env=environment,
                stdin=subprocess.DEVNULL,
            )
        except BaseException:
            os.close(task_write)
            os.close(result_read)
            raise
        finally:
            os.close(task_read)
            os.close(result_write)
        tasks = Connection(task_write, readable=False)
        results = Connection(result_read, writable=False)
        self._slots[slot] = (process, tasks, results)
        tasks.send(self._setup)

    def live(self) -> int:
        """How many workers the run has now."""
        return sum(1 for held in self._slots if held is not None)

    def idle(self) -> int | None:
        """The first worker that runs nothing, or None."""
        for slot, held in enumerate(self._slots):
            if held is not None and slot not in self.busy:
                return slot
        return None

    def assign(self, slot: int, task: Task) -> None:
        held = self._slots[slot]
        assert held is not None
        held[1].send(task)
        self.busy[slot] = task.counter

    def receive(self) -> tuple[int, tuple[Any, ...]]:
        """The next message of any worker, with its slot; ``("exited",)`` for a worker that ended."""
        from multiprocessing.connection import wait

        by_connection: dict[Any, int] = {
            held[2]: slot for slot, held in enumerate(self._slots) if held
        }
        if not by_connection:
            raise WorkerFailed("no_worker")
        while True:
            for ready in wait(list(by_connection), timeout=1.0):
                slot = by_connection[ready]
                connection: Any = ready
                try:
                    return slot, tuple(connection.recv())
                except (EOFError, OSError):
                    return slot, ("exited",)

    def restart(self, slot: int) -> None:
        """End the worker of ``slot`` and start another in its place."""
        self._end(slot, terminate=True)
        self._start(slot)

    def retire(self, slot: int) -> None:
        """Ask the idle worker of ``slot`` to stop, wait for it, and keep its place empty."""
        held = self._slots[slot]
        if held is not None:
            with contextlib.suppress(OSError):
                held[1].send(None)
            with contextlib.suppress(subprocess.TimeoutExpired):
                held[0].wait(timeout=STOP_WAIT_S)
        self._end(slot, terminate=True)

    def shrink(self, width: int) -> None:
        """Stop idle workers until no more are left than ``width`` (the job's width after an event
        lowered it, or one on the CPU): a surplus worker holds its CUDA context, which the width's
        allocator shares no longer count. A busy one is stopped once its recording ends."""
        while self.live() > width:
            slot = self.idle()
            if slot is None:
                return
            self.retire(slot)

    def _end(self, slot: int, terminate: bool) -> None:
        held = self._slots[slot]
        self.busy.pop(slot, None)
        self.ready.discard(slot)
        if held is None:
            return
        process, tasks, results = held
        self._slots[slot] = None
        if terminate and process.poll() is None:
            process.terminate()
        for connection in (tasks, results):
            with contextlib.suppress(OSError):
                connection.close()
        try:
            process.wait(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def stop(self) -> None:
        """Ask every worker to stop, wait for it, and terminate one that does not."""
        for held in self._slots:
            if held is not None:
                with contextlib.suppress(OSError):
                    held[1].send(None)
        deadline = time.monotonic() + STOP_WAIT_S
        for held in self._slots:
            if held is not None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    held[0].wait(timeout=max(0.0, deadline - time.monotonic()))
        self.terminate()

    def terminate(self) -> None:
        """End every worker now: a run that ends, however it ends, leaves none behind."""
        for slot in range(len(self._slots)):
            self._end(slot, terminate=True)


def next_slot(running: int, width: int, idle: int | None) -> int | None:
    """The worker the next recording is handed to: none while ``running`` recordings already fill the
    job's width now (the lane's, which an event lowers, never the width the run started at), else the
    first idle worker, if any."""
    if running >= width:
        return None
    return idle


def run_at_once(
    recipe: Recipe,
    items: list[tuple[str, io.Recording | RecordingError]],
    context: RunContext,
    out: Path,
    width: int,
    seen: set[str],
    budget: TimeBudget,
    writer: table.TableWriter,
    tracker: progress.Tracker | None,
) -> None:
    """Run the items with up to ``width`` recordings at once, each in a worker process, and write the
    table as a run of one at a time does.

    Recordings are handed out in discovery order, each after the same checks as ``run_one`` (support,
    duplicate, then the time budget when it would start, measured by this process's clock from its
    start to its end). A row is written in discovery order: one that ends before an earlier
    recording's is held until the earlier ones are written. The workers stage each recording's
    files, and this process moves them into place one recording at a time; for the serving copy it
    takes in what each worker read, so that the dataset record states every byte, host and store
    digest. The progress file names the earliest started recording still running. The device events
    of the workers become the job's here (``device.Lane.take``): the width the next recordings are
    handed with (``next_slot``), the move to the CPU, and the workers kept (``Workers.shrink``).

    A worker that ends, or reports a failure, after it was ready fails the recording it ran (``failed``,
    ``internal_error``, the class or ``WorkerExited``) and is replaced, and the run goes on to its
    dataset record; one that does so before it was ready ends the run (``WorkerFailed``). Every worker
    is ended when this returns or raises.
    """
    from nemar_process.common import device

    lane = device.lane()
    lane.width = width
    runnable = sum(
        1 for _, target in items if isinstance(target, io.Recording) and target.supported
    )
    source = context.source
    setup = WorkerSetup(
        recipe_id=recipe.id,
        input=recipe.input,
        dataset_dir=context.dataset_dir,
        identity=context.identity,
        engine=dict(context.engine),
        seeds=dict(context.seeds),
        options=dict(context.options),
        out=out,
        parent=os.getpid(),
        width=width,
        max_channel_samples=context.max_channel_samples,
        source=None if source is None else source.handoff(),
        prepared=copy.deepcopy(dict(context.prepared)),
    )
    (out / PARTIAL).mkdir(parents=True, exist_ok=True)
    workers = Workers(setup, min(width, runnable))
    try:
        workers.start()
        hold: dict[int, dict[str, Any]] = {}  # rows that ended, by position, not yet written
        running: dict[int, float] = {}  # position -> when it started
        waiting: tuple[int, io.Recording] | None = None  # passed the checks, not yet started
        position = written = 0
        while written < len(items):
            while True:
                if waiting is None:
                    if position == len(items):
                        break
                    path, target = items[position]
                    skipped = screened(recipe, target, path, seen)
                    if skipped is None:
                        assert isinstance(target, io.Recording)
                        waiting = (position, target)
                    else:
                        hold[position] = skipped
                    position += 1
                    continue
                slot = next_slot(len(running), lane.width, workers.idle())
                if slot is None:
                    break
                number, recording = waiting
                waiting = None
                if not budget.permits():  # only a recording that would have been run is held back
                    hold[number] = row_for(recording.path, "skipped", TIME_BUDGET)
                    continue
                workers.assign(slot, Task(number, recording, lane.width, lane.moved))
                running[number] = CLOCK()
                if tracker is not None:
                    tracker.started(recording.path, alongside=True)
            while written in hold:
                row = hold.pop(written)
                writer.append(row)
                report(items[written][0], row)
                written += 1
            if written == len(items):
                break
            slot, message = workers.receive()
            kind = message[0]
            if kind == "ready":
                workers.ready.add(slot)
            elif kind == "step":
                _, number, step = message
                if number in running and tracker is not None:
                    tracker.step_of(items[number][0], step)
            elif kind == "done":
                _, number, row, staged, added, events, read, facts = message
                workers.busy.pop(slot, None)
                hold[number] = place_recording(out, number, items[number][0], row, staged)
                runner_facts.take(items[number][0], facts)
                budget.finished(CLOCK() - running.pop(number))
                lane.take(added, events)
                if read is not None and source is not None:
                    source.take(read)
                if tracker is not None:
                    tracker.ended(items[number][0])
                workers.shrink(lane.width)
            else:  # "exited" or "fatal": the worker is gone, or going
                word = WORKER_EXITED if kind == "exited" else str(message[1])
                if slot not in workers.ready:
                    raise WorkerFailed(word)  # it never started serving recordings
                number = workers.busy.get(slot)
                if number is not None:
                    hold[number] = row_for(items[number][0], "failed", INTERNAL_ERROR, None, word)
                    shutil.rmtree(out / PARTIAL / str(number), ignore_errors=True)
                    budget.finished(CLOCK() - running.pop(number))
                    if tracker is not None:
                        tracker.ended(items[number][0])
                if workers.live() <= lane.width:
                    workers.restart(slot)
                else:
                    workers.retire(slot)
    except BaseException:
        workers.terminate()
        raise
    workers.stop()


# ---- aggregate --------------------------------------------------------------------------------


class InputUnusable(Exception):
    """An ``--in`` directory that cannot be merged; the message says why without naming a path."""


@dataclass
class ProductInput:
    """What one ``--in`` directory holds: its table's rows, what its dataset record says, its files.

    The recipe, the engine and the seeds are what the rows were made with. The merged record states
    them from the inputs: the aggregate runs none of the steps, and may run elsewhere.
    """

    rows: list[dict[str, Any]]
    started_utc: str
    ignored: dict[str, int]
    dataset_id: str | None
    dataset_version: str | None
    source_commit: str | None
    image_digest: str | None
    image_tag: str | None
    process: (
        Any  # the nemar-process build as the record states it (checked); None if it predates it
    )
    recipe: dict[str, Any]
    engine: dict[str, Any]
    seeds: dict[str, Any]
    files: dict[str, Path]  # relative path -> where it is; neither the table nor the record
    # the dataset record's ``extensions.nemar`` and where the input is, for ``Recipe.merge_inputs``
    nemar: dict[str, Any] = field(default_factory=dict)
    directory: Path | None = None


def read_input(directory: Path, recipe: Recipe, table_name: str, record_name: str) -> ProductInput:
    """Read one product directory, or raise ``InputUnusable``.

    A directory without its dataset record is a run that did not end, and is refused with the
    rest: its table may be missing rows and its counts of other datatypes are not known.
    """
    if not directory.is_dir():
        raise InputUnusable("an input directory is missing or not a directory")
    if not (directory / table_name).is_file():
        raise InputUnusable("an input directory holds no recordings table")
    if not (directory / record_name).is_file():
        raise InputUnusable("an input directory holds no dataset record")
    try:
        rows = table.read_rows(directory / table_name, recipe.columns)
        record = json.loads((directory / record_name).read_text(encoding="utf-8"))
        nemar = record["extensions"]["nemar"]
        dataset = nemar["dataset"]
        engine = dict(nemar["engine"])
        if not all(
            isinstance(engine.get(key), str) and engine[key] for key in ("package", "version")
        ):
            # null agrees with null, and the merged record would name an engine of None
            raise ValueError("an engine stamp names a package and its version, as text")
        found = ProductInput(
            rows=rows,
            started_utc=nemar["report"]["started_utc"],
            ignored={str(name): int(count) for name, count in nemar["ignored_datatypes"].items()},
            dataset_id=dataset["id"],
            dataset_version=dataset["version"],
            source_commit=dataset["source_commit"],
            image_digest=nemar["image"]["digest"],
            image_tag=nemar["image"].get("tag"),
            process=nemar.get("process"),  # checked by build.check_recorded
            recipe={"id": nemar["recipe"]["id"], "version": nemar["recipe"]["version"]},
            engine=engine,
            seeds=dict(nemar["seeds"]),
            files={},
            nemar=nemar,
            directory=directory,
        )
        listed = sorted(directory.rglob("*"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise InputUnusable(
            "an input directory holds a table or record that cannot be read ({})".format(
                type(error).__name__
            )
        ) from error
    for path in listed:
        relative = path.relative_to(directory)
        if PARTIAL in relative.parts or relative.as_posix() in (
            table_name,
            record_name,
            *dataset_files(recipe),
        ):
            continue
        if path.is_file():
            found.files[relative.as_posix()] = path
    return found


def shared(name: str, found: list[Any]) -> Any:
    """The one value every input has for ``name``, where having none is a value like another.

    Inputs that differ cannot be merged: a value stated for rows that one of them cannot vouch for
    is a claim nobody made.
    """
    first = found[0]
    if any(value != first for value in found[1:]):
        raise InputUnusable("the inputs disagree about the {}".format(name))
    return first


def agreed(name: str, given: str | None, found: list[str | None]) -> str | None:
    """The one value the inputs have for ``name``, which the command line may confirm and not give.

    The command line is a claim about the inputs' provenance, not a source for it: a value the
    inputs do not have is refused, as is one they contradict.
    """
    value = shared(name, found)
    if given is not None and given != value:
        if value is None:
            raise InputUnusable(
                "the inputs have no {}, and the command line may not give one".format(name)
            )
        raise InputUnusable("the inputs disagree about the {}".format(name))
    return value


def agreed_identity(given: Identity, inputs: list[ProductInput]) -> Identity:
    """The identity of the merged run: what the inputs share, which no argument may contradict."""
    return Identity(
        dataset_id=agreed("dataset id", given.dataset_id, [i.dataset_id for i in inputs]),
        dataset_version=agreed(
            "dataset version", given.dataset_version, [i.dataset_version for i in inputs]
        ),
        source_commit=agreed(
            "source commit", given.source_commit, [i.source_commit for i in inputs]
        ),
        image_digest=agreed("image digest", given.image_digest, [i.image_digest for i in inputs]),
        run_id=given.run_id,
    )


class DuplicateRecording(Exception):
    """Two inputs name one recording, and no replacement the merge was asked for resolves it."""


def is_budget_row(row: Mapping[str, Any]) -> bool:
    """A recording the time budget left unstarted: the one row a later run may replace."""
    return row["status"] == "skipped" and row["code"] == TIME_BUDGET


def merge_rows(
    inputs: Sequence[ProductInput], resume: bool
) -> tuple[dict[str, dict[str, Any]], list[int]]:
    """The rows of the merged table by path, and how many rows of each input replaced a budget row.

    A recording that two inputs name is an error (``DuplicateRecording``), whichever order they were
    given in. With ``resume`` there is one exception: exactly two inputs name it and exactly one of
    the two rows is ``skipped`` with the code ``time_budget``, and then the other row is taken and
    the budget row is dropped. Two real rows, two budget rows, and a recording that three inputs
    name (the pairs could be taken in more than one order) are still errors.

    An input all of whose rows replace budget rows is a remainder. One that has recordings of its
    own as well as rows that replace, is refused (``InputUnusable``, by its position): its record
    counts the other datatypes of the cut recordings' subjects and of its own recordings' together,
    and nothing in it says which of them the product it completes did not count already.
    """
    named: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for number, item in enumerate(inputs):
        for row in item.rows:
            named.setdefault(row["path"], []).append((number, row))
    merged: dict[str, dict[str, Any]] = {}
    replaced = [0] * len(inputs)
    for path in sorted(named):
        found = named[path]
        if len(found) == 1:
            merged[path] = found[0][1]
            continue
        real = [(number, row) for number, row in found if not is_budget_row(row)]
        if not (resume and len(found) == 2 and len(real) == 1 and found[0][0] != found[1][0]):
            raise DuplicateRecording("two inputs name the same recording: {}".format(path))
        winner, merged[path] = real[0]
        replaced[winner] += 1
    for number, item in enumerate(inputs):
        if 0 < replaced[number] < len(item.rows):
            raise InputUnusable(
                "input {} holds recordings of its own as well as rows that replace budget rows: "
                "keep a remainder to the cut recordings only, and merge a run of other "
                "recordings as a separate step".format(number + 1)
            )
    return merged, replaced


def copy_file(source: Path, target: Path) -> None:
    """Copy a file; a source that cannot be read is an input problem, a target that cannot be
    written is an output problem."""
    try:
        reader = source.open("rb")
    except OSError as error:
        raise InputUnusable(
            "an input file cannot be read ({})".format(type(error).__name__)
        ) from error
    with reader:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)


def merged_facts(recipe: Recipe, inputs: Sequence[ProductInput]) -> dict[str, Any]:
    """What the recipe carries over from the inputs (``Recipe.merge_inputs``); an input it cannot read
    that from is ``InputUnusable``, with the reason's word and, when the error names one (its
    ``position`` in what the recipe was given), the input's number."""
    given = [
        (number, item.nemar, item.directory)
        for number, item in enumerate(inputs, start=1)
        if item.directory is not None
    ]
    try:
        return recipe.merge_inputs([(nemar, directory) for _, nemar, directory in given])
    except ValueError as error:
        word = getattr(error, "reason", None) or type(error).__name__
        position = getattr(error, "position", None)
        which = "an input's" if position is None else "input {}'s".format(given[position][0])
        raise InputUnusable(
            "{} dataset documents cannot be merged ({})".format(which, word)
        ) from error


def merged_runner_facts(
    recipe: Recipe, inputs: Sequence[ProductInput]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The inputs' runner files, merged: every input's jobs, in the order of their run ids (then their
    canonical text), so that the order of the inputs does not matter, and the facts of every input's
    recordings, each input's runner file read only for the recordings its own table holds as
    succeeded, so that no input's file can state facts for another input's recording. An input with no
    directory, without a runner file, or with one that is not of this recipe version, is
    ``InputUnusable``, by its number."""
    jobs: list[dict[str, Any]] = []
    by_recording: dict[str, dict[str, Any]] = {}
    for number, item in enumerate(inputs, start=1):
        if item.directory is None:
            raise InputUnusable("input {} has no directory".format(number))
        try:
            found = runner_facts.read(
                item.directory / runner_facts.path(recipe.label), recipe.id, recipe.version
            )
        except FileNotFoundError as error:
            raise InputUnusable("input {} holds no runner file".format(number)) from error
        except (OSError, runner_facts.RunnerFileUnreadable) as error:
            raise InputUnusable(
                "input {}'s runner file cannot be read ({})".format(number, type(error).__name__)
            ) from error
        jobs.extend(found["jobs"])
        own = {row["path"] for row in item.rows if row["status"] == "succeeded"}
        by_recording.update(
            {path: facts for path, facts in found["recordings"].items() if path in own}
        )
    jobs.sort(key=lambda job: (str(job.get("run_id")), determinism.canonical_json(job)))
    return jobs, by_recording


def aggregate_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    recipe = reading(REGISTRY[args.recipe], args, parser)
    if recipe.input != "bids":
        # the merged record would have no input of its own to state: the inputs' say where each read
        parser.error(
            "aggregate does not support {} --input {}: its input is not a dataset directory".format(
                recipe.id, recipe.input
            )
        )
    out = Path(args.out)
    try:
        given = identity_of(args, None)
    except ValueError as error:
        parser.error(str(error))
    validator = sj.validator()  # built once, before anything is read or written
    table_name = naming.dataset_path(recipe.label, "recordings", "tsv")
    record_name = naming.dataset_path(recipe.label, "signalJourney", "json")
    try:
        inputs = []
        for number, name in enumerate(args.inputs, start=1):
            item = read_input(Path(name), recipe, table_name, record_name)
            try:
                build.check_recorded(item.process, item.image_tag)
            except build.BuildRefused as error:
                # by position only: no path, no value
                raise InputUnusable(
                    "input {} states a build that is not one: {}".format(number, error)
                ) from error
            inputs.append(item)
        identity = agreed_identity(given, inputs)
        made_by = shared("recipe", [item.recipe for item in inputs])
        if made_by != {"id": recipe.id, "version": recipe.version}:
            raise InputUnusable(
                "the inputs were made by another version of the recipe than the one running"
            )
        merged_runner = merged_runner_facts(recipe, inputs)
        # the merged record states the inputs' engine stamp as it is: a stamp that holds a runner fact
        # (a thread count, a pool) was not written by a version that keeps them in its runner file
        for number, item in enumerate(inputs, start=1):
            if runner_facts.holds_fact(item.engine):
                raise InputUnusable(
                    "input {} states a runner fact in its engine stamp".format(number)
                )
        engine = shared("engine", [item.engine for item in inputs])
        seeds = shared("seeds", [item.seeds for item in inputs])
        # the merged rows were made by the inputs' build, never by the one that merges them: a dev
        # build's rows are not recorded as a release's because a release image ran the merge
        built_by = (
            shared("nemar-process build", [item.process for item in inputs]),
            shared("image tag", [item.image_tag for item in inputs]),
        )
    except InputUnusable as error:
        print(error, file=sys.stderr)
        return EXIT_DATASET_UNREADABLE
    try:
        merged, replaced = merge_rows(inputs, args.resume)
    except DuplicateRecording as error:
        print(error, file=sys.stderr)
        return EXIT_INTERNAL
    except InputUnusable as error:
        print(error, file=sys.stderr)
        return EXIT_DATASET_UNREADABLE
    targets: dict[str, Path] = {}
    ignored: dict[str, int] = {}
    for number, item in enumerate(inputs):
        for relative, source in item.files.items():
            if relative in targets:
                print("two inputs hold the same file: {}".format(relative), file=sys.stderr)
                return EXIT_INTERNAL
            targets[relative] = source
        if replaced[number]:
            # a remainder (an input that only partly replaces is refused by ``merge_rows``): every
            # row replaced a budget row, so the product it completes already counted the other
            # datatypes of every subject it owns (it ran those recordings too)
            continue
        for datatype, count in item.ignored.items():
            ignored[datatype] = ignored.get(datatype, 0) + count
    try:
        # read before ``--out`` is touched: an input it refuses leaves the output as it was
        carried = merged_facts(recipe, inputs)
    except InputUnusable as error:
        print(error, file=sys.stderr)
        return EXIT_DATASET_UNREADABLE
    try:
        prepare_out(out, recipe.label)
    except OutputUnusable as error:
        print("the output directory cannot be used: {}".format(error), file=sys.stderr)
        return EXIT_OUTPUT_UNUSABLE
    started = min(item.started_utc for item in inputs)
    staging = out / PARTIAL / "aggregate"
    try:
        with determinism.pinned_threads():
            context = RunContext(
                Path("."),
                identity,
                engine,
                seeds,
                validator,
                merged=carried,
                max_channel_samples=0,
            )
            staging.mkdir(parents=True)
            for relative, source in sorted(targets.items()):
                copy_file(source, staging / relative)
            with table.TableWriter(staging / table_name, recipe.columns) as writer:
                for path in sorted(merged):
                    writer.append(merged[path])
            record, unsupported, unfinished, gated = finalize(
                recipe,
                staging,
                context,
                dict(sorted(ignored.items())),
                started,
                built_by,
                resumed=sum(replaced) if args.resume else None,
                merged_runner=merged_runner,
            )
            files.move_into_place(
                staging, out, [*sorted(targets), table_name, record_name, *dataset_files(recipe)]
            )
    except InputUnusable as error:
        print(error, file=sys.stderr)
        return EXIT_DATASET_UNREADABLE
    except OSError as error:
        print("the output cannot be written ({})".format(type(error).__name__), file=sys.stderr)
        return EXIT_OUTPUT_UNUSABLE
    finally:
        shutil.rmtree(out / PARTIAL, ignore_errors=True)
    code, word = exit_for(record["extensions"]["nemar"]["counts"], unsupported, unfinished, gated)
    result_line(recipe, record, word)
    return code


# ---- version ----------------------------------------------------------------------------------


# What an image says about itself, in two files it writes as root at build time (docs/images.md):
# the flavor, one word (read by `build.image_flavor`, the one reader of it, and named by a record's
# image tag), and the SHA-256 of the native AMICA binary it carries. Module attributes so that a test
# points them at files of its own; outside an image there is no file and the value is null.
AMICA15_SHA256_FILE = Path("/opt/amica/amica15.sha256")
HEX64 = re.compile(r"[0-9a-f]{64}")


def checkpoint_document(recipe: Recipe) -> list[dict[str, Any]]:
    return [{"checkpoint": name, "steps": list(steps)} for name, steps in recipe.checkpoints]


def version_command() -> int:
    import numpy

    try:
        flavor = build.image_flavor()
        amica15 = build.read_image_fact(
            AMICA15_SHA256_FILE, lambda word: bool(HEX64.fullmatch(word)), "amica15 digest"
        )
    except build.BuildRefused as error:
        print(error, file=sys.stderr)
        return EXIT_INTERNAL
    document = {
        "recipes": {key: REGISTRY[key].version for key in sorted(REGISTRY)},
        "inputs": {key: list(REGISTRY[key].inputs) for key in sorted(REGISTRY)},
        "checkpoints": {key: checkpoint_document(REGISTRY[key]) for key in sorted(REGISTRY)},
        "common": COMMON_VERSION,
        # with the commit it was installed from, as the engine stamp and every step name it
        "eegprep": versions.distribution_version("eegprep"),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "flavor": flavor,
        "amica15_sha256": amica15,
    }
    print(json.dumps(document, sort_keys=True))
    return EXIT_OK


def manifest_command() -> int:
    from nemar_process.nemar_floor import parallel
    from nemar_process.nemar_floor import steps as floor_steps
    from nemar_process.nemar_ica import steps as ica_steps

    try:
        info = build.build_info()
        if info["build"] == "source":
            raise build.BuildRefused("the image has no build file")
        flavor = build.image_flavor()
        if flavor is None:
            raise build.BuildRefused("the image has a build file and no flavor file")
    except build.BuildRefused as error:
        print(error, file=sys.stderr)
        return EXIT_INTERNAL

    engine = "eegprep@" + versions.distribution_version("eegprep")
    recipe_steps = {"nemar-floor": floor_steps, "nemar-ica": ica_steps}
    terminal_exits = {
        str(EXIT_NO_RECORDINGS): "nothing_to_process",
        str(EXIT_NO_COMPATIBLE): "nothing_to_process",
    }
    pipelines = []
    for key, recipe in sorted(REGISTRY.items()):
        steps = recipe_steps[key]
        pipeline = {
            "id": key,
            "version": recipe.version,
            "engine": engine,
            "inputs": list(recipe.inputs),
            "checkpoints": checkpoint_document(recipe),
            "pre_checks": list(steps.PRE_CHECKS),
            "plugins": [
                {"name": name, "version": version}
                for name, version in getattr(steps, "PLUGINS", ())
            ],
            "terminal_exits": terminal_exits,
        }
        if key == "nemar-ica":
            pipeline["terminal_exits"] = terminal_exits | {
                str(code): word for word, code in GATED_EXITS.items()
            }
        if key == "nemar-floor":
            pipeline["outputs"] = {"signals": True}
            pipeline["resources"] = {
                "memory": {
                    "rule": "nemar.width-memory.v1",
                    "base_mib": parallel.BASE_MIB,
                    "bytes_per_channel_sample": parallel.BYTES_PER_CHANNEL_SAMPLE,
                    "margin": parallel.MARGIN,
                    "max_width": zarr_input.MAX_CONCURRENT_READS,
                    "cpu_percent": parallel.CPU_PERCENT["zarr"],
                }
            }
        pipelines.append(pipeline)
    document = {
        "format": "nemar.pipeline-manifest.v1",
        "provider": "nemar",
        "release": info["version"],
        "source": {"repository": "nemarOrg/nemar-process", "commit": info["commit"]},
        "contract": {"launch_spec": 3, "progress": 1},
        "flavor": flavor,
        "pipelines": pipelines,
    }
    text = json.dumps(document, sort_keys=True)
    if errors := contract.pipeline_manifest_errors(text):
        print("internal_error: invalid pipeline manifest at " + ", ".join(errors), file=sys.stderr)
        return EXIT_INTERNAL
    print(text)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in ("run", "aggregate") and args.recipe in RETIRED:
            print("{} is now: {}".format(args.recipe, RETIRED[args.recipe]), file=sys.stderr)
            return EXIT_USAGE
        if args.command == "version":
            return version_command()
        if args.command == "manifest":
            return manifest_command()
        if args.command == "run":
            return run_command(args, parser)
        return aggregate_command(args, parser)
    except DatasetDocumentRefused as error:
        # the file's name and the refusal's fixed word: which document, and why
        print(
            "internal_error: DatasetDocumentRefused {} {}".format(error.location, error.word),
            file=sys.stderr,
        )
        return EXIT_INTERNAL
    except records.DatasetRecordTooLarge as error:
        # two numbers: the record's bytes with no row in it, and the limit (no path, no value)
        print("internal_error: DatasetRecordTooLarge {}".format(error), file=sys.stderr)
        return EXIT_INTERNAL
    except Exception as error:  # noqa: BLE001  the last boundary: the class name, never a traceback
        print("internal_error: {}".format(type(error).__name__), file=sys.stderr)
        return EXIT_INTERNAL
