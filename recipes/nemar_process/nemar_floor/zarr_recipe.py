"""``nemar-floor --input zarr``: the floor's steps on every EEG store of a dataset's Zarr serving copy.

nemar-floor's steps, unchanged, on a recording read whole from the Zarr serving copy: the chain is
``nemar_floor.pipeline.process`` and the files are ``nemar_floor.outputs.write_product``, so the
decisions and the outputs have the floor's own definitions, and only the load step and the
provenance of the input differ. This is the floor as a variant of itself: the same name, version
(``steps.RECIPE_VERSION``) and label (``nemar-floor``, ``nemarfloor``), read on another input;
``--input zarr`` chooses it (``nemar_floor.RECIPE.reading``), and what each record says was read is
in ``common/zarr_input``.

On this input only, the floor writes one more file per recording, its cleaned EEG
(``{stem}_desc-nemarfloor_eeg.bzx``, nemar-cli ADR 0176): the working copy after the bad-channel
step, every sample, by ``common/signal.py``, as a last step ``signal`` (``signal_stage``). It is not a
step of ``STEP_ORDER``, which the floor on a dataset directory and nemar-ica share, and which write
no signal: it is the one step of ``steps.ZARR_STEPS``, which the checkpoint map counts at ``quality``.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nemar_process.common import io, naming, signal, views, zarr_input
from nemar_process.common import plan as plans
from nemar_process.common.errors import INTERNAL_ERROR, RecordingError, guarded
from nemar_process.common.io import Loaded, Recording
from nemar_process.common.recipe import (
    INPUT_OPTION,
    DatasetStep,
    Option,
    Recipe,
    RecipeInfo,
    RecordingProduct,
    RunContext,
)
from nemar_process.nemar_floor import mains, outputs, parallel, steps
from nemar_process.nemar_floor import recipe as floor
from nemar_process.nemar_floor.pipeline import FloorResult, process

INFO = RecipeInfo(
    id=steps.RECIPE_ID,
    version=steps.RECIPE_VERSION,
    label=naming.label(steps.RECIPE_ID),
    pipeline_description=(
        "NEMAR quality floor on the Zarr serving copy: load, flatline, drift, line noise, "
        "bad channels, bad windows, QC (eegprep)."
    ),
    recording_description=(
        "nemar-floor {}: annotation of one EEG recording read from NEMAR's Zarr serving copy "
        "(bad channels, bad windows, filters, QC), and its cleaned EEG as one packed biosig-zarr "
        "file."
    ).format(steps.RECIPE_VERSION),
    dataset_pipeline_description="NEMAR quality floor on the Zarr serving copy, dataset level.",
    dataset_description=(
        "nemar-floor {}: dataset-level quality record of the Zarr serving copy "
        "(aggregates and per-recording summary table)."
    ).format(steps.RECIPE_VERSION),
)

OPTIONS = (
    INPUT_OPTION,
    parallel.PARALLEL,
    Option(
        "zarr_base",
        "--zarr-base",
        str,
        None,
        "the https:// origin of the Zarr serving copy, exactly the Zarr host of one of NEMAR's "
        "environments in the fixed list of host pairs (zarr_hosts.py), else the run is refused "
        "before any request; the index's data_base must be that environment's data host",
    ),
    Option(
        "tag_commit",
        "--tag-commit",
        zarr_input.commit,
        None,
        "the commit of the version tag, when it is not --source-commit (the caller's check)",
    ),
    Option(
        "commit_equivalence",
        "--commit-equivalence",
        str,
        None,
        "exact (the default: the index was built from the tagged commit) or metadata_only "
        "(only NEMAR-owned or signal-neutral paths changed between the tag and --source-commit)",
        choices=zarr_input.EQUIVALENCES,
    ),
    Option(
        "commit_delta_paths",
        "--commit-delta-path",
        zarr_input.delta_path,
        (),
        "a NEMAR-owned or signal-neutral path changed between the tag and --source-commit; repeatable",
        repeatable=True,
    ),
)


def dataset_steps() -> list[DatasetStep]:
    """The floor's steps, the load step eegprep-lean's whole-recording read, and then the steps of
    this input only (``steps.ZARR_STEPS``: ``signal``)."""
    own = [DatasetStep(signal.STEP_ID, signal.FUNCTION, signal.parameters(), signal.DESCRIPTION)]
    if tuple(step.step_id for step in own) != steps.ZARR_STEPS:
        raise ValueError("the Zarr input's own steps are not the recipe's ZARR_STEPS, in its order")
    return [
        *floor.steps_with_load(zarr_input.LOAD_FUNCTION, zarr_input.load_parameters()),
        *own,
    ]


# The floor's steps up to the bad-channel step, whose working copy the signal is: the last of them
# that ran is the step ``signal`` reads (the bad-channel step is skipped on a short recording).
SIGNAL_READS = steps.STEP_ORDER[: steps.STEP_ORDER.index("bad_channels") + 1]


def changed_samples(plan: plans.Plan) -> list[str]:
    """The record's steps whose functions changed the samples of the working copy, in order
    (``nemar.derivation.steps``): the selection of the signal channels when it ran, the flat-line and
    bad-channel steps when they removed a channel, the drift filter, and the line-noise step when it
    kept a round (a recording with no round kept has the samples it came with)."""
    changed = []
    for step in plan.steps:
        removed = step.quality.get("nRemoved", 0)
        if (
            step.step_id in ("signal_channels", "drift")
            or (step.step_id in ("flatline", "bad_channels") and removed)
            or (step.step_id == "line_noise" and step.quality.get("status") in steps.LINE_KEPT)
        ):
            changed.append(step.step_id)
    return changed


def engine_text(engine: Any) -> str:
    """The key's ``engine`` line: the record engine's package and version (nemar-cli's
    ``readRecipeRecord``)."""
    return "{}@{}".format(engine["package"], engine["version"])


@dataclass(frozen=True)
class SignalStage:
    """What the ``signal`` step gave a recording: the file to list (none when it was skipped) and
    its size, the recordings table's ``signal_size``."""

    products: tuple[outputs.Product, ...]
    size: int | None


def signal_stage(
    result: FloorResult,
    recording: Recording,
    context: RunContext,
    directory: Path,
    source: zarr_input.SignalSource | None,
    *,
    info: Any = None,
    max_bytes: int = signal.MAX_BYTES,
) -> SignalStage:
    """The last step on this input: the working copy after the bad-channel step written as the
    recording's ``.bzx`` (``signal.write_signal``) beside its other files, and the plan's ``signal``
    step with its parameters, what it measured and the step it reads; or the step skipped with
    ``signal_nonfinite`` or ``signal_too_large``, no file, and the rest of the product kept.

    The kept channels are the source store's rows the floor kept, with their labels and types as the
    store states them; ``nemar.derivation`` names the recipe, the engine, the steps that changed the
    samples, the record (beside the file) and the store's row of the input digest.
    """
    info = INFO if info is None else info
    plan = result.plan
    with guarded(signal.STEP_ID):
        if source is None:
            # a recording handed in without what its store gives a signal (``load(signal=True)``)
            raise RecordingError(INTERNAL_ERROR, signal.STEP_ID, "no_signal_source")
        kept = [
            index for place, index in enumerate(result.signal_indices) if result.kept_final[place]
        ]
        channels = [source.channels[index] for index in kept]
        if [label for label, _ in channels] != io.channel_labels(result.work):
            raise RecordingError(INTERNAL_ERROR, signal.STEP_ID, "channel_mask_inconsistent")
        location = naming.product_path(recording.path, info.label, signal.SUFFIX, signal.EXTENSION)
        record = naming.product_path(recording.path, info.label, views.RECORD_SUFFIX, "json")
        derivation = {
            "format": signal.DERIVATION_FORMAT,
            "recipe": info.id,
            "recipe_version": info.version,
            "engine": engine_text(context.engine),
            "steps": changed_samples(plan),
            "record": posixpath.relpath(record, posixpath.dirname(location) or "."),
            "source": dict(source.row),
        }
        try:
            written = signal.write_signal(
                directory / location,
                result.work["data"],
                rate=result.srate_hz,
                channels=channels,
                source=source,
                derivation=derivation,
                max_bytes=max_bytes,
            )
        except signal.SignalSkipped as skipped:
            plan.add_skip(signal.STEP_ID, signal.FUNCTION, skipped.reason)
            return SignalStage((), None)
        reads = [step.step_id for step in plan.steps if step.step_id in SIGNAL_READS][-1]
        plan.add_step(
            signal.STEP_ID,
            signal.FUNCTION,
            signal.parameters(),
            description=signal.DESCRIPTION,
            quality=signal.quality(written),
            reads=reads,
        )

    def placed(path: Path) -> None:
        # written above, at the place the product gives it: listed as it is
        if path.stat().st_size != written.size:
            raise RecordingError(INTERNAL_ERROR, signal.STEP_ID, "signal_file_changed")

    product = outputs.Product(
        signal.SUFFIX,
        signal.EXTENSION,
        signal.STEP_ID,
        "Cleaned EEG after the bad-channel step, every sample, as one packed biosig-zarr store",
        placed,
        location,
        signal.ROLE,
    )
    return SignalStage((product,), written.size)


def run_recording(
    recording: Recording,
    context: RunContext,
    directory: Path,
    *,
    loaded: Loaded | None = None,
) -> RecordingProduct:
    """Read the store whole (unless a loaded recording is handed in, as tests do), process, write."""
    parallel.fix_malloc_thresholds()
    parallel.release_memory()
    source: zarr_input.ZarrSource = context.source
    loaded = loaded if loaded is not None else source.load(recording.path, signal=True)
    taken = loaded.signal
    result = process(
        loaded, outputs.mains_of(context), recipe_id=INFO.id, recipe_version=INFO.version
    )
    stage = signal_stage(result, recording, context, directory, taken)
    product = outputs.write_product(
        recording,
        context,
        directory,
        result,
        loaded.inputs,
        info=INFO,
        extra_products=stage.products,
        nemar_extra=source.recording_extras(recording.path),
    )
    product.row["signal_size"] = stage.size
    return product


def input_extras(context: RunContext) -> dict[str, Any]:
    """The dataset record's ``input`` and ``reader``: every store in scope, every byte read (the
    survey's among them)."""
    source: zarr_input.ZarrSource = context.source
    return source.dataset_extras()


def dataset_extras(context: RunContext) -> dict[str, Any]:
    """What the floor's dataset record adds: its input (``input_extras``) and the dataset's mains
    block."""
    return {**input_extras(context), **floor.mains_block(context)}


def survey_stores(context: RunContext) -> dict[str, Any]:
    """``Recipe.prepare`` on the serving copy: the mains block of the dataset from every EEG store of
    its index, whichever the run was restricted to (``mains.survey``), each with the stimulation
    frequencies its entry declares (the keys of ``trial_types`` that read as numbers,
    ``mains.stimulation_frequencies``).

    The stores are read through a source of the survey's own, built from the run's verified index
    (``ZarrSource.adopt``), so that the run's account of the stores in its scope (what was read in
    full, with which digest or which failure) holds only what the run's own recordings read; the
    bytes, requests and hosts of the survey are added to the run's counts, so the dataset record
    states every byte read.
    """
    source: zarr_input.ZarrSource = context.source
    own = zarr_input.ZarrSource.adopt(source.handoff(), 1)
    declared = {
        entry.get("path"): mains.stimulation_frequencies(entry.get("trial_types"))
        for entry in source.document.get("stores", [])
        if isinstance(entry, dict)
    }
    mark = own.mark()
    readers = [
        (lambda path=store.path, own=own: own.load(path), declared.get(store.path, ()))
        for store in own.eeg_stores()
        if own.producible(store.path)
    ]
    try:
        block = mains.survey(readers, granted_mib=context.granted_mib)
    finally:
        read = own.report("", mark)
        source.take(
            {
                **read,
                "store_bytes": None,
                "store_hosts": None,
                "content": None,
                "failure": None,
                "reader_locations": (False, None),
            }
        )
    del readers, own
    parallel.release_memory()  # before the first recording or the workers start
    return {outputs.MAINS_KEY: block}


def prepare_stores(context: RunContext) -> dict[str, Any]:
    """``Recipe.prepare`` on the serving copy: glibc's thresholds fixed
    (``parallel.fix_malloc_thresholds``), then ``survey_stores``."""
    parallel.fix_malloc_thresholds()
    return survey_stores(context)


ZARR_RECIPE = Recipe(
    info=INFO,
    columns=floor.COLUMNS,
    distributions=floor.DISTRIBUTIONS,
    dataset_steps=dataset_steps,
    run_recording=run_recording,
    options=OPTIONS,
    input="zarr",
    dataset_extras=dataset_extras,
    checkpoints=steps.CHECKPOINTS,
    dataset_documents=(floor.DECISIONS,),
    admitted=parallel.admitted,
    width=parallel.width,
    prepare=prepare_stores,
    table_extras=floor.line_steps,
)
"""The floor on the Zarr input: every EEG store of a dataset's serving copy (EEG resampled to 250 Hz,
16 bit), not the archived recordings, and the records say so. Nothing is downloaded to disk."""
