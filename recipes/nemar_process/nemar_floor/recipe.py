"""The ``nemar-floor`` recipe on a dataset directory, as the command and the record builders see it.

``BIDS_RECIPE`` reads a dataset directory; the same recipe on NEMAR's Zarr serving copy is
``zarr_recipe.ZARR_RECIPE``, and ``nemar_floor.RECIPE`` is the two together (``--input`` chooses).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nemar_process.common import qc
from nemar_process.common.io import Loaded, Recording
from nemar_process.common.recipe import (
    INPUT_OPTION,
    Column,
    DatasetDocument,
    DatasetStep,
    Recipe,
    RecordingProduct,
    RunContext,
    distributions_of,
)
from nemar_process.nemar_floor import decisions, mains, outputs, parallel, steps

COLUMNS = (
    Column("path", "text"),
    Column("datatype", "text"),
    Column("status", "text"),
    Column("code", "text"),
    Column("step", "text"),
    Column("detail", "text"),
    Column("n_channels", "int"),
    Column("n_signal_channels", "int"),
    Column("duration_s", "float", 6),
    Column("srate_hz", "float", 6),
    Column("plan_hash", "str"),
    Column("pct_good_channels", "float", 4),
    Column("pct_good_samples", "float", 4),
    Column("line_hz", "int"),
    Column("line_basis", "str"),
    Column("line_db_before", "float", 3),
    Column("line_db_after", "float", 3),
    Column("line_step", "str"),
    Column("n_bad_channels", "int"),
    Column("n_not_assessed", "int"),
    Column("n_bad_segments", "int"),
    Column("skipped_steps", "str"),
    Column("record_content_sha256", "str"),
    # the size of the recording's signal file (``_desc-nemarfloor_eeg.bzx``), written on the Zarr input
    # only: null on the archive input, and when it was skipped (``skipped_steps``: ``signal:<reason>``)
    Column("signal_size", "int"),
    # the share of the signal channels the bad-channel step judged: at 50 percent or under, the rule
    # ``few-channels-judged`` (a succeeded recording with too few assessed channels)
    Column("pct_judged_channels", "float", 4),
)

# The recipe metrics the dataset record and the dataset dataQuality document summarize.
DISTRIBUTIONS = distributions_of(
    outputs.RECIPE_METRICS,
    (
        "percentGoodChannels",
        "percentGoodSamples",
        "lineNoiseBeforeDb",
        "lineNoiseAfterDb",
        "percentJudgedChannels",
    ),
)


def decisions_text(
    recipe: Recipe,
    directory: Path,
    rows: Sequence[Mapping[str, Any]],
    context: RunContext,
    table_info: Mapping[str, Any],
) -> str:
    """The dataset's decisions file (``decisions.for_dataset``) of the product in ``directory``: every
    row of the table, from the files the run wrote. The same on both inputs."""
    identity = context.identity
    return decisions.dataset_text(
        decisions.for_dataset(
            directory,
            recipe.label,
            rows,
            recipe={"id": recipe.id, "version": recipe.version},
            dataset={
                "id": identity.dataset_id,
                "version": identity.dataset_version,
                "source_commit": identity.source_commit,
            },
            engine=context.engine,
            input_kind=recipe.input,
            table=table_info,
            image_digest=identity.image_digest,
        )
    )


# ``desc-nemarfloor_decisions.json``: what a recipe that starts from the floor reads (card P1 of
# nemarOrg/nemar-process#137; docs/recipes.md, "The floor's decisions and replaying the floor").
DECISIONS = DatasetDocument(decisions.DATASET_SUFFIX, "json", decisions_text)


def steps_with_load(load_function: str, load_parameters: dict[str, Any]) -> list[DatasetStep]:
    """The recipe's steps with their recipe-level parameters: a constant, never read from a recording.

    Only the load step differs between the floor on a dataset directory and the floor on a Zarr
    serving copy (``--input zarr``), which passes its own. The bad-channel step is the RANSAC
    branch (the other is ``clean_channels_nolocs``); each recording's record says which ran. A
    recipe that starts from the floor (nemar-ica) states the same steps.
    """
    table = [
        ("load", load_function, load_parameters),
        ("signal_channels", steps.SELECT_FUNCTION, {"channel_types": steps.SIGNAL_CHANNEL_TYPES}),
        ("flatline", steps.FLATLINE_FUNCTION, steps.flatline_parameters()),
        ("drift", steps.DRIFT_FUNCTION, steps.DRIFT_CALL),
        ("line_noise_measure", steps.MEASURE_FUNCTION, qc.line_noise_parameters()),
        ("line_noise", steps.ZAPLINE_FUNCTION, steps.removal_parameters()),
        ("bad_channels", steps.RANSAC_FUNCTION, steps.ransac_parameters()),
        ("bad_windows", steps.WINDOWS_FUNCTION, steps.windows_parameters()),
        ("qc", steps.QC_FUNCTION, steps.qc_parameters()),
    ]
    if tuple(step_id for step_id, _, _ in table) != steps.STEP_ORDER:
        raise ValueError("the dataset-level steps are not the steps of the recipe, in its order")
    return [
        DatasetStep(step_id, function, dict(parameters), steps.DESCRIPTIONS[step_id])
        for step_id, function, parameters in table
    ]


def dataset_steps() -> list[DatasetStep]:
    """The floor's steps on a dataset directory: the load step is the BIDS route (a set goes to
    ``pop_loadset``)."""
    from nemar_process.common import io

    return steps_with_load(io.BIDS_FUNCTION, io.bids_parameters())


def run_recording(
    recording: Recording,
    context: RunContext,
    directory: Path,
    *,
    loaded: Loaded | None = None,
) -> RecordingProduct:
    """``outputs.run_recording``, after the memory the process no longer holds is released."""
    parallel.fix_malloc_thresholds()
    parallel.release_memory()
    return outputs.run_recording(recording, context, directory, loaded=loaded)


def survey_directory(context: RunContext) -> dict[str, Any]:
    """``Recipe.prepare`` on a dataset directory: the mains block of the dataset from every supported
    recording it discovers, whichever the run was restricted to (``mains.survey``). A recording in a
    directory declares no stimulation frequency (the serving index does), so every line vote is plain."""
    from nemar_process.common import io

    readers = [
        (
            lambda recording=recording: io.load(
                recording, max_channel_samples=context.max_channel_samples
            ),
            (),
        )
        for recording in io.discover(context.dataset_dir)
        if recording.supported
    ]
    block = mains.survey(readers, granted_mib=context.granted_mib)
    del readers
    parallel.release_memory()  # before the first recording or the workers start
    return {outputs.MAINS_KEY: block}


def prepare_directory(context: RunContext) -> dict[str, Any]:
    """``Recipe.prepare`` on a dataset directory: glibc's thresholds fixed
    (``parallel.fix_malloc_thresholds``), then ``survey_directory``."""
    parallel.fix_malloc_thresholds()
    return survey_directory(context)


class MainsDisagree(ValueError):
    """The inputs of a merge processed their recordings with different mains (or with the same one
    on another basis), or one states no mains block: a dataset has one mains, and a product that named
    either would be wrong for the other's recordings. ``reason`` is the word the command reports."""

    reason = "mains_disagree"


def merge_inputs(inputs: Sequence[tuple[Mapping[str, Any], Any]]) -> dict[str, Any]:
    """``Recipe.merge_inputs``: the mains block of a merged product.

    Every run over one dataset surveys the whole dataset, so the inputs normally state one block. The
    inputs in which a recording succeeded must agree on the mains and its basis (``MainsDisagree``
    otherwise: their recordings were processed with them). Their counts may differ (a recording one
    run could not open gave it no vote), and the merge states the block of the input that surveyed the
    most recordings, the first of them. An input in which no recording succeeded processed nothing with
    its mains and binds nothing; when no input has one, the first input's block is stated.
    """
    if not inputs:
        return {}
    try:
        blocks = [mains.held(nemar.get(outputs.MAINS_KEY)) for nemar, _directory in inputs]
    except ValueError as error:
        raise MainsDisagree("mains_disagree") from error
    binding = [
        block
        for block, (nemar, _directory) in zip(blocks, inputs, strict=True)
        if (nemar.get("counts") or {}).get("succeeded", 0) > 0
    ]
    if len({(block["mains_hz"], block["basis"]) for block in binding}) > 1:
        raise MainsDisagree("mains_disagree")
    stated = max(binding, key=lambda block: block["surveyed"]) if binding else blocks[0]
    return {outputs.MAINS_KEY: stated}


def mains_block(context: RunContext) -> dict[str, Any]:
    """What the dataset record states of the mains (``extensions.nemar.mains``): the block the run
    decided before its first recording, or, in a merge, the one its inputs state."""
    block = context.prepared.get(outputs.MAINS_KEY, context.merged.get(outputs.MAINS_KEY))
    return {} if block is None else {outputs.MAINS_KEY: mains.held(block)}


def line_steps(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``Recipe.table_extras``: the count of the recordings that succeeded by the status word of their
    line-noise step (``line_step``), every word listed, zero included."""
    counts = dict.fromkeys(steps.LINE_STATUSES, 0)
    for row in rows:
        word = row.get("line_step")
        if row.get("status") == "succeeded" and word in counts:
            counts[word] += 1
    return {"line_steps": counts}


BIDS_RECIPE = Recipe(
    info=outputs.INFO,
    columns=COLUMNS,
    distributions=DISTRIBUTIONS,
    dataset_steps=dataset_steps,
    run_recording=run_recording,
    options=(INPUT_OPTION, parallel.PARALLEL),
    checkpoints=steps.CHECKPOINTS,
    dataset_documents=(DECISIONS,),
    admitted=parallel.admitted,
    width=parallel.width,
    prepare=prepare_directory,
    dataset_extras=mains_block,
    merge_inputs=merge_inputs,
    table_extras=line_steps,
)
