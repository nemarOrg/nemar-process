"""The ``nemar-floor`` recipe on a dataset directory, as the command and the record builders see it.

``BIDS_RECIPE`` reads a dataset directory; the same recipe on NEMAR's Zarr serving copy is
``zarr_recipe.ZARR_RECIPE``, and ``nemar_floor.RECIPE`` is the two together (``--input`` chooses).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nemar_process.common import qc
from nemar_process.common.recipe import (
    INPUT_OPTION,
    Column,
    DatasetDocument,
    DatasetStep,
    Recipe,
    RunContext,
    distributions_of,
)
from nemar_process.nemar_floor import decisions, outputs, steps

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
    Column("line_db_before", "float", 3),
    Column("line_db_after", "float", 3),
    Column("n_bad_channels", "int"),
    Column("n_not_assessed", "int"),
    Column("n_bad_segments", "int"),
    Column("skipped_steps", "str"),
    Column("record_content_sha256", "str"),
)

# The recipe metrics the dataset record and the dataset dataQuality document summarize.
DISTRIBUTIONS = distributions_of(
    outputs.RECIPE_METRICS,
    ("percentGoodChannels", "percentGoodSamples", "lineNoiseBeforeDb", "lineNoiseAfterDb"),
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
        )
    )


# ``desc-nemarfloor_decisions.json``: what a recipe that starts from the floor reads (card P1 of
# nemarOrg/nemar-process#137; docs/recipes.md, "The floor's decisions and replaying the floor").
DECISIONS = DatasetDocument(decisions.DATASET_SUFFIX, "json", decisions_text)


def steps_with_load(
    load_function: str,
    load_parameters: dict[str, Any],
    embedding: steps.Embedding = steps.FLOOR,
) -> list[DatasetStep]:
    """The recipe's steps with their recipe-level parameters: a constant, never read from a recording.

    Only the load step differs between the floor on a dataset directory and the floor on a Zarr
    serving copy (``--input zarr``), which passes its own. The bad-channel step is the RANSAC
    branch (the other is ``clean_channels_nolocs``); each recording's record says which ran. A
    recipe that embeds the floor with another ``embedding`` states its drift step and threshold.
    """
    drift_function, drift_parameters = steps.drift_step(embedding)
    table = [
        ("load", load_function, load_parameters),
        ("signal_channels", steps.SELECT_FUNCTION, {"channel_types": steps.SIGNAL_CHANNEL_TYPES}),
        ("flatline", steps.FLATLINE_FUNCTION, steps.FLATLINE_CALL),
        ("drift", drift_function, drift_parameters),
        ("line_noise_measure", steps.MEASURE_FUNCTION, qc.line_noise_parameters()),
        ("line_noise_50", steps.BAND_STOP_FUNCTION, steps.band_stop_parameters(50)),
        ("line_noise_60", steps.BAND_STOP_FUNCTION, steps.band_stop_parameters(60)),
        ("bad_channels", steps.RANSAC_FUNCTION, steps.ransac_parameters(embedding)),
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


BIDS_RECIPE = Recipe(
    info=outputs.INFO,
    columns=COLUMNS,
    distributions=DISTRIBUTIONS,
    dataset_steps=dataset_steps,
    run_recording=outputs.run_recording,
    options=(INPUT_OPTION,),
    checkpoints=steps.CHECKPOINTS,
    dataset_documents=(DECISIONS,),
)
