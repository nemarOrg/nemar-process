"""The ``nemar-import`` recipe, as the command and the record builders see it.

One recording is loaded (``io.load``), what the loader reported is written as the record's one
step and as ``_import.json``, and the row says ``succeeded``. A load that fails raises the loader's
``RecordingError`` (``load_failed``, ``out_of_memory``, a header refusal), which the command turns
into the recording's ``failed`` row: pass or fail is the table's ``status`` column.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nemar_process.common import files, io, naming, records, views
from nemar_process.common import plan as plans
from nemar_process.common.determinism import rounded
from nemar_process.common.errors import INTERNAL_ERROR, RecordingError, guarded
from nemar_process.common.io import Loaded, Recording
from nemar_process.common.recipe import (
    Column,
    DatasetStep,
    Recipe,
    RecipeInfo,
    RecordingProduct,
    RunContext,
)
from nemar_process.nemar_import import steps

LABEL = naming.label(steps.RECIPE_ID)
RECORD_SUFFIX = views.RECORD_SUFFIX
REPORT_SUFFIX = "import"
REPORT_ROLE = "import.json"

INFO = RecipeInfo(
    id=steps.RECIPE_ID,
    version=steps.RECIPE_VERSION,
    label=LABEL,
    pipeline_description="NEMAR import check: load each EEG recording with eegprep.",
    recording_description=(
        "nemar-import {}: one EEG recording read with eegprep; no samples are written."
    ).format(steps.RECIPE_VERSION),
    dataset_pipeline_description="NEMAR import check, dataset level.",
    dataset_description=(
        "nemar-import {}: dataset-level import record (counts and per-recording summary table)."
    ).format(steps.RECIPE_VERSION),
)

COLUMNS = (
    Column("path", "text"),
    Column("datatype", "text"),
    Column("status", "text"),
    Column("code", "text"),
    Column("step", "text"),
    Column("detail", "text"),
    Column("n_channels", "int"),
    Column("n_signal_channels", "int"),
    Column("n_samples", "int"),
    Column("duration_s", "float", 6),
    Column("srate_hz", "float", 6),
    Column("n_channels_with_locations", "int"),
    Column("location_source", "str"),
    Column("plan_hash", "str"),
    Column("skipped_steps", "str"),
    Column("record_content_sha256", "str"),
)


def dataset_steps() -> list[DatasetStep]:
    """The recipe's one step with its recipe-level parameters: the BIDS route (a set goes to
    ``pop_loadset``; each recording's record says which ran)."""
    return [DatasetStep("load", io.BIDS_FUNCTION, io.bids_parameters(), steps.DESCRIPTIONS["load"])]


def read(loaded: Loaded) -> tuple[plans.Plan, dict[str, Any]]:
    """The executed plan (the load, as the loader reported it) and what was read. Consumes
    ``loaded.eeg``."""
    plan = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    eeg = loaded.take()
    with guarded("load"):
        srate = float(eeg["srate"])
        n_samples = int(eeg["pnts"]) * int(eeg.get("trials") or 1)
        facts = {
            "nChannels": int(eeg["nbchan"]),
            "nSignalChannels": len(io.signal_channel_indices(eeg)),
            "nSamples": n_samples,
            "samplingRateHz": rounded(srate, 6),
            "durationS": rounded(n_samples / srate, 6),
            "dtype": str(eeg["data"].dtype),
            "etcNormalized": loaded.etc_normalized,
            "etcKeysDropped": loaded.etc_keys_dropped,
            "nChannelsWithLocations": loaded.n_channels_with_locations,
            "locationSource": loaded.location_source,
            "powerLineHzDeclared": loaded.power_line_hz_declared,
        }
        plan.add_step(
            "load",
            loaded.function,
            loaded.parameters,
            description=steps.DESCRIPTIONS["load"],
            quality=facts,
        )
    del eeg
    return plan, facts


def run_recording(
    recording: Recording,
    context: RunContext,
    directory: Path,
    *,
    loaded: Loaded | None = None,
) -> RecordingProduct:
    """Load the recording (unless a loaded one is handed in, as tests do) and write its product: the
    import report and the record."""
    loaded = loaded if loaded is not None else io.load(recording)
    inputs = loaded.inputs
    plan, facts = read(loaded)
    report_path = naming.product_path(recording.path, LABEL, REPORT_SUFFIX, "json")
    files.write_json(
        directory / report_path,
        {"recipe": INFO.id, "recipeVersion": INFO.version, "imported": True, **facts},
    )
    record = records.build_recording_record(
        INFO,
        plan,
        recording=recording,
        file_targets=[
            records.FileTarget("load", report_path, "JSON", "What eegprep read of the recording")
        ],
        inputs=inputs,
        outputs=[records.output_entry(directory, report_path, REPORT_ROLE)],
        summary_metrics={
            "nChannels": facts["nChannels"],
            "samplingRateHz": facts["samplingRateHz"],
            "durationS": facts["durationS"],
        },
        context=context,
    )
    problems = records.problems_of(record, context.validator)
    if problems:
        (directory / report_path).unlink(missing_ok=True)
        raise RecordingError(INTERNAL_ERROR, "record", problems[0][0])
    record_path = naming.product_path(recording.path, LABEL, RECORD_SUFFIX, "json")
    files.write_json(directory / record_path, record)
    return RecordingProduct(
        files=[report_path, record_path],
        record=record,
        record_path=record_path,
        row={
            "path": recording.path,
            "datatype": "eeg",
            "status": "succeeded",
            "code": None,
            "step": None,
            "detail": None,
            "n_channels": facts["nChannels"],
            "n_signal_channels": facts["nSignalChannels"],
            "n_samples": facts["nSamples"],
            "duration_s": facts["durationS"],
            "srate_hz": facts["samplingRateHz"],
            "n_channels_with_locations": facts["nChannelsWithLocations"],
            "location_source": facts["locationSource"],
            "plan_hash": plan.hash(),
            "skipped_steps": None,
            "record_content_sha256": records.content_sha256(record),
        },
    )


RECIPE = Recipe(
    info=INFO,
    columns=COLUMNS,
    distributions=(),
    dataset_steps=dataset_steps,
    run_recording=run_recording,
    checkpoints=steps.CHECKPOINTS,
)
