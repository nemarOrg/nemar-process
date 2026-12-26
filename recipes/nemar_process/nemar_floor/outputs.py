"""The floor's files and its record: what a recording's result is written as.

Per recording, beside the recording (``naming.py``): ``_channels.tsv`` (the BIDS ``status`` and
``status_description`` columns, always written), ``_badsegments.tsv`` (the window step's bad windows,
the stretches in which every channel, or most of them, is flat at once, which the flatline step flags,
and the spans a recipe that embeds the floor flagged, such as the spans nemar-ica's ASR repaired;
absent only when the window step was skipped and no stretch or span was flagged, because an empty file
would claim "no bad segments"), ``_samplemask.tsv`` (the same rows as sample indices of the samples the
floor read, absent in the same case; ``segment_tables_written``), ``_filters.json``, ``_qc.json``
and the signalJourney record, which holds the size and SHA-256 of the others. The record also names
the grid of the samples that were read (``extensions.nemar.mask_grid``: how many, at what rate, and
whether they are the archived recording's or NEMAR's serving copy). Everything written here is TSV
and JSON; the one file that carries samples is the cleaned EEG the Zarr input adds
(``_desc-nemarfloor_eeg.bzx``, ``zarr_recipe.signal_stage``, passed in as an extra product), and the
raw source is never rewritten.

The floor's own record is the canonical carrier of its decisions: the exact text of
``_channels.tsv``, ``_samplemask.tsv``, ``_filters.json`` and ``_qc.json`` is in it, as an
``inlineData`` output target of the step that wrote each file (``records.InlineTarget``), and the
files are projections of the same text. Both are rendered from one in-memory structure,
``FloorDecisions`` (``floor_decisions``), and ``records.inline_problems`` holds each block to its file's
``outputs`` entry. ``_badsegments.tsv`` is not carried: it is ``_samplemask.tsv`` divided by the
rate. A recipe that embeds the floor (nemar-ica) writes the same files and carries none of them
(``INLINE_RECIPES``).

``run_recording`` is the per-recording function the command calls: load, process, write into a
private directory, and return the product; it moves nothing into place and appends no row.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nemar_process.common import files, io, naming, qc, records, views
from nemar_process.common.determinism import rounded
from nemar_process.common.errors import INTERNAL_ERROR, TOO_LARGE, RecordingError
from nemar_process.common.io import Loaded, Recording
from nemar_process.common.recipe import RecipeInfo, RecipeMetric, RecordingProduct, RunContext
from nemar_process.nemar_floor import mains as mains_rule
from nemar_process.nemar_floor import steps
from nemar_process.nemar_floor.mains import Mains
from nemar_process.nemar_floor.pipeline import FloorResult, process

# The key of the dataset's mains block in what a run prepares (``RunContext.prepared``) and in the
# dataset record (``extensions.nemar``).
MAINS_KEY = "mains"

CHANNEL_COLUMNS = ("name", "type", "status", "status_description", "nemar_reason")
SEGMENT_COLUMNS = ("onset", "duration", "label", "nemar_reason")
SEGMENT_DECIMALS = {"onset": 6, "duration": 6}
MASK_COLUMNS = ("start_sample", "stop_sample", "label", "nemar_reason")
# What the samples the floor read are: the archived recording's own (the floor read the files), or
# NEMAR's serving copy of it (``--input zarr``), whose rate is the serving rate.
PROFILES = ("archive", "serving")

FLAT_TEXT = "flat line longer than {:g} s".format(steps.FLATLINE_CALL["max_flatline_duration"])
BAD_TEXT = {
    "ransac": "low correlation with RANSAC estimate or high noise",
    "nolocs": "low correlation with other channels",
}
BAD_REASON = {"ransac": "ransac_correlation_or_noise", "nolocs": "no_locs_correlation"}
# A channel without coordinates cannot be correlated with a RANSAC reconstruction, so only the
# noise criterion can judge it, and only above the sampling rate that criterion needs.
NOISE_ONLY_REASON = "noise_only"
NOISE_ONLY_GOOD_TEXT = "no coordinates: judged on the noise criterion only"
NOISE_ONLY_BAD_TEXT = "high noise (no coordinates: correlation could not be applied)"
UNJUDGED_TEXT = (
    "no coordinates, and the noise criterion needs a sampling rate above {:g} Hz".format(
        steps.NOISE_CRITERION_SRATE_HZ
    )
)
LABEL = naming.label(steps.RECIPE_ID)

INFO = RecipeInfo(
    id=steps.RECIPE_ID,
    version=steps.RECIPE_VERSION,
    label=LABEL,
    pipeline_description=(
        "NEMAR quality floor: load, flatline, drift, line noise, bad channels, bad windows, "
        "QC (eegprep)."
    ),
    recording_description=(
        "nemar-floor {}: annotation of one EEG recording "
        "(bad channels, bad windows, filters, QC); no samples are written."
    ).format(steps.RECIPE_VERSION),
    dataset_pipeline_description="NEMAR quality floor, dataset level.",
    dataset_description=(
        "nemar-floor {}: dataset-level quality record (aggregates and per-recording summary table)."
    ).format(steps.RECIPE_VERSION),
)


def channel_rows(result: FloorResult) -> list[list[Any]]:
    """Every channel of the file, in file order: nothing is dropped, nothing is invented.

    A channel is called good only when a criterion judged it: one that nothing judged is ``n/a``
    with the reason ``not_assessed``, and one that only the noise criterion judged says so.
    """
    position = {index: place for place, index in enumerate(result.signal_indices)}
    branch = result.bad_channels_branch
    rows: list[list[Any]] = []
    for index, name in enumerate(result.all_names):
        kind = result.all_types[index]
        place = position.get(index)
        if place is None:
            rows.append([name, kind, None, None, "not_assessed"])
        elif not result.kept_after_flatline[place]:
            rows.append([name, kind, "bad", FLAT_TEXT, "flatline"])
        elif branch is None or result.not_assessed[place]:
            why = None if branch is None else UNJUDGED_TEXT
            rows.append([name, kind, None, why, "not_assessed"])
        elif result.noise_only[place]:
            if result.kept_final[place]:
                rows.append([name, kind, "good", NOISE_ONLY_GOOD_TEXT, NOISE_ONLY_REASON])
            else:
                rows.append([name, kind, "bad", NOISE_ONLY_BAD_TEXT, NOISE_ONLY_REASON])
        elif not result.kept_final[place]:
            rows.append([name, kind, "bad", BAD_TEXT[branch], BAD_REASON[branch]])
        else:
            rows.append([name, kind, "good", None, None])
    return rows


def segment_rows(sample_mask: np.ndarray, srate_hz: float) -> list[list[Any]]:
    """One row per maximal run of False in the sample mask, in time order."""
    return [
        [start / srate_hz, length / srate_hz, "bad_window", "clean_windows"]
        for start, length in qc.runs(sample_mask)
    ]


def mask_rows(sample_mask: np.ndarray) -> list[list[Any]]:
    """One row per maximal run of False in the sample mask, in order, as sample indices of what the
    floor read: ``start_sample`` is the first bad sample (0-based) and ``stop_sample`` is exclusive,
    so a row says ``[start_sample, stop_sample)`` and the rows are ``segment_rows`` before the
    division by the rate."""
    return [
        [start, start + length, "bad_window", "clean_windows"]
        for start, length in qc.runs(sample_mask)
    ]


def grid_profile(profile: str | None, nemar_extra: Mapping[str, Any] | None) -> str:
    """The profile of the samples the floor read, for ``mask_grid``.

    A recipe with a remote input says what the samples were in ``nemar_extra["input"]["profile"]``
    (the Zarr input says ``serving``): that is the profile, so an embedder on that input is never
    labeled ``archive`` by a default. A ``profile`` argument that disagrees with it is refused. With
    neither, the floor read the archived recording itself.
    """
    declared = None
    given = (nemar_extra or {}).get("input")
    if isinstance(given, Mapping):
        declared = given.get("profile")
    if profile is not None and declared is not None and profile != declared:
        raise ValueError(
            "the profile {!r} is not the input's profile {!r}".format(profile, declared)
        )
    return next(found for found in (profile, declared, "archive") if found is not None)


def mask_grid(result: FloorResult, profile: str) -> dict[str, Any]:
    """The grid of the samples the floor read: what a sample index in ``_samplemask.tsv`` counts."""
    if profile not in PROFILES:
        raise ValueError("a profile is one of {}".format(", ".join(PROFILES)))
    return {
        "n_samples": int(result.work["pnts"]),
        "rate": float(result.srate_hz),
        "profile": profile,
    }


def line_frequency(result: FloorResult) -> int | None:
    """The dataset's mains as the floor processed the recording with it, its table's ``line_hz``: 50 or
    60 Hz, or None when the dataset has none (what nemar-ica hands a quality plugin as the floor's
    ``line_hz``)."""
    return result.line["mainsHz"]


# The summary metric names the floor writes (``summary_metrics``): bare names, so a plugin's headline
# metric, always ``<plugin>:<name>`` (``metric_not_prefixed``), never takes one.
SUMMARY_METRICS = (
    "nChannelsInput",
    "nSignalChannels",
    "nGoodChannels",
    "nNoiseOnlyChannels",
    "nNotAssessedChannels",
    "percentGoodChannels",
    "percentGoodSamples",
    "durationS",
    "samplingRateHz",
    "lineNoiseBeforeDb",
    "lineNoiseAfterDb",
)


PERCENT_EDGES = tuple(range(0, 101, 10))
DB_EDGES = (-10, -5, 0, 5, 10, 15, 20, 30, 40)
PERCENT = (0, 100)
COUNT = (0, None)

# The floor's recipe metrics (ADR 0137 C6): each recording's record holds them as neuroschema
# ``qualityMetric`` objects with the recipe as producer (``extensions.nemar.metrics``), valued by
# ``metric_values``; the five with a column and edges are summarized over the dataset. The line-noise
# metrics are the excess, before and after the line-noise step, at the dataset's mains (the table's
# ``line_hz``), the value the table holds, null in a dataset with no mains; the record's
# ``summaryMetrics`` keeps the excess at each frequency.
RECIPE_METRICS = (
    RecipeMetric("nChannelsInput", "count", "Channels in the recording, of every type.", COUNT),
    RecipeMetric(
        "nSignalChannels", "count", "Channels typed EEG, the ones the floor assesses.", COUNT
    ),
    RecipeMetric("nGoodChannels", "count", "EEG channels the floor judged good.", COUNT),
    RecipeMetric(
        "nNoiseOnlyChannels",
        "count",
        "EEG channels without coordinates, judged on the noise criterion only.",
        COUNT,
    ),
    RecipeMetric("nNotAssessedChannels", "count", "EEG channels no criterion could judge.", COUNT),
    RecipeMetric(
        "percentGoodChannels",
        "%",
        "Share of the EEG channels the floor judged good.",
        PERCENT,
        "pct_good_channels",
        PERCENT_EDGES,
    ),
    RecipeMetric(
        "percentGoodSamples",
        "%",
        "Share of the samples outside the bad segments the floor found.",
        PERCENT,
        "pct_good_samples",
        PERCENT_EDGES,
    ),
    RecipeMetric("durationS", "s", "Duration of the samples the floor read.", (0, None)),
    RecipeMetric("samplingRateHz", "Hz", "Sampling rate of the samples the floor read.", (0, None)),
    RecipeMetric(
        "lineNoiseBeforeDb",
        "dB",
        "Line-noise excess at the dataset's mains frequency, before the line-noise step.",
        None,
        "line_db_before",
        DB_EDGES,
    ),
    RecipeMetric(
        "lineNoiseAfterDb",
        "dB",
        "Line-noise excess at the dataset's mains frequency, after the line-noise step.",
        None,
        "line_db_after",
        DB_EDGES,
    ),
    RecipeMetric(
        "lineNoiseResidualDb",
        "dB",
        "The peak at the dataset's mains frequency over the spectrum 1 to 3 Hz to either side, "
        "after the line-noise step. Null unless the step kept a round.",
        None,
    ),
    RecipeMetric(
        "percentJudgedChannels",
        "%",
        "Share of the EEG channels the bad-channel step judged; at 50 or under the recording was "
        "left with too few.",
        PERCENT,
        "pct_judged_channels",
        PERCENT_EDGES,
    ),
)


def metric_values(result: FloorResult) -> dict[str, Any]:
    """The value of each of ``RECIPE_METRICS`` for one recording, by name: the values its row of the
    table carries where it has the column (``table_row``)."""
    channels, samples = result.metrics["channels"], result.metrics["samples"]
    line = result.line
    return {
        "nChannelsInput": channels["nInput"],
        "nSignalChannels": channels["nSignal"],
        "nGoodChannels": channels["nGood"],
        "nNoiseOnlyChannels": channels["nNoiseOnly"],
        "nNotAssessedChannels": channels["nNotAssessed"],
        "percentGoodChannels": channels["percentGood"],
        "percentGoodSamples": None if samples is None else samples["percentGood"],
        "durationS": result.metrics["durationS"],
        "samplingRateHz": result.metrics["samplingRateHz"],
        "lineNoiseBeforeDb": line["excessDbBefore"],
        "lineNoiseAfterDb": line["excessDbAfter"],
        "lineNoiseResidualDb": residual_db(result),
        "percentJudgedChannels": rounded(100.0 * result.judged_share, 4),
    }


def residual_db(result: FloorResult) -> float | None:
    """The peak statistic at the mains after the line-noise step (``lineNoise.peakDbAfter``), to three
    decimals, for a recording with a round kept; None otherwise."""
    line = result.line
    if not line["roundsKept"] or line["peakDbAfter"] is None:
        return None
    return round(line["peakDbAfter"], 3)


def segment_tables_written(result: FloorResult, extra_segments: Sequence[Any] = ()) -> bool:
    """Whether ``_badsegments.tsv`` and ``_samplemask.tsv`` are written: when the window step ran (its
    mask), the flatline step flagged a stretch channels share, or a recipe that embeds the floor
    flagged spans of its own; never empty."""
    return result.sample_mask is not None or bool(result.flat_spans) or bool(extra_segments)


def flat_rows(result: FloorResult) -> list[list[Any]]:
    """One row per flat stretch every channel shares, then one per stretch most channels share, as
    sample indices of what the floor read, stop exclusive, with the flatline step's label and reason."""
    return [
        [start, stop, steps.FLAT_ALL_LABEL, steps.FLAT_ALL_REASON]
        for start, stop in result.flat_stretches
    ] + [
        [start, stop, steps.FLAT_ALL_LABEL, steps.FLAT_SHARED_REASON]
        for start, stop, _channels in result.shared_stretches
    ]


def mask_order(rows: list[list[Any]]) -> list[list[Any]]:
    """The rows of ``_samplemask.tsv`` in the file's order: by start, stop, label and reason."""
    return sorted(rows, key=lambda row: tuple(row[:4]))


# The roles (``extensions.nemar.outputs``) of the files whose text the floor's record carries inline,
# and what each block says it is. ``_badsegments.tsv`` is ``_samplemask.tsv`` divided by the rate.
CHANNELS_ROLE = "channels.tsv"
SAMPLEMASK_ROLE = "samplemask.tsv"
FILTERS_ROLE = "filters.json"
QC_ROLE = "qc.json"
# The rows ``_samplemask.tsv`` holds, as the record's block of it says; the second when a stretch is flat
# in most channels, so a record without one says what it always said (``inline_about``).
SAMPLEMASK_ROWS = "one row per bad window and per stretch that is flat in every channel, "
SAMPLEMASK_SHARED_ROWS = (
    "one row per bad window and per stretch that is flat in every channel or in most channels, "
)
INLINE_ABOUT = {
    CHANNELS_ROLE: (
        "Channel decisions, the text of _channels.tsv",
        "The exact UTF-8 text of the file at location: tab-separated, one header line (name, type, "
        "status, status_description, nemar_reason), one row per channel of the recording in file "
        "order, n/a for a missing value.",
    ),
    SAMPLEMASK_ROLE: (
        "Bad segments as sample indices, the text of _samplemask.tsv",
        "The exact UTF-8 text of the file at location: tab-separated, one header line (start_sample, "
        "stop_sample, label, nemar_reason), {}[start_sample, stop_sample) in the samples the floor read "
        "(extensions.nemar.mask_grid).".format(SAMPLEMASK_ROWS),
    ),
    FILTERS_ROLE: (
        "Filters applied, the text of _filters.json",
        "The exact UTF-8 text of the file at location: a JSON object with the recipe stamp, the drift "
        "filter with its kernel's SHA-256, and the line-noise measurement with the dataset's mains, "
        "the status of the line-noise step and the Zapline-plus stages it kept: per round, per chunk "
        "its sample range, smoothing period, whether a peak was detected, the components removed and "
        "the removal as its two low-rank float64 factors, unmixing and mixing (base64).",
    ),
    QC_ROLE: (
        "Quality-control metrics, the text of _qc.json",
        "The exact UTF-8 text of the file at location: a JSON object with the recipe stamp and the "
        "floor's metrics.",
    ),
}
# The recipes whose record carries the floor's decisions inline: the floor's own, on either input. A
# recipe that embeds the floor writes the same files under its own name and carries none of them.
INLINE_RECIPES = frozenset({steps.RECIPE_ID})


@dataclass(frozen=True)
class FloorDecisions:
    """The floor's decisions on one recording, in memory, as the texts that carry them.

    By role: ``channels.tsv``, ``filters.json`` and ``qc.json`` always, and ``badsegments.tsv`` and
    ``samplemask.tsv`` when the segment tables are written (``segment_tables_written``). The files
    are written from these texts and the floor's record carries the same texts inline, so the two
    are one rendering and cannot differ.
    """

    texts: Mapping[str, str]

    def text(self, role: str) -> str | None:
        return self.texts.get(role)


def floor_decisions(
    result: FloorResult,
    stamp: Mapping[str, str],
    extra_segments: Sequence[tuple[int, int, str, str]] = (),
) -> FloorDecisions:
    """The texts of the floor's files for one recording: the channel table, the segment tables, the
    filters and the metrics, each stamped JSON with ``stamp`` (the recipe's name and version)."""
    texts = {CHANNELS_ROLE: channels_text(result)}
    tables = segment_texts(result, extra_segments)
    if tables is not None:
        texts["badsegments.tsv"], texts[SAMPLEMASK_ROLE] = tables
    texts[FILTERS_ROLE] = files.json_text({**stamp, **result.filters})
    texts[QC_ROLE] = files.json_text({**stamp, **result.metrics})
    return FloorDecisions(texts)


def channels_text(result: FloorResult) -> str:
    """The text of ``_channels.tsv``: every channel of the file, in file order (``channel_rows``)."""
    return files.tsv_text(CHANNEL_COLUMNS, channel_rows(result))


def segment_texts(
    result: FloorResult, extra_segments: Sequence[tuple[int, int, str, str]] = ()
) -> tuple[str, str] | None:
    """The texts of ``_badsegments.tsv`` and ``_samplemask.tsv``, or None when neither is written
    (``segment_tables_written``): the window step's bad windows and the spans a recipe that embeds the
    floor flagged (``extra_segments``, sample indices of the samples the floor read, stop exclusive),
    with the flat stretches the flatline step flagged (``flat_rows``), in time order, in
    seconds and as sample indices. What ``write_product`` writes, and what a recipe's
    own view names by its bytes (nemar-ica's activations and signal window)."""
    if not segment_tables_written(result, extra_segments):
        return None
    mask = result.sample_mask
    windows = mask_rows(mask) if mask is not None else []
    spans = mask_order(
        [list(row) for row in windows]
        + flat_rows(result)
        + [[int(start), int(stop), label, reason] for start, stop, label, reason in extra_segments]
    )
    rate = result.srate_hz
    seconds = [
        [start / rate, (stop - start) / rate, label, why] for start, stop, label, why in spans
    ]
    return (
        files.tsv_text(SEGMENT_COLUMNS, seconds, SEGMENT_DECIMALS),
        files.tsv_text(MASK_COLUMNS, spans),
    )


def flat_segments_about(flat: bool, shared: bool) -> str:
    """The flat stretches of the flatline step as the segment tables' descriptions name them."""
    if flat and shared:
        return "the stretches flat in every channel or in most channels"
    return "the stretches flat in {}".format("every channel" if flat else "most channels")


def inline_about(role: str, result: FloorResult) -> tuple[str, str]:
    """What the record says of the text it carries inline for ``role`` (``INLINE_ABOUT``), with the
    stretches flat in most channels named when there is one."""
    about, form = INLINE_ABOUT[role]
    if role == SAMPLEMASK_ROLE and result.shared_stretches:
        form = form.replace(SAMPLEMASK_ROWS, SAMPLEMASK_SHARED_ROWS)
    return about, form


def segment_descriptions(
    windows: bool, flagged: bool, flat: bool = False, shared: bool = False
) -> tuple[str, str]:
    """The descriptions of ``_badsegments.tsv`` and ``_samplemask.tsv``, naming only what ran: the
    window step's bad windows (``clean_windows``), the spans the recipe flagged, the stretches the
    flatline step found flat in every channel (``flat``) or in most (``shared``), or any of them
    together."""
    stretches = flat_segments_about(flat, shared)
    if windows and flagged:
        about = (
            "Bad segments found by clean_windows and the spans the recipe flagged",
            "Bad windows as sample indices of the samples read, stop exclusive, and the spans the "
            "recipe flagged",
        )
    elif windows:
        about = (
            "Bad segments found by clean_windows",
            "Bad windows as sample indices of the samples read, stop exclusive",
        )
    elif flagged:
        about = (
            "The spans the recipe flagged",
            "The spans the recipe flagged, as sample indices of the samples read, stop exclusive",
        )
    elif flat or shared:
        named = "T" + stretches[1:]
        return (
            named,
            "{}, as sample indices of the samples read, stop exclusive".format(named),
        )
    else:
        raise ValueError("no segment table is written when nothing found or flagged a span")
    if not (flat or shared):
        return about
    segments, mask = about
    return "{}, and {}".format(segments, stretches), "{}, and {}".format(mask, stretches)


def summary_metrics(result: FloorResult) -> dict[str, Any]:
    channels, samples = result.metrics["channels"], result.metrics["samples"]
    return {
        "nChannelsInput": channels["nInput"],
        "nSignalChannels": channels["nSignal"],
        "nGoodChannels": channels["nGood"],
        "nNoiseOnlyChannels": channels["nNoiseOnly"],
        "nNotAssessedChannels": channels["nNotAssessed"],
        "percentGoodChannels": channels["percentGood"],
        "percentGoodSamples": None if samples is None else samples["percentGood"],
        "durationS": result.metrics["durationS"],
        "samplingRateHz": result.metrics["samplingRateHz"],
        "lineNoiseBeforeDb": result.metrics["lineNoise"]["beforeDb"],
        "lineNoiseAfterDb": result.metrics["lineNoise"]["afterDb"],
    }


def table_row(recording: Recording, result: FloorResult, content_sha256: str) -> dict[str, Any]:
    channels, samples = result.metrics["channels"], result.metrics["samples"]
    line = result.line
    values = metric_values(result)
    skipped = ",".join("{}:{}".format(s["step_id"], s["reason"]) for s in result.plan.skipped)
    return {
        "path": recording.path,
        "datatype": "eeg",
        "status": "succeeded",
        "code": None,
        "step": None,
        "detail": None,
        "n_channels": channels["nInput"],
        "n_signal_channels": channels["nSignal"],
        "duration_s": result.metrics["durationS"],
        "srate_hz": result.metrics["samplingRateHz"],
        "plan_hash": result.plan.hash(),
        "pct_good_channels": channels["percentGood"],
        "pct_good_samples": None if samples is None else samples["percentGood"],
        "line_hz": line["mainsHz"],
        "line_basis": line["mainsBasis"],
        "line_db_before": values["lineNoiseBeforeDb"],
        "line_db_after": values["lineNoiseAfterDb"],
        "line_step": line["status"],
        "n_bad_channels": None
        if channels["nBad"] is None
        else channels["nFlatline"] + channels["nBad"],
        "n_not_assessed": channels["nNotAssessed"],
        "n_bad_segments": None if samples is None else samples["nBadSegments"],
        "skipped_steps": skipped or None,
        "record_content_sha256": content_sha256,
        # the bytes of the recording's signal file; set by the floor on the Zarr input when it wrote
        # one (``zarr_recipe.run_recording``), null otherwise (``skipped_steps`` says why it did not)
        "signal_size": None,
        "pct_judged_channels": values["percentJudgedChannels"],
    }


@dataclass(frozen=True)
class Product:
    """One file of a recording's product: its name, the step that made it and how to write it.

    ``write`` returns the optional fields the file's entry in the record carries (``shape``,
    ``dtype``, ``rowLabels``, ``columnLabels``, ``encoding``: see ``records.output_entry``), or None.
    ``location`` is set for a file a view names (``of_view_file``): the place it was named for, which
    must be the place ``write_product`` gives it. ``role`` is the file's role in
    ``extensions.nemar.outputs``, its suffix and extension unless given (the floor's signal file is
    ``signal``).
    """

    suffix: str
    extension: str
    step_id: str
    description: str
    write: Callable[[Path], Mapping[str, Any] | None]
    location: str | None = None
    role: str | None = None

    @classmethod
    def of_view_file(cls, file: views.ViewFile) -> Product:
        """A view's file (``views.ViewFile``) as a product: its exact text, under the step that made it.
        A recipe writes the files its own views name (a layout) this way, and ``write_product`` writes
        the files of the views it is given."""
        return cls(
            file.suffix,
            file.format,
            file.step_id,
            file.description,
            lambda path: files.write_text(path, file.text),
            file.location,
        )


def write_product(
    recording: Recording,
    context: RunContext,
    directory: Path,
    result: FloorResult,
    inputs: list[dict[str, Any]],
    *,
    info: RecipeInfo | None = None,
    extra_products: Sequence[Product] = (),
    summary_extra: Mapping[str, Any] | None = None,
    nemar_extra: Mapping[str, Any] | None = None,
    profile: str | None = None,
    extra_segments: Sequence[tuple[int, int, str, str]] = (),
    extra_segments_step: str | None = None,
    view_set: views.ViewSet | None = None,
    extra_metrics: Sequence[tuple[RecipeMetric, Any]] = (),
) -> RecordingProduct:
    """Write the recording's files and record into ``directory``; return what was written.

    ``extra_segments`` are spans an embedding recipe flags itself (nemar-ica's: the spans ASR repaired), as
    ``(start, stop, label, reason)`` sample indices of the samples the floor read, stop exclusive:
    they are rows of ``_badsegments.tsv`` and ``_samplemask.tsv`` beside the floor's, in time order,
    and when the window step was skipped they are the files' only rows, belonging to
    ``extra_segments_step``. The floor passes none.

    The defaults are the floor's own. A recipe that embeds the floor passes its ``info``: the
    floor's files (four, six when a segment table is written) are then named with its label, stamped with its name and version and described by its
    record, and ``result.plan`` is expected to be that recipe's plan. ``extra_products`` are its
    own files, written after the floor's and listed after them (each belongs to a step of the plan),
    and ``summary_extra`` its own summary metrics, which may not replace one of the floor's.
    ``nemar_extra`` are keys it adds to ``extensions.nemar`` (a recipe with a remote input says where
    the data came from; ``mask_grid`` is the floor's own and may not be among them). The profile of
    ``mask_grid`` says what the samples were: ``archive`` (the recording itself) or ``serving``
    (NEMAR's Zarr serving copy). It is ``nemar_extra["input"]["profile"]`` when the recipe states
    one, else ``profile`` (``archive`` when neither is given); a ``profile`` that disagrees with the
    stated one is refused (``grid_profile``). The identity is looked up when called, not when
    defined, so a caller that replaces ``INFO`` is honored.

    ``view_set`` are the recording's quality views (ADR 0137): the files they write are listed after
    every other file, each under its step, and the record gains ``extensions.nemar.views`` (and
    ``views_skipped`` when a view was skipped), which ``records.views_problems`` holds to the files
    written. Without it the product is what it always was, byte for byte.

    The record's ``extensions.nemar.metrics`` are the floor's ``RECIPE_METRICS`` with their values
    (``metric_values``) and then ``extra_metrics``, the embedding recipe's own metrics with theirs,
    each produced by ``info``'s recipe (``records.recipe_metrics``).

    The floor's files are written from one in-memory structure (``floor_decisions``), and when
    ``info`` is the floor's (``INLINE_RECIPES``) the record carries the same texts inline on the steps
    that wrote them (``INLINE_ABOUT``), which ``records.inline_problems`` holds to the files' entries.
    """
    for reserved in ("mask_grid", "views", "views_skipped", "metrics"):
        if reserved in (nemar_extra or {}):
            raise ValueError("{} is a key the floor writes".format(reserved))
    if (
        extra_segments
        and result.sample_mask is None
        and not result.flat_spans
        and extra_segments_step is None
    ):
        # the segment tables would belong to no step of the plan
        raise ValueError("spans a recipe flagged need its step when the window step did not run")
    grid = mask_grid(result, grid_profile(profile, nemar_extra))  # refused before any file is made
    info = INFO if info is None else info
    label = info.label

    def place(suffix: str, extension: str) -> str:
        return naming.product_path(recording.path, label, suffix, extension)

    stamp = {"recipe": info.id, "recipeVersion": info.version}
    if view_set is not None and view_set.recipe_id != info.id:
        raise ValueError("the views are another recipe's")
    view_products = [Product.of_view_file(file) for file in view_set.files()] if view_set else []
    for product in [*extra_products, *view_products]:
        if not result.plan.has_step(product.step_id):
            raise RecordingError(INTERNAL_ERROR, "record", "unknown_step")
        if product.location is not None and product.location != place(
            product.suffix, product.extension
        ):
            # a view named the file for another recording or another recipe's label: refused before
            # anything is written
            raise RecordingError(INTERNAL_ERROR, "record", "view_file_location")
    # the files in the order they are listed: what each is, the step that produced it, how it is
    # written; every one of the floor's is a text of the one in-memory structure
    decided = floor_decisions(result, stamp, extra_segments)
    channels = decided.texts[CHANNELS_ROLE]
    jobs = [
        Product(
            "channels",
            "tsv",
            "bad_channels" if result.plan.has_step("bad_channels") else "flatline",
            "BIDS channels table with status of every channel",
            lambda path: files.write_text(path, channels),
        )
    ]
    samples = decided.text(SAMPLEMASK_ROLE)
    if samples is not None:
        segments = decided.texts["badsegments.tsv"]
        mask = result.sample_mask
        # the step the tables belong to: the window step when it ran, else the flatline step when it
        # flagged a stretch, else the embedding recipe's own
        owner = (
            "bad_windows"
            if mask is not None
            else ("flatline" if result.flat_spans else extra_segments_step)
        )
        assert owner is not None  # refused above, before anything was written
        segments_about, mask_about = segment_descriptions(
            mask is not None,
            bool(extra_segments),
            bool(result.flat_stretches),
            bool(result.shared_stretches),
        )
        jobs.append(
            Product(
                "badsegments",
                "tsv",
                owner,
                segments_about,
                lambda path: files.write_text(path, segments),
            )
        )
        jobs.append(
            Product(
                "samplemask",
                "tsv",
                owner,
                mask_about,
                lambda path: files.write_text(path, samples),
            )
        )
    filters, metrics_text = decided.texts[FILTERS_ROLE], decided.texts[QC_ROLE]
    jobs += [
        Product(
            "filters",
            "json",
            "line_noise_measure",
            "Drift and line-noise filter record",
            lambda path: files.write_text(path, filters),
        ),
        Product(
            "qc",
            "json",
            "qc",
            "Quality control metrics",
            lambda path: files.write_text(path, metrics_text),
        ),
    ]
    jobs += extra_products
    jobs += view_products
    # a file written over another would be recorded once: names compared case-folded (a
    # case-insensitive file system holds one file for both), the record's among them
    names = [(job.suffix.casefold(), job.extension.casefold()) for job in jobs]
    names.append((views.RECORD_SUFFIX.casefold(), "json"))
    if len(set(names)) != len(names):
        raise RecordingError(INTERNAL_ERROR, "record", "duplicate_file")
    written: list[tuple[str, str, records.FileTarget, dict[str, Any]]] = []
    for job in jobs:
        location = place(job.suffix, job.extension)
        entry_fields = dict(job.write(directory / location) or {})
        role = job.role or "{}.{}".format(job.suffix, job.extension)
        target = records.FileTarget(job.step_id, location, job.extension.upper(), job.description)
        written.append((location, role, target, entry_fields))

    inline: list[records.InlineTarget] = []
    if info.id in INLINE_RECIPES:
        for location, role, target, _ in written:
            text = decided.text(role)
            if role in INLINE_ABOUT and text is not None:
                about, form = inline_about(role, result)
                inline.append(records.InlineTarget(target.step_id, location, about, form, text))
    metrics = summary_metrics(result)
    for name in summary_extra or {}:
        if name in metrics:
            raise ValueError("{} is a summary metric of the floor".format(name))
    metrics.update(summary_extra or {})
    values = metric_values(result)
    quality = records.recipe_metrics(
        [*((metric, values[metric.name]) for metric in RECIPE_METRICS), *extra_metrics],
        info.id,
        info.version,
    )
    record = records.build_recording_record(
        info,
        result.plan,
        recording=recording,
        file_targets=[target for _, _, target, _ in written],
        inputs=inputs,
        outputs=[
            records.output_entry(directory, location, role, **fields)
            for location, role, _, fields in written
        ],
        summary_metrics=metrics,
        context=context,
        nemar_extra={
            **(nemar_extra or {}),
            "mask_grid": grid,
            "metrics": quality,
            **(view_set.extension() if view_set is not None else {}),
        },
        inline_targets=inline,
    )
    problems = records.problems_of(record, context.validator)
    if problems:
        # the category (schema, timestamp, reference, views, metrics, inline, plan_hash) says what
        # kind; the text is not kept
        raise RecordingError(INTERNAL_ERROR, "record", problems[0][0])
    if records.size_of(record) > records.RECORDING_RECORD_BYTES_LIMIT:
        # a record nemar-cli would not read: the recording fails, and the files this call wrote go
        # with it, so nothing of it is left beside the record that was never written
        for location, _, _, _ in written:
            (directory / location).unlink(missing_ok=True)
        raise RecordingError(TOO_LARGE, "record", records.RECORD_TOO_LARGE)
    record_path = place(views.RECORD_SUFFIX, "json")
    files.write_json(directory / record_path, record)
    return RecordingProduct(
        files=[location for location, _, _, _ in written] + [record_path],
        record=record,
        record_path=record_path,
        row=table_row(recording, result, records.content_sha256(record)),
    )


def mains_of(context: RunContext) -> Mains | None:
    """The dataset's mains as the run decided it before its first recording (``RunContext.prepared``,
    the survey of ``mains.py``); None for a recording run outside a run, which ``process`` then treats
    as its own dataset."""
    block = context.prepared.get(MAINS_KEY)
    return None if block is None else mains_rule.of(mains_rule.held(block))


def run_recording(
    recording: Recording,
    context: RunContext,
    directory: Path,
    *,
    loaded: Loaded | None = None,
) -> RecordingProduct:
    """Load (unless a loaded recording is handed in, as tests do), process and write the product."""
    loaded = (
        loaded
        if loaded is not None
        else io.load(recording, max_channel_samples=context.max_channel_samples)
    )
    inputs = loaded.inputs
    return write_product(recording, context, directory, process(loaded, mains_of(context)), inputs)
