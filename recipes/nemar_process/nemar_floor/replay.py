"""The floor's working copy rebuilt from a loaded recording and its stored decisions (``decisions.py``).

``replay`` returns the ``FloorResult`` that ``pipeline.process`` returns on the same recording with
the floor's own values (``steps.FLOOR``), without running the floor's searches: what the floor
measured or detected is read from its decisions, and only what changes the samples is run again,
by the same eegprep calls in the same order (docs/recipes.md, "The floor's decisions and replaying the floor"):

1. ``load``, from the loaded recording, as the floor records it;
2. ``pop_select`` of the signal channels, as the floor selects them;
3. ``clean_flatlines`` run again: it removes the flat channels from the copy, and the channels it
   removes must be the ones the channel table calls flat;
4. ``clean_drifts`` run again, its kernel's SHA-256 held to ``_filters.json``;
5. the line-noise measurement read from ``_filters.json``, and the band-stops it lists applied, in
   its order, by the same ``pop_eegfiltnew`` call;
6. the location guard evaluated again: its branch must be the stored one, and on the RANSAC branch
   the channels it counts as unlocated lose their position as before (``qc.unlocated_cleared``);
7. the channels the table calls bad removed as eegprep's ``clean_channels`` and
   ``clean_channels_nolocs`` remove the channels they flag (``remove_channels``), RANSAC and the
   no-locations criterion are not run;
8. the bad windows, the line-noise excess and the metrics read from the decisions, not measured.

Whatever is recomputed is held to what the decisions state, and at the end every step's function,
parameters and measurements, the skipped steps, the rules and the plan hash are held to them too: a
difference raises ``ReplayMismatch`` naming the step and what differed, never a silent fallback.
A recording the floor failed or skipped is not replayed: it ends as the floor's row says, with the
floor's status, code and step (``RecordingError`` or ``RecordingSkipped``).

``ReplayMismatch`` and ``decisions.DecisionsError`` are plain exceptions, not recording outcomes: the
recipe that starts from the floor (nemar-ica, card P2) maps them explicitly, a ``ReplayMismatch`` to
``floor_refused`` at step ``floor_decisions`` with the detail ``replay_mismatch``, and a document
``DecisionsError`` refuses to ``record_mismatch`` (docs/recipes.md). Raised inside an eegprep step's
``guarded`` block they would become that step's failure, so none is raised inside one.

The bookkeeping of each step (its parameters, measurements and rules) repeats ``pipeline.process``'s
on purpose: P0 leaves ``pipeline.py`` untouched. When the in-job path and the replay are unified
(card P2), the two share the step helpers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
from eegprep import clean_drifts, clean_flatlines, pop_eegfiltnew, pop_select

# eegprep's own mask update after a channel removal, the function clean_channels and
# clean_channels_nolocs call (eegprep 0.5.0 at the commit tests/recipe_support.py pins). It is a
# private module: a change to it under a new pin is caught by gate I1
# (tests/recipes/test_floor_replay_identity.py), which compares the header it writes.
from eegprep.plugins.clean_rawdata.private.channel_removal import update_clean_channel_mask

from nemar_process.common import io, qc
from nemar_process.common import plan as plans
from nemar_process.common.capture import logged_warnings
from nemar_process.common.determinism import canonical_json, rounded
from nemar_process.common.errors import (
    ALL_CHANNELS_FLAT,
    INTERNAL_ERROR,
    NO_SIGNAL_CHANNELS,
    RecordingError,
    RecordingSkipped,
    guarded,
)
from nemar_process.common.io import Loaded
from nemar_process.nemar_floor import decisions, outputs, steps
from nemar_process.nemar_floor.pipeline import (
    Branch,
    FloorResult,
    channel_mask,
    judged_by,
    names_where,
)


class ReplayMismatch(Exception):
    """What the replay found differs from the stored decisions: ``step`` is where, ``detail`` what
    (one fixed word). Not a recording outcome: the caller maps it (module docstring)."""

    def __init__(self, step: str, detail: str) -> None:
        super().__init__("{}: {}".format(step, detail))
        self.step = step
        self.detail = detail


def _same(left: Any, right: Any) -> bool:
    """Equal as the record states them: compared as canonical JSON, so a tuple is its list."""
    return canonical_json(left) == canonical_json(right)


def remove_channels(eeg: dict[str, Any], removed: np.ndarray) -> dict[str, Any]:
    """Remove the channels ``removed`` flags (over the channels of ``eeg``) as eegprep's
    ``clean_channels`` and ``clean_channels_nolocs`` remove the channels they flag.

    Both set the dataset's samples to float64 in place, then, when a channel is flagged, call
    ``pop_select(EEG, nochannel=...)`` and update ``etc.clean_channel_mask`` with eegprep's own
    ``update_clean_channel_mask``; with nothing flagged they return the dataset as it is (float64).
    """
    removed = np.asarray(removed, dtype=bool)
    eeg["data"] = np.asarray(eeg["data"], dtype=np.float64)
    if removed.shape != (int(eeg["data"].shape[0]),):
        raise RecordingError(INTERNAL_ERROR, "bad_channels", "channel_mask_inconsistent")
    if np.any(removed):
        eeg = pop_select(eeg, nochannel=list(np.where(removed)[0]))
        update_clean_channel_mask(eeg, removed)
    return eeg


def _table_masks(document: Mapping[str, Any], signal_indices: list[int]) -> dict[str, np.ndarray]:
    """The channel table's decisions over the signal channels: flat, bad, judged on noise alone and
    not judged (``replay`` has held its names to the recording's)."""
    rows = document["channels"]
    signal = [rows[index] for index in signal_indices]
    return {
        "flat": np.array([row["nemar_reason"] == "flatline" for row in signal], dtype=bool),
        "bad": np.array([row["status"] == "bad" for row in signal], dtype=bool),
        "noise_only": np.array(
            [row["nemar_reason"] == outputs.NOISE_ONLY_REASON for row in signal], dtype=bool
        ),
        "not_assessed": np.array(
            [row["nemar_reason"] == "not_assessed" for row in signal], dtype=bool
        ),
    }


def _line_excess(stored: Mapping[str, Any]) -> dict[int, float | None]:
    """A ``beforeDb`` or ``afterDb`` of ``_filters.json`` by frequency, as the floor holds it."""
    return {frequency: stored[str(frequency)] for frequency in qc.LINE_FREQUENCIES}


def _sample_mask(windows: list[list[int]], n_samples: int) -> np.ndarray:
    mask = np.ones(n_samples, dtype=bool)
    for start, stop in windows:
        mask[start:stop] = False
    return mask


def replay(
    loaded: Loaded,
    document: Mapping[str, Any],
    *,
    recipe_id: str = steps.RECIPE_ID,
    recipe_version: str = steps.RECIPE_VERSION,
) -> FloorResult:
    """The floor's result on ``loaded`` rebuilt from its decisions. Consumes ``loaded.eeg``.

    The floor's own values are replayed (``steps.FLOOR``), never an embedding's: decisions made with
    other values are refused. ``recipe_id`` and ``recipe_version`` are ``process``'s and name the
    plan (a recipe that starts from the floor names it as its own); its floor part, named as the
    decisions' recipe, must hash to the decisions' plan hash (``Plan.hash_as``).
    """
    decisions.verify(document)
    row = document["row"]
    if not decisions.succeeded(document):
        ended = RecordingSkipped if row["status"] == "skipped" else RecordingError
        raise ended(row["code"], row["step"], row["detail"])
    if not _same(loaded.inputs, document["inputs"]):
        raise ReplayMismatch("load", "inputs")
    stored_steps = {step["step_id"]: step for step in document["steps"]}
    stored_skips = {skip["step_id"]: skip for skip in document["skipped_steps"]}
    filters_stored = document["filters"]
    line_stored = filters_stored["lineNoise"]
    recipe = plans.Plan(recipe_id, recipe_version)
    eeg = loaded.take()

    # 1 load
    with guarded("load"):
        n_input = int(eeg["nbchan"])
        srate = float(eeg["srate"])
        duration = int(eeg["pnts"]) / srate
        all_names, all_types = io.channel_labels(eeg), io.channel_types(eeg)
        recipe.add_step(
            "load",
            loaded.function,
            loaded.parameters,
            description=steps.DESCRIPTIONS["load"],
            quality={
                "nChannels": n_input,
                "nSamples": int(eeg["pnts"]),
                "samplingRateHz": rounded(srate, 6),
                "durationS": rounded(duration, 6),
                "dtype": str(eeg["data"].dtype),
                "etcNormalized": loaded.etc_normalized,
                "etcKeysDropped": loaded.etc_keys_dropped,
                "nChannelsWithLocations": loaded.n_channels_with_locations,
                "locationSource": loaded.location_source,
                "powerLineHzDeclared": loaded.power_line_hz_declared,
            },
        )
    table_names = [row["name"] for row in document["channels"]]
    if table_names != all_names:
        raise ReplayMismatch("load", "channel_names")

    # 2 signal channels
    with guarded("signal_channels"):
        indices = io.signal_channel_indices(eeg)
        if not indices:
            raise RecordingSkipped(NO_SIGNAL_CHANNELS)
        if len(indices) == n_input:
            recipe.add_skip("signal_channels", steps.SELECT_FUNCTION, "all_channels_are_signal")
            work = eeg
        else:
            work = pop_select(eeg, channel=indices)
            recipe.add_step(
                "signal_channels",
                steps.SELECT_FUNCTION,
                {"channel_types": steps.SIGNAL_CHANNEL_TYPES},
                description=steps.DESCRIPTIONS["signal_channels"],
                quality={
                    "nInputChannels": n_input,
                    "nSignalChannels": len(indices),
                    "excludedChannels": [n for i, n in enumerate(all_names) if i not in indices],
                },
            )
            recipe.add_rule("signal-channels-typed")
        signal_names = [all_names[i] for i in indices]
        n_signal = len(signal_names)
    del eeg
    table = _table_masks(document, indices)

    # 3 flatline, run again: its removal changes the copy, and it must remove the table's flat channels
    with guarded("flatline"):
        with logged_warnings(steps.FLATLINE_LOGGER) as notices:
            work = clean_flatlines(work, **steps.FLATLINE_CALL)
        kept_after_flatline = channel_mask(work, n_signal, "flatline")
        if notices and kept_after_flatline.all():
            raise RecordingError(ALL_CHANNELS_FLAT, "flatline")
        flat = names_where(signal_names, ~kept_after_flatline)
        recipe.add_step(
            "flatline",
            steps.FLATLINE_FUNCTION,
            steps.FLATLINE_CALL,
            description=steps.DESCRIPTIONS["flatline"],
            quality={"nRemoved": len(flat), "removedChannels": flat},
        )
    if not np.array_equal(~kept_after_flatline, table["flat"]):
        raise ReplayMismatch("flatline", "flat_channels")

    # 4 drift, run again and held to the stored filter
    with guarded("drift"):
        work = clean_drifts(work, **steps.DRIFT_CALL)
        kernel = np.asarray(work["etc"]["clean_drifts_kernel"], dtype="<f8")
        kernel_sha256 = hashlib.sha256(kernel.tobytes()).hexdigest()
        drift_filter: dict[str, Any] = {
            "function": steps.DRIFT_FUNCTION,
            "transitionHz": list(steps.DRIFT_CALL["transition"]),
            "attenuationDb": steps.DRIFT_CALL["attenuation"],
            "method": steps.DRIFT_CALL["method"],
            "zeroPhase": True,
            "kernelLength": int(kernel.size),
            "kernelSha256": kernel_sha256,
        }
        recipe.add_step(
            "drift",
            steps.DRIFT_FUNCTION,
            dict(steps.DRIFT_CALL),
            description=steps.DESCRIPTIONS["drift"],
            quality={"kernelLength": int(kernel.size), "kernelSha256": kernel_sha256},
        )
    if not _same(drift_filter, filters_stored["drift"]):
        raise ReplayMismatch("drift", "kernel")

    # 5 line noise: the measurement is read, not made
    line_before = _line_excess(line_stored["beforeDb"])
    measure = recipe.add_step(
        "line_noise_measure",
        steps.MEASURE_FUNCTION,
        qc.line_noise_parameters(),
        description=steps.DESCRIPTIONS["line_noise_measure"],
    )

    # 6 the band-stops _filters.json lists, in its order (ascending, as the floor applies them)
    listed = [int(entry["frequencyHz"]) for entry in line_stored["filters"]]
    if listed != sorted(set(listed)) or not set(listed) <= set(qc.LINE_FREQUENCIES):
        raise ReplayMismatch("line_noise_measure", "band_stops")
    removed_hz: list[int] = []
    band_stops: list[dict[str, Any]] = []
    for frequency in qc.LINE_FREQUENCIES:
        step_id = "line_noise_{}".format(frequency)
        # what the stored excess decides exactly: a frequency it could not measure (None) has no
        # band-stop and is skipped as not measurable; no threshold is applied to the rounded values
        measurable = line_before[frequency] is not None
        if frequency not in listed:
            skip = stored_skips.get(step_id)
            expected = "below_threshold" if measurable else "frequency_not_measurable"
            if skip is None or skip["reason"] != expected:
                raise ReplayMismatch(step_id, "skip")
            recipe.add_skip(step_id, steps.BAND_STOP_FUNCTION, skip["reason"])
            continue
        if not measurable:
            raise ReplayMismatch(step_id, "band_stop")
        with guarded(step_id):
            work = pop_eegfiltnew(work, **steps.band_stop_call(frequency))
            design = plans.recorded_band_stop(srate, frequency)
            recipe.add_step(
                step_id,
                steps.BAND_STOP_FUNCTION,
                steps.band_stop_parameters(frequency),
                description=steps.DESCRIPTIONS[step_id],
                quality={"frequencyHz": frequency, **design},
            )
            recipe.add_rule("line-noise-{}".format(frequency))
        removed_hz.append(frequency)
        band_stops.append({"frequencyHz": frequency, **design})
    line_after = _line_excess(line_stored["afterDb"])
    measure.quality = {
        "beforeDb": {str(f): rounded(v, 3) for f, v in line_before.items()},
        "afterDb": {str(f): rounded(v, 3) for f, v in line_after.items()},
        "remeasured": bool(removed_hz),
        "removedHz": removed_hz,
    }

    # 7 bad channels: the guard and the rules decide the branch as before; the table decides what goes
    short = duration < steps.SHORT_RECORDING_S
    if short:
        recipe.add_rule("short-recording")
    entering = int(work["nbchan"])
    branch: Branch | None = None
    located: tuple[bool, ...] = ()
    function, parameters = "", {}
    removed = table["bad"][kept_after_flatline]
    if short:
        recipe.add_skip("bad_channels", steps.RANSAC_FUNCTION, "too_short")
    elif entering < steps.FEW_CHANNELS:
        recipe.add_rule("few-channels")
        recipe.add_skip("bad_channels", steps.RANSAC_FUNCTION, "few_channels")
    else:
        with guarded("bad_channels"):
            guard = qc.location_guard(work["chanlocs"])
            located = guard.located
            if len(located) != entering:
                raise RecordingError(INTERNAL_ERROR, "bad_channels", "channel_mask_inconsistent")
            if guard.usable:
                branch = "ransac"
                recipe.add_rule("locations-usable")
                work = remove_channels(qc.unlocated_cleared(work, located), removed)
                function, parameters = steps.RANSAC_FUNCTION, steps.ransac_parameters()
            elif srate > steps.MIN_NOLOCS_SRATE_HZ:
                branch = "nolocs"
                work = remove_channels(work, removed)
                function, parameters = steps.NOLOCS_FUNCTION, steps.nolocs_parameters()
            else:
                recipe.add_skip("bad_channels", steps.NOLOCS_FUNCTION, "sampling_rate_too_low")
    stored_branch = stored_steps.get("bad_channels", {}).get("quality", {}).get("branch")
    if branch != stored_branch:
        raise ReplayMismatch("bad_channels", "branch")
    if branch is None and removed.any():
        raise ReplayMismatch("bad_channels", "bad_channels")
    with guarded("bad_channels"):
        kept_final = (
            channel_mask(work, n_signal, "bad_channels")
            if branch is not None
            else kept_after_flatline
        )
        noise_only, not_assessed = judged_by(kept_after_flatline, branch, located, srate)
        if branch is not None:
            gone = names_where(signal_names, kept_after_flatline & ~kept_final)
            quality: dict[str, Any] = {
                "branch": branch,
                "nUsableLocations": sum(located),
                "nRemoved": len(gone),
                "removedChannels": gone,
                "noiseOnlyChannels": names_where(signal_names, noise_only),
                "notAssessedChannels": names_where(signal_names, not_assessed),
            }
            if branch == "ransac":
                quality["noiseCriterionApplied"] = srate > steps.NOISE_CRITERION_SRATE_HZ
            recipe.add_step(
                "bad_channels",
                function,
                parameters,
                description=steps.DESCRIPTIONS["bad_channels"],
                quality=quality,
            )
    if not np.array_equal(~kept_final, table["bad"]):
        raise ReplayMismatch("bad_channels", "bad_channels")
    if not np.array_equal(noise_only, table["noise_only"]):
        raise ReplayMismatch("bad_channels", "noise_only")
    if not np.array_equal(not_assessed, table["not_assessed"]):
        raise ReplayMismatch("bad_channels", "not_assessed")

    # 8 bad windows: the stored mask, on the grid the floor read
    sample_mask: np.ndarray | None = None
    windows = document["bad_windows"]
    if short:
        recipe.add_skip("bad_windows", steps.WINDOWS_FUNCTION, "too_short")
        if windows is not None:
            raise ReplayMismatch("bad_windows", "sample_mask")
    else:
        n_samples = int(document["mask_grid"]["n_samples"])
        if windows is None or n_samples != int(work["pnts"]):
            raise ReplayMismatch("bad_windows", "sample_mask")
        sample_mask = _sample_mask(windows, n_samples)
        counts = qc.sample_counts(sample_mask)
        recipe.add_step(
            "bad_windows",
            steps.WINDOWS_FUNCTION,
            steps.windows_parameters(),
            description=steps.DESCRIPTIONS["bad_windows"],
            quality={
                "nSegments": counts["nBadSegments"],
                "nSamplesRemoved": counts["nBad"],
                "percentGoodSamples": counts["percentGood"],
            },
        )

    # 9 qc: the stored metrics
    metrics = dict(document["metrics"])
    recipe.add_step(
        "qc",
        steps.QC_FUNCTION,
        steps.qc_parameters(),
        description=steps.DESCRIPTIONS["qc"],
        quality={
            "percentGoodChannels": metrics["channels"]["percentGood"],
            "percentGoodSamples": None
            if metrics["samples"] is None
            else metrics["samples"]["percentGood"],
        },
    )

    filters = {
        "drift": drift_filter,
        "lineNoise": {
            "thresholdDb": qc.LINE_THRESHOLD_DB,
            "candidatesHz": list(qc.LINE_FREQUENCIES),
            "powerLineHzDeclared": loaded.power_line_hz_declared,
            "beforeDb": measure.quality["beforeDb"],
            "afterDb": measure.quality["afterDb"],
            "remeasured": bool(removed_hz),
            "filters": band_stops,
        },
    }
    if not _same(filters, filters_stored):
        raise ReplayMismatch("line_noise_measure", "filters")
    _hold_plan(recipe, document)
    result = FloorResult(
        plan=recipe,
        work=work,
        all_names=all_names,
        all_types=all_types,
        signal_indices=indices,
        signal_names=signal_names,
        kept_after_flatline=kept_after_flatline,
        kept_final=kept_final,
        noise_only=noise_only,
        not_assessed=not_assessed,
        bad_channels_branch=branch,
        sample_mask=sample_mask,
        metrics=metrics,
        filters=filters,
        duration_s=duration,
        srate_hz=srate,
        n_input=n_input,
        line_before=line_before,
        line_after=line_after,
    )
    # The excess is stored to three decimals, so the larger of the two can tie where the floor's did
    # not: on such a tie the row's line frequency decides, and only stored values that do not tie and
    # still name another frequency than the row are refused. On a tie ``outputs.line_frequency`` of
    # this result names 50 Hz whatever the row says, so a writer that starts from the floor takes
    # ``line_hz`` from the row (card P2).
    if outputs.line_frequency(result) != row["line_hz"] and not _tied(line_before, row["line_hz"]):
        raise ReplayMismatch("line_noise_measure", "line_hz")
    return result


def _tied(line_before: Mapping[int, float | None], line_hz: Any) -> bool:
    """Whether the stored excess of every line frequency is measured and equal, and the row names one
    of them: a tie the floor's unrounded values broke."""
    values = [line_before[frequency] for frequency in qc.LINE_FREQUENCIES]
    return line_hz in qc.LINE_FREQUENCIES and None not in values and len(set(values)) == 1


def _hold_plan(recipe: plans.Plan, document: Mapping[str, Any]) -> None:
    """Every step as the decisions state it (function, parameters, description, measurements), the
    skipped steps, the rules and, named as the decisions' recipe, the plan hash."""
    stored = document["steps"]
    if [step.step_id for step in recipe.steps] != [step["step_id"] for step in stored]:
        raise ReplayMismatch("plan", "steps")
    for step, kept in zip(recipe.steps, stored, strict=True):
        for name, value in (
            ("function", step.function),
            ("parameters", step.parameters),
            ("description", step.description),
            ("quality", step.quality),
        ):
            if not _same(value, kept[name]):
                raise ReplayMismatch(step.step_id, name)
    if not _same(recipe.skipped, document["skipped_steps"]):
        raise ReplayMismatch("plan", "skipped_steps")
    if not _same(recipe.rules, document["rules"]):
        raise ReplayMismatch("plan", "rules")
    named = document["recipe"]
    if recipe.hash_as(named["id"], named["version"], "qc") != document["plan_hash"]:
        raise ReplayMismatch("plan", "plan_hash")
