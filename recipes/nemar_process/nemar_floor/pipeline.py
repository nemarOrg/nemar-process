"""The floor on one loaded recording: a short, fixed sequence of eegprep calls, no file I/O.

``process`` takes a ``Loaded`` recording and returns a ``FloorResult``: the working copy, the masks
eegprep reported, the plan as executed and the measurements. Nothing that carries samples is ever
written (the product is TSV and JSON, written by ``outputs.py``), so the raw samples are never
altered in outputs by construction.

Steps 2 to 8 act on one working copy, which becomes the loaded dataset after the signal channels are
selected (the raw copy is dropped at once: a long recording is gigabytes per float64 copy). Every
step rebinds ``work = step(work, ...)`` and never relies on whether eegprep copied or mutated (the
steps differ: sccn/eegprep#541).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from eegprep import (
    clean_channels,
    clean_channels_nolocs,
    clean_drifts,
    clean_flatlines,
    clean_windows,
    pop_select,
)

from nemar_process.common import io, qc
from nemar_process.common import plan as plans
from nemar_process.common.capture import logged_warnings
from nemar_process.common.determinism import rounded
from nemar_process.common.errors import (
    ALL_CHANNELS_FLAGGED,
    ALL_CHANNELS_FLAT,
    INTERNAL_ERROR,
    NO_SIGNAL_CHANNELS,
    RecordingError,
    RecordingSkipped,
    guarded,
)
from nemar_process.common.io import Loaded
from nemar_process.nemar_floor import linenoise, steps

Branch = Literal["ransac", "nolocs"]


@dataclass
class FloorResult:
    """What the floor found, in memory: the working copy, the masks, the plan, the measurements.

    ``signal_names`` and the two keep vectors (over the signal channels, True is kept) are carried
    together so a later recipe can record the good-channel set without recomputing it.
    ``noise_only`` marks the signal channels the bad-channel step judged on its noise criterion
    alone (no coordinates, so no correlation), ``not_assessed`` those that passed the flatline step
    and that step did not judge at all; both are over the signal channels.
    """

    plan: plans.Plan
    work: dict[str, Any]
    all_names: list[str]
    all_types: list[str | None]
    signal_indices: list[int]
    signal_names: list[str]
    kept_after_flatline: np.ndarray
    kept_final: np.ndarray
    noise_only: np.ndarray
    not_assessed: np.ndarray
    bad_channels_branch: Branch | None
    sample_mask: np.ndarray | None
    metrics: dict[str, Any]
    filters: dict[str, Any]
    duration_s: float
    srate_hz: float
    n_input: int
    line_before: dict[int, float | None]
    line_after: dict[int, float | None]
    # the line frequency the floor named in its table (``line_hz``) when the result was replayed from its
    # stored decisions, whose excess is rounded and can tie where the floor's did not; None when the
    # floor ran here, and the frequency is read from ``line_before`` (``outputs.line_frequency``)
    line_hz: int | None = None


def channel_mask(work: dict[str, Any], n_signal: int, step_id: str) -> np.ndarray:
    """``etc.clean_channel_mask`` over the signal channels (True is kept); absent means all kept."""
    raw = work["etc"].get("clean_channel_mask")
    mask = np.ones(n_signal, dtype=bool) if raw is None else np.asarray(raw, dtype=bool)
    if mask.shape != (n_signal,) or int(mask.sum()) != int(work["nbchan"]):
        raise RecordingError(INTERNAL_ERROR, step_id, "channel_mask_inconsistent")
    return mask


def judged_by(
    kept_after_flatline: np.ndarray,
    branch: Branch | None,
    located: tuple[bool, ...],
    srate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Which signal channels only the noise criterion judged, and which nothing judged.

    ``located`` is per channel that reached the bad-channel step. Without a step (``branch`` None)
    nothing judged any of them. The nolocs criterion compares every channel with the others. RANSAC
    correlates the channels that have coordinates, and its noise criterion looks at every channel
    when the sampling rate is above ``NOISE_CRITERION_SRATE_HZ``; a channel without coordinates is
    then judged on noise alone, and below that rate it is not judged at all.
    """
    nobody = np.zeros(kept_after_flatline.shape, dtype=bool)
    if branch is None:
        return nobody, kept_after_flatline.copy()
    if branch == "nolocs":
        return nobody, nobody.copy()
    unlocated = nobody.copy()
    unlocated[kept_after_flatline] = ~np.asarray(located, dtype=bool)
    if srate > steps.NOISE_CRITERION_SRATE_HZ:
        return unlocated, nobody
    return nobody, unlocated


def names_where(names: list[str], mask: np.ndarray) -> list[str]:
    return [name for name, flag in zip(names, mask, strict=True) if flag]


@dataclass
class Opened:
    """A recording after the first two steps: the working copy of its signal channels, and what the
    load step read of the file."""

    work: dict[str, Any]
    n_input: int
    srate: float
    duration: float
    all_names: list[str]
    all_types: list[str | None]
    indices: list[int]
    signal_names: list[str]


# The steps below are the floor's, each with the bookkeeping that records it. ``process`` runs them on
# a recording; ``replay.replay`` runs the same functions on the same recording with what the floor
# decided read from its stored decisions in place of what it measured, so the two are one function of
# the data (docs/recipes.md, "The floor's decisions and replaying the floor").


def open_recording(recipe: plans.Plan, loaded: Loaded) -> Opened:
    """Steps 1 and 2: the load as the loader reported it, then the signal channels (the raw copy is
    dropped at once). Consumes ``loaded.eeg``."""
    eeg = loaded.take()  # the floor owns it from here; the raw copy is not kept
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
    del eeg
    return Opened(work, n_input, srate, duration, all_names, all_types, indices, signal_names)


def flatline(
    recipe: plans.Plan, work: dict[str, Any], signal_names: list[str]
) -> tuple[dict[str, Any], np.ndarray]:
    """Step 3, on the unfiltered copy: the copy without its flat channels, and the keep vector."""
    with guarded("flatline"):
        with logged_warnings(steps.FLATLINE_LOGGER) as notices:
            work = clean_flatlines(work, **steps.FLATLINE_CALL)
        kept = channel_mask(work, len(signal_names), "flatline")
        if notices and kept.all():
            # every channel has a flat portion: eegprep refused to remove any, and a floor that went
            # on would call them all good. The cost is that a pause every channel shares fails the
            # recording.
            raise RecordingError(ALL_CHANNELS_FLAT, "flatline")
        flat = names_where(signal_names, ~kept)
        recipe.add_step(
            "flatline",
            steps.FLATLINE_FUNCTION,
            steps.FLATLINE_CALL,
            description=steps.DESCRIPTIONS["flatline"],
            quality={"nRemoved": len(flat), "removedChannels": flat},
        )
    return work, kept


def drift(recipe: plans.Plan, work: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Step 4: ``clean_drifts``; the filtered copy and the drift entry of ``_filters.json``."""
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
    return work, drift_filter


def measure_step(recipe: plans.Plan) -> plans.PlanStep:
    """Step 5's entry in the plan; its measurements are set once line noise was removed
    (``measured``)."""
    return recipe.add_step(
        "line_noise_measure",
        steps.MEASURE_FUNCTION,
        qc.line_noise_parameters(),
        description=steps.DESCRIPTIONS["line_noise_measure"],
    )


def line_noise_skip(line_before: dict[int, float | None], duration: float) -> str | None:
    """Whether the line-noise step is skipped, and why: ``frequency_not_measurable`` when neither line
    frequency can be measured (the rate leaves no neighborhood for either under Nyquist, as at 100 Hz),
    ``too_short`` below ``steps.ZAPLINE_MIN_DURATION_S``; None when Zapline-plus runs."""
    if all(line_before[frequency] is None for frequency in qc.LINE_FREQUENCIES):
        return "frequency_not_measurable"
    if duration < steps.ZAPLINE_MIN_DURATION_S:
        return "too_short"
    return None


def line_noise_skipped(recipe: plans.Plan, reason: str) -> None:
    """Step 6 skipped: the rule's reason (``line_noise_skip``) is recorded; nothing is fitted or
    applied and ``_filters.json`` stores no filters."""
    recipe.add_skip("line_noise", steps.ZAPLINE_FUNCTION, reason)


def fit_and_apply(
    recipe: plans.Plan, work: dict[str, Any]
) -> tuple[dict[str, Any], list[float], dict[str, Any]]:
    """Step 6 as the floor runs it: Zapline-plus fitted on the copy (``linenoise.fit``), then its
    filters applied as stored (``apply_stored``). Only the floor calls this; ``replay`` never fits."""
    with guarded("line_noise"):
        stored = linenoise.fit(work)
    return apply_stored(recipe, work, stored)


def apply_stored(
    recipe: plans.Plan, work: dict[str, Any], stored: Mapping[str, Any]
) -> tuple[dict[str, Any], list[float], dict[str, Any]]:
    """Step 6 from stored filters: the copy with ``stored`` applied by ``linenoise.apply``
    (``eegprep.zapline_plus_apply``), the noise frequencies it cleaned, in order, and the stored
    filters. ``stored`` is required, so nothing here can fit again: the floor passes what it just
    fitted, ``replay`` what the floor stored, and the two give the same bytes (gate I1). No line noise
    is a step that ran: no frequency, no chunk, the samples unchanged."""
    with guarded("line_noise"):
        work = linenoise.apply(work, stored)
        recipe.add_step(
            "line_noise",
            steps.ZAPLINE_FUNCTION,
            steps.removal_parameters(),
            description=steps.DESCRIPTIONS["line_noise"],
            quality=linenoise.quality(stored),
        )
    return work, list(stored["noiseFrequenciesHz"]), dict(stored)


def measured(
    measure: plans.PlanStep,
    line_before: dict[int, float | None],
    line_after: dict[int, float | None],
    removed_hz: list[float],
) -> None:
    """Step 5's measurements: the excess before and after the line-noise step, and the noise
    frequencies it cleaned (measured again only when it cleaned one)."""
    measure.quality = {
        "beforeDb": {str(f): rounded(v, 3) for f, v in line_before.items()},
        "afterDb": {str(f): rounded(v, 3) for f, v in line_after.items()},
        "remeasured": bool(removed_hz),
        "removedHz": removed_hz,
    }


# What removes the channels a branch of the bad-channel step judged bad: the branch, the copy (on the
# RANSAC branch with the unlocated channels' positions cleared) and the number of channels entering.
Remover = Callable[[Branch, dict[str, Any], int], dict[str, Any]]


def bad_channels(
    recipe: plans.Plan, work: dict[str, Any], srate: float, duration: float, remove: Remover
) -> tuple[dict[str, Any], Branch | None, tuple[bool, ...]]:
    """Step 7: the rules and the location guard choose the branch, as the floor's own; ``remove``
    removes the channels it judges bad. The copy, the branch (None when the step was skipped) and
    which entering channels the guard counts as located."""
    short = duration < steps.SHORT_RECORDING_S
    if short:
        recipe.add_rule("short-recording")
    entering = int(work["nbchan"])
    branch: Branch | None = None
    located: tuple[bool, ...] = ()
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
                # the channels the guard counted as unlocated carry no position for RANSAC
                work = remove(branch, qc.unlocated_cleared(work, located), entering)
            elif srate > steps.MIN_NOLOCS_SRATE_HZ:
                branch = "nolocs"
                work = remove(branch, work, entering)
            else:
                recipe.add_skip("bad_channels", steps.NOLOCS_FUNCTION, "sampling_rate_too_low")
    return work, branch, located


def judged(
    recipe: plans.Plan,
    work: dict[str, Any],
    signal_names: list[str],
    kept_after_flatline: np.ndarray,
    branch: Branch | None,
    located: tuple[bool, ...],
    srate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 7's record: the channels kept, those judged on noise alone and those not judged, over the
    signal channels, and the step with its measurements when it ran."""
    with guarded("bad_channels"):
        kept_final = (
            channel_mask(work, len(signal_names), "bad_channels")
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
                function, parameters = steps.RANSAC_FUNCTION, steps.ransac_parameters()
            else:
                function, parameters = steps.NOLOCS_FUNCTION, steps.nolocs_parameters()
            recipe.add_step(
                "bad_channels",
                function,
                parameters,
                description=steps.DESCRIPTIONS["bad_channels"],
                quality=quality,
            )
    return kept_final, noise_only, not_assessed


def windows_skip(duration: float) -> str | None:
    """Whether step 8 is skipped, and why: ``too_short`` below ``steps.SHORT_RECORDING_S``; None when
    the window step runs. ``process`` and ``replay`` both decide it here."""
    if duration < steps.SHORT_RECORDING_S:
        return "too_short"
    return None


def windows_skipped(recipe: plans.Plan, reason: str) -> None:
    """Step 8 skipped: the rule's reason (``windows_skip``) is recorded; no mask is computed."""
    recipe.add_skip("bad_windows", steps.WINDOWS_FUNCTION, reason)


def windows_step(recipe: plans.Plan, sample_mask: np.ndarray) -> None:
    """Step 8's record: the bad windows of the sample mask."""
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


def qc_step(recipe: plans.Plan, metrics: dict[str, Any]) -> None:
    """Step 9's record: the share of good channels and samples."""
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


def filters_of(
    drift_filter: dict[str, Any],
    power_line_hz_declared: float | int | None,
    measure: plans.PlanStep,
    removed_hz: list[float],
    stored: dict[str, Any] | None,
) -> dict[str, Any]:
    """The content of ``_filters.json``: the drift filter, the line-noise measurement and the
    Zapline-plus filters applied (``zapline``: what ``linenoise.apply`` applies; null when the step was
    skipped)."""
    return {
        "drift": drift_filter,
        "lineNoise": {
            "candidatesHz": list(qc.LINE_FREQUENCIES),
            "powerLineHzDeclared": power_line_hz_declared,
            "beforeDb": measure.quality["beforeDb"],
            "afterDb": measure.quality["afterDb"],
            "remeasured": bool(removed_hz),
            "zapline": stored,
        },
    }


def _found(branch: Branch, work: dict[str, Any], entering: int) -> dict[str, Any]:
    """The floor's own removal: RANSAC, or the no-locations criterion with its checks."""
    if branch == "ransac":
        return clean_channels(work, **steps.ransac_call())
    work, flagged = clean_channels_nolocs(work, **steps.NOLOCS_CALL)
    flagged = np.asarray(flagged, dtype=bool)
    if flagged.shape != (entering,):
        raise RecordingError(INTERNAL_ERROR, "bad_channels", "channel_mask_inconsistent")
    if flagged.all():
        # every channel is flagged: eegprep removes none and returns the recording unchanged, so
        # there is nothing honest to annotate (the RANSAC branch raises past 75 percent)
        raise RecordingError(ALL_CHANNELS_FLAGGED, "bad_channels")
    if int((~flagged).sum()) != int(work["nbchan"]):
        raise RecordingError(INTERNAL_ERROR, "bad_channels", "channel_mask_inconsistent")
    return work


def process(
    loaded: Loaded,
    *,
    recipe_id: str = steps.RECIPE_ID,
    recipe_version: str = steps.RECIPE_VERSION,
) -> FloorResult:
    """Run the floor on a loaded recording. Consumes ``loaded.eeg``.

    A recipe that starts from the floor (nemar-ica) passes its own ``recipe_id`` and
    ``recipe_version``, which name the plan; the steps and their parameters are the floor's either
    way, so the floor's part of that plan hashes, under the floor's name and version
    (``Plan.hash_as``), to the floor's own plan hash.

    Every step, the bookkeeping that records it included, runs inside ``guarded(step)``: whatever
    it raises is that step's failure, with the step named, and never an anonymous internal error.
    """
    recipe = plans.Plan(recipe_id, recipe_version)
    power_line_hz_declared = loaded.power_line_hz_declared
    opened = open_recording(recipe, loaded)
    srate, signal_names = opened.srate, opened.signal_names
    work, kept_after_flatline = flatline(recipe, opened.work, signal_names)
    work, drift_filter = drift(recipe, work)

    # 5 line noise: measure; 6 Zapline-plus
    with guarded("line_noise_measure"):
        line_before = qc.line_noise_excess(work)
        measure = measure_step(recipe)
    skip = line_noise_skip(line_before, opened.duration)
    stored: dict[str, Any] | None = None
    removed_hz: list[float] = []
    if skip is not None:
        line_noise_skipped(recipe, skip)
    else:
        work, removed_hz, stored = fit_and_apply(recipe, work)
    with guarded("line_noise_measure"):
        line_after = qc.line_noise_excess(work) if removed_hz else dict(line_before)
        measured(measure, line_before, line_after, removed_hz)

    # the robust amplitude of every channel that passed the flatline step, before bad channels go; its
    # own step id (steps.PRE_CHECKS, counted at `preprocess`), because the qc step runs last
    with guarded("qc_amplitude"):
        robust = qc.robust_amplitude(work["data"])
        robust_names = names_where(signal_names, kept_after_flatline)

    # 7 bad channels
    work, branch, located = bad_channels(recipe, work, srate, opened.duration, _found)
    kept_final, noise_only, not_assessed = judged(
        recipe, work, signal_names, kept_after_flatline, branch, located, srate
    )

    # 8 bad windows: keep the sample mask, discard the cleaned copy
    sample_mask: np.ndarray | None = None
    window_skip = windows_skip(opened.duration)
    if window_skip is not None:
        windows_skipped(recipe, window_skip)
    else:
        with guarded("bad_windows"):
            discarded, mask = clean_windows(work, **steps.WINDOWS_CALL)
            del discarded
            sample_mask = np.asarray(mask, dtype=bool)
            if sample_mask.shape != (int(work["pnts"]),):
                raise RecordingError(INTERNAL_ERROR, "bad_windows", "sample_mask_inconsistent")
            windows_step(recipe, sample_mask)

    # 9 qc
    with guarded("qc"):
        metrics = qc.floor_metrics(
            work=work,
            n_input=opened.n_input,
            signal_names=signal_names,
            kept_after_flatline=kept_after_flatline,
            kept_final=kept_final,
            noise_only=noise_only,
            not_assessed=not_assessed,
            bad_channels_assessed=branch is not None,
            sample_mask=sample_mask,
            robust=robust,
            robust_names=robust_names,
            line_before=line_before,
            line_after=line_after,
            removed_hz=removed_hz,
            line_removal=stored,
            duration_s=opened.duration,
            srate_hz=srate,
        )
        qc_step(recipe, metrics)

    return FloorResult(
        plan=recipe,
        work=work,
        all_names=opened.all_names,
        all_types=opened.all_types,
        signal_indices=opened.indices,
        signal_names=signal_names,
        kept_after_flatline=kept_after_flatline,
        kept_final=kept_final,
        noise_only=noise_only,
        not_assessed=not_assessed,
        bad_channels_branch=branch,
        sample_mask=sample_mask,
        metrics=metrics,
        filters=filters_of(drift_filter, power_line_hz_declared, measure, removed_hz, stored),
        duration_s=opened.duration,
        srate_hz=srate,
        n_input=opened.n_input,
        line_before=line_before,
        line_after=line_after,
    )
