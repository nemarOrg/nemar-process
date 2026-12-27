"""The floor on one loaded recording: a short, fixed sequence of eegprep calls, no file I/O.

``process`` takes a ``Loaded`` recording and returns a ``FloorResult``: the working copy, the masks
eegprep reported, the plan as executed and the measurements; it writes nothing. The product is TSV
and JSON (``outputs.py``), and on the Zarr input the floor adds a last step, ``signal``, that writes
the working copy after the bad-channel step as one ``_desc-nemarfloor_eeg.bzx`` per recording
(``zarr_recipe.signal_stage``, nemar-cli ADR 0176). The raw source is never rewritten.

Steps 2 to 8 act on one working copy, which becomes the loaded dataset after the signal channels are
selected (the raw copy is dropped at once: a long recording is gigabytes per float64 copy). Every
step rebinds ``work = step(work, ...)`` and never relies on whether eegprep copied or mutated (the
steps differ: sccn/eegprep#541).

The line-noise step is given the dataset's mains (``mains.Mains``, decided by the survey of
``mains.py`` before any recording is processed); a recording processed outside a run is its own
dataset (``mains.alone``).
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np
from eegprep import (
    clean_channels,
    clean_channels_nolocs,
    clean_drifts,
    clean_flatlines,
    clean_windows,
    pop_select,
)

# eegprep's own mask update after a channel removal, the function clean_flatlines, clean_channels and
# clean_channels_nolocs call (eegprep 0.6.0 at the commit tests/recipe_support.py pins). It is a
# private module: a change to it under a new pin is caught by gate I1
# (tests/recipes/test_floor_replay_identity.py), which compares the header it writes.
from eegprep.plugins.clean_rawdata.private.channel_removal import update_clean_channel_mask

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
from nemar_process.common.zarr_input import ESTIMATED, NO_UNIT_BESIDE_STATED
from nemar_process.nemar_floor import linenoise, steps
from nemar_process.nemar_floor import mains as mains_rule
from nemar_process.nemar_floor.mains import Mains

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
    # the all-channel flat stretches the flatline step flagged, as [start, stop) sample indices of the
    # samples read (``flat_stretches``); they are bad segments beside the window step's
    flat_stretches: list[tuple[int, int]]
    # the stretches most channels share, beside those (``shared_flat``)
    shared_stretches: list[SharedStretch] = field(default_factory=list)

    @property
    def flat_spans(self) -> list[tuple[int, int]]:
        """Every flat stretch the flatline step flagged as a bad segment (``FlatStretches.spans``)."""
        return FlatStretches(self.flat_stretches, self.shared_stretches).spans

    @property
    def shared_flat_share(self) -> float:
        """The share of the recording in stretches most channels share (``FlatStretches.most_share``)."""
        stretches = FlatStretches(self.flat_stretches, self.shared_stretches)
        return stretches.most_share(int(self.work["pnts"]))

    @property
    def judged_share(self) -> float:
        """The share of the signal channels the bad-channel step judged (``judged_share``)."""
        return judged_share(self.kept_after_flatline, self.not_assessed)

    @property
    def line(self) -> dict[str, Any]:
        """The line-noise block of ``_filters.json``: the mains, its basis, the status and the rest."""
        return self.filters["lineNoise"]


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


def judged_share(kept_after_flatline: np.ndarray, not_assessed: np.ndarray) -> float:
    """The share (0 to 1) of the signal channels the bad-channel step judged, whatever it decided: all
    but those rejected as flat and those it did not judge, which is every one when it was skipped."""
    return float((kept_after_flatline & ~not_assessed).mean())


def few_judged(share: float, recipe: plans.Plan) -> bool:
    """Whether a recording was left with too few judged channels (``steps.FEW_JUDGED_SHARE``) for a
    reason a person should look at: not one whose rule ``steps.SHORT_RECORDING`` already says why."""
    return share <= steps.FEW_JUDGED_SHARE and steps.SHORT_RECORDING not in recipe.rules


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

    def take(self) -> dict[str, Any]:
        """The working copy, handed on once (to ``flatline``): the opened recording holds it no
        longer, so a step that returns a new copy (``flatline`` removing a channel) leaves no second,
        dead copy alive through the steps after it, the line-noise engine's among them."""
        work, self.work = self.work, {}
        return work


# Samples compared at a time when the all-channel flat stretches are looked for, so the comparison
# holds no second copy of the recording.
FLAT_COMPARE_BLOCK = 65536


def flat_stretches(data: np.ndarray, srate: float) -> list[tuple[int, int]]:
    """The stretches in which every channel is constant at once for at least ``steps.FLAT_ALL_MIN_S``,
    as ``[start, stop)`` sample indices, in time order.

    A channel is constant between two consecutive samples when the absolute difference is under
    ``max_allowed_jitter`` times the float64 machine epsilon, the test ``eegprep.clean_flatlines``
    applies. A run of ``k`` such differences shared by every channel spans ``k + 1`` samples. This
    selection is method logic held in the recipe, an exception to the rule that recipes hold none
    (``tests/recipes/test_upstream_first.py`` names it); it goes when ``clean_flatlines`` tells a
    stretch every channel shares from a flat channel.
    """
    jitter = steps.FLATLINE_CALL["max_allowed_jitter"] * np.finfo(np.float64).eps
    samples = int(data.shape[1])
    if data.shape[0] == 0 or samples < 2:
        return []
    shared = np.zeros(samples - 1, dtype=bool)
    for start in range(0, samples - 1, FLAT_COMPARE_BLOCK):
        stop = min(start + FLAT_COMPARE_BLOCK, samples - 1)
        block = np.asarray(data[:, start : stop + 1])
        shared[start:stop] = (np.abs(np.diff(block, axis=1)) < jitter).all(axis=0)
    least = steps.FLAT_ALL_MIN_S * srate
    return [
        (first, first + length + 1) for first, length in qc.runs(~shared) if length + 1 >= least
    ]


# A stretch most channels share: its [start, stop) sample indices and the most channels constant at once
# in it.
SharedStretch = tuple[int, int, int]


def shared_flat(
    data: np.ndarray, srate: float, stretches: list[tuple[int, int]]
) -> tuple[np.ndarray, list[SharedStretch]]:
    """The dead channels, and the stretches most of the other channels share.

    ``stretches`` are the all-channel ones (``flat_stretches``). A channel is dead when its constant
    runs of at least ``steps.FLAT_ALL_MIN_S`` cover more than ``steps.DEAD_CHANNEL_SHARE`` of the samples
    outside them. Among the others, a run of at least ``steps.FLAT_ALL_MIN_S`` in which at least
    ``steps.FLAT_SHARED_SHARE`` of them (and ``steps.FLAT_SHARED_MIN_CHANNELS``) are constant at once is
    a shared stretch, except one that is an all-channel stretch, which keeps its own reason. Constant is
    as in ``flat_stretches``. This is method logic held in the recipe too, for the same reason and
    until the same option (``tests/recipes/test_upstream_first.py`` names it).
    """
    jitter = steps.FLATLINE_CALL["max_allowed_jitter"] * np.finfo(np.float64).eps
    least = steps.FLAT_ALL_MIN_S * srate
    channels, samples = int(data.shape[0]), int(data.shape[1])
    dead = np.zeros(channels, dtype=bool)
    if channels == 0 or samples < 2:
        return dead, []
    keep = outside(stretches, samples)
    counted = int(keep.sum())
    # one channel at a time, so nothing the size of the recording is held
    constant_at = np.zeros(samples - 1, dtype=np.int32)
    for channel in range(channels):
        constant = np.abs(np.diff(data[channel])) < jitter
        covered = sum(
            int(keep[first : first + length + 1].sum())
            for first, length in qc.runs(~constant)
            if length + 1 >= least
        )
        if covered > steps.DEAD_CHANNEL_SHARE * counted:
            dead[channel] = True
        else:
            constant_at += constant
    needed = max(steps.FLAT_SHARED_SHARE * int((~dead).sum()), steps.FLAT_SHARED_MIN_CHANNELS)
    shared = [
        (first, first + length + 1, int(constant_at[first : first + length].max()))
        for first, length in qc.runs(constant_at < needed)
        if length + 1 >= least
    ]
    known = set(stretches)
    return dead, [row for row in shared if row[:2] not in known]


def outside(stretches: list[tuple[int, int]], samples: int) -> np.ndarray:
    """The samples outside the stretches: True where a sample lies in none."""
    keep = np.ones(samples, dtype=bool)
    for start, stop in stretches:
        keep[start:stop] = False
    return keep


def without_samples(eeg: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:
    """A copy of ``eeg`` that holds the samples ``keep`` marks, joined, and no events: what eegprep is
    given to judge the recording outside its flat stretches. The recording itself is never cut."""
    data = np.asarray(eeg["data"])[:, keep]
    count, srate = int(data.shape[1]), float(eeg["srate"])
    first = float(eeg.get("xmin", 0.0))
    return {
        **eeg,
        "data": data,
        "pnts": count,
        "xmax": first + (count - 1) / srate,
        "times": 1000.0 * (first + np.arange(count) / srate),
        "event": [],
        "urevent": [],
    }


def without_channels(eeg: dict[str, Any], removed: np.ndarray) -> dict[str, Any]:
    """``eeg`` without the channels ``removed`` flags, as eegprep's cleaning functions remove the
    channels they flag: ``pop_select(EEG, nochannel=...)``, then ``etc.clean_channel_mask`` updated by
    eegprep's own ``update_clean_channel_mask``; with nothing flagged, the dataset as it is."""
    removed = np.asarray(removed, dtype=bool)
    if np.any(removed):
        eeg = pop_select(eeg, nochannel=list(np.where(removed)[0]))
        update_clean_channel_mask(eeg, removed)
    return eeg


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
    by_unit = [
        {"name": all_names[row], "reason": reason}
        for row, reason in sorted(loaded.excluded.items())
    ]
    with guarded("signal_channels"):
        indices = [i for i in io.signal_channel_indices(eeg) if i not in loaded.excluded]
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
                    # only when there is one, so a recording without any is recorded as before
                    **({"excludedByUnit": by_unit} if by_unit else {}),
                },
            )
            recipe.add_rule("signal-channels-typed")
            left_out = sum(row["reason"] == NO_UNIT_BESIDE_STATED for row in by_unit)
            if 2 * left_out > len(indices) + len(by_unit):  # of the EEG and untyped rows
                recipe.add_rule(steps.MOST_ROWS_WITHOUT_UNIT)
        if loaded.serving and any(row.source == ESTIMATED for row in loaded.serving.units):
            recipe.add_rule(steps.UNIT_ESTIMATED)
        signal_names = [all_names[i] for i in indices]
    del eeg
    return Opened(work, n_input, srate, duration, all_names, all_types, indices, signal_names)


class FlatStretches(NamedTuple):
    """The flat stretches the flatline step flagged as bad segments: those every channel shares, and
    those most channels share."""

    every: list[tuple[int, int]]
    most: list[SharedStretch]

    @property
    def spans(self) -> list[tuple[int, int]]:
        """All of them, as [start, stop) sample indices; two may overlap."""
        return [*self.every, *((start, stop) for start, stop, _ in self.most)]

    def most_share(self, samples: int) -> float:
        """The share (0 to 1) of ``samples`` that is in a stretch most channels share and in none that
        every channel does."""
        most = ~outside([(start, stop) for start, stop, _ in self.most], samples)
        return float((most & outside(self.every, samples)).sum()) / samples


def flat_outside(work: dict[str, Any], keep: np.ndarray) -> np.ndarray:
    """The channels ``clean_flatlines`` finds flat on either side of a stretch: each side, a run of the
    samples ``keep`` marks, is judged on its own, so a channel that stopped a little before the others
    and came back a little after has two short flat runs and never one as long as both."""
    found = np.zeros(int(work["nbchan"]), dtype=bool)
    for start, length in qc.runs(~keep):
        side = np.zeros(keep.shape, dtype=bool)
        side[start : start + length] = True
        _, judged = clean_flatlines(
            without_samples(work, side), **steps.FLATLINE_CALL, return_diagnostics=True
        )
        found |= np.asarray(judged["detected_channels"], dtype=bool)
    return found


def flatline(
    recipe: plans.Plan, work: dict[str, Any], signal_names: list[str], shares: bool = True
) -> tuple[dict[str, Any], np.ndarray, FlatStretches]:
    """Step 3, on the unfiltered copy: the copy without its flat channels, the keep vector and the
    flat stretches channels share.

    A stretch that is flat in every channel at once (``flat_stretches``), or in most of the channels
    that are not dead (``shared_flat``), is a property of the recording, not of a channel:
    ``clean_flatlines`` judges the channels on each side of those stretches (``flat_outside``), and the
    channels it finds flat on any, with the dead ones, are removed from the full copy. The
    samples themselves stay (the floor cuts nothing); the stretches are flagged as bad segments. A
    recording in which every channel is still flat outside them, or with no sample outside them, fails
    ``all_channels_flat``, its detail the whole seconds that lie outside the stretches. ``shares`` is
    False for a floor that knew the all-channel stretches only (``steps.shares_flat``).
    """
    with guarded("flatline"):
        samples = int(work["data"].shape[1])
        srate = float(work["srate"])
        stretches = flat_stretches(work["data"], srate)
        dead = np.zeros(len(signal_names), dtype=bool)
        most: list[SharedStretch] = []
        if shares:
            dead, most = shared_flat(work["data"], srate, stretches)
        flat_ones = FlatStretches(stretches, most)
        keep = outside(flat_ones.spans, samples)
        refused = RecordingError(
            ALL_CHANNELS_FLAT,
            "flatline",
            "seconds_outside_flat_{:d}".format(int(keep.sum() / srate)),
        )
        if not keep.any():
            raise refused
        if not flat_ones.spans and not dead.any():
            with logged_warnings(steps.FLATLINE_LOGGER) as notices:
                work = clean_flatlines(work, **steps.FLATLINE_CALL)
            suppressed = bool(notices)
        else:
            if shares:
                removed = dead | flat_outside(work, keep)
            else:  # an older floor joined the sides
                _, found = clean_flatlines(
                    without_samples(work, keep), **steps.FLATLINE_CALL, return_diagnostics=True
                )
                removed = found["detected_channels"]
            suppressed = bool(removed.all())
            if not suppressed:
                work = without_channels(work, removed)
        kept = channel_mask(work, len(signal_names), "flatline")
        if suppressed and kept.all():
            # every channel has a flat portion outside the shared stretches: eegprep refused to
            # remove any, and a floor that went on would call them all good
            raise refused
        flat = names_where(signal_names, ~kept)
        most_share = flat_ones.most_share(samples)
        if most_share > steps.LONG_SHARED_FLAT_SHARE:
            recipe.add_rule(steps.LONG_SHARED_FLAT)
        recipe.add_step(
            "flatline",
            steps.FLATLINE_FUNCTION,
            steps.flatline_parameters(shares),
            description=steps.DESCRIPTIONS["flatline"],
            quality={
                "nRemoved": len(flat),
                "removedChannels": flat,
                "nFlatAllChannels": len(stretches),
                "flatAllChannelsS": rounded(sum(b - a for a, b in stretches) / srate, 6),
                "flatAllChannels": [[a, b] for a, b in stretches],
                # only when there is one, so a recording without any is recorded as before
                **(
                    {
                        "nFlatMostChannels": len(most),
                        "flatMostChannelsS": rounded(sum(b - a for a, b, _ in most) / srate, 6),
                        "flatMostChannels": [[a, b, n] for a, b, n in most],
                        "flatMostChannelsOnlyShare": rounded(most_share, 6),
                        "nChannelsNotDead": int((~dead).sum()),
                    }
                    if most
                    else {}
                ),
                **({"deadChannels": names_where(signal_names, dead)} if dead.any() else {}),
            },
        )
    return work, kept, flat_ones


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


def line_noise_skip(
    mains: Mains, line_before: Mapping[int, float | None], duration: float, channels: int
) -> str | None:
    """Whether the line-noise step is skipped, and why, in this order: ``mains_undetermined`` when the
    dataset has no mains; ``frequency_not_measurable`` when the floor's excess has no value at the
    mains (the rate leaves no neighborhood for it under Nyquist, as 60 Hz at 125 Hz);
    ``too_short`` below ``steps.ZAPLINE_MIN_DURATION_S``; ``too_few_channels`` when the method's cap
    of round(C / 5) components is 0. None when the step runs. ``process`` and ``replay`` both decide
    it here."""
    if mains.hz is None:
        return steps.LINE_MAINS_UNDETERMINED
    if line_before[mains.hz] is None:
        return steps.LINE_NOT_MEASURABLE
    if duration < steps.ZAPLINE_MIN_DURATION_S:
        return steps.LINE_TOO_SHORT
    if steps.components_cap(channels) == 0:
        return steps.LINE_TOO_FEW_CHANNELS
    return None


def line_noise_skipped(recipe: plans.Plan, reason: str) -> None:
    """Step 6 skipped: the rule's reason (``line_noise_skip``) is recorded; nothing is examined, fitted
    or applied and ``_filters.json`` stores no filters."""
    recipe.add_skip("line_noise", steps.ZAPLINE_FUNCTION, reason)


# The keys of the line-noise block beside the measurement (``line_block``), in the order written.
LINE_KEYS = (
    "mainsHz",
    "mainsBasis",
    "class",
    "status",
    "peakHz",
    "peakDbBefore",
    "peakDbAfter",
    "dipDbBefore",
    "dipDbAfter",
    "excessDbBefore",
    "excessDbAfter",
    "roundsFitted",
    "roundsKept",
    "rounds",
    "detail",
    "collateral",
)
# The two sets of the collateral measure, each with the three bands of ``qc.collateral``.
COLLATERAL_SETS = ("allChannels", "keptChannels")


def line_block(
    mains: Mains,
    status: str,
    line_before: dict[int, float | None],
    line_after: dict[int, float | None],
    *,
    before: linenoise.Examined | None = None,
    after: linenoise.Examined | None = None,
    fitted: linenoise.Fitted | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    """What the line-noise step decided on one recording, as ``_filters.json`` states it beside the
    measurement and the stored stages: the mains and its basis, the class and the status word, the
    peak's frequency, the peak statistic ``E``, the dip statistic ``N`` and the floor's excess ``L`` at
    the mains before and after the step, the rounds fitted and kept, and the collateral (set by
    ``with_collateral`` once the bad-channel step has run; null when no round was kept). A value the
    step did not measure is null: a skipped step examined nothing."""
    if status not in steps.LINE_STATUSES:
        raise ValueError("a line-noise status is one of its nine words")
    after = before if after is None else after
    at = mains.hz
    return {
        "mainsHz": at,
        "mainsBasis": mains.basis,
        "class": None if before is None else before.line_class,
        "status": status,
        "peakHz": None if before is None else before.peak_hz,
        "peakDbBefore": None if before is None else linenoise.statistic(before.peak_db),
        "peakDbAfter": None if after is None else linenoise.statistic(after.peak_db),
        "dipDbBefore": None if before is None else linenoise.statistic(before.dip_db),
        "dipDbAfter": None if after is None else linenoise.statistic(after.dip_db),
        "excessDbBefore": None if at is None else rounded(line_before[at], 3),
        "excessDbAfter": None if at is None else rounded(line_after[at], 3),
        "roundsFitted": 0 if fitted is None else fitted.rounds_fitted,
        "roundsKept": 0 if fitted is None else fitted.rounds_kept,
        # every fitted round, kept or undone: the frequency given to the engine, the grid it was
        # located on, the chunks and the chunks with a detected peak
        "rounds": [] if fitted is None else [dict(entry) for entry in fitted.rounds],
        # a word that says more of the status (``steps.LINE_NOT_MEASURABLE_DETAILS``), or null
        "detail": detail,
        "collateral": None,
    }


def status_of(
    examined: linenoise.Examined, fitted: linenoise.Fitted | None, left: float | None
) -> str:
    """The status word of a recording whose line-noise step ran: with a round kept, ``cleaned`` when
    the floor's excess at the mains after the step (``left``) is at most ``steps.SECOND_ROUND_DB`` and
    ``reduced`` above; ``not_reduced`` when the first round was undone; otherwise the class the
    spectrum showed (``no_line`` or ``source_notched``)."""
    if fitted is None:
        return examined.line_class  # no line stood there: nothing was fitted
    if fitted.rounds_kept == 0:
        return steps.LINE_NOT_REDUCED
    if left is not None and left <= steps.SECOND_ROUND_DB:
        return steps.LINE_CLEANED
    return steps.LINE_REDUCED


def examine_and_fit(
    work: dict[str, Any], mains: Mains
) -> tuple[linenoise.Examined, linenoise.Fitted | None]:
    """Step 6 as the floor runs it: the mains statistics of the copy, and, only where a line stands at
    the mains, the rounds (``linenoise.fit``). Only the floor calls this; ``replay`` never fits."""
    assert mains.hz is not None  # a dataset without a mains skips the step
    with guarded("line_noise"):
        examined = linenoise.examine(np.asarray(work["data"]), float(work["srate"]), mains.hz)
        fitted = None
        if examined.line_class == steps.LINE_CLASSES[0]:
            fitted = linenoise.fit(work, mains.hz, examined)
    return examined, fitted


def apply_stored(work: dict[str, Any], stored: Mapping[str, Any] | None) -> dict[str, Any]:
    """Step 6 from stored filters: the copy with ``stored`` applied by ``linenoise.apply``
    (``eegprep.zapline_plus_apply``), or the copy as it is when no round was kept (``stored`` None).
    Nothing here can fit: the floor passes what it just fitted, ``replay`` what the floor stored, and
    the two give the same bytes (gate I1)."""
    if stored is None:
        return work
    with guarded("line_noise"):
        return linenoise.apply(work, stored)


def line_noise_step(
    recipe: plans.Plan, line: Mapping[str, Any], stored: Mapping[str, Any] | None
) -> None:
    """Step 6's record when it ran: the parameters, and what it decided (``line_block``) with what the
    kept stages did (``linenoise.chunk_counts``). A recording with no line is a step that ran and
    changed nothing."""
    with guarded("line_noise"):
        if (stored is not None) != (line["status"] in steps.LINE_KEPT) or (
            line["roundsKept"] != (0 if stored is None else len(stored["stages"]))
        ):
            # a stage is stored if and only if a round was kept
            raise RecordingError(INTERNAL_ERROR, "line_noise", "status_inconsistent")
        recipe.add_step(
            "line_noise",
            steps.ZAPLINE_FUNCTION,
            steps.removal_parameters(),
            description=steps.DESCRIPTIONS["line_noise"],
            quality={
                **{key: line[key] for key in LINE_KEYS if key != "collateral"},
                **linenoise.chunk_counts(stored),
            },
        )


@dataclass
class LineNoise:
    """What step 6 did on one recording: the copy after it, the line block, the stored stages (None
    when no round was kept), the excess after it, the frequency cleaned (none when no round was kept)
    and, with a round kept, the copy before and the collateral over all channels, which the floor holds
    until the bad-channel step has run (``with_collateral``)."""

    work: dict[str, Any]
    line: dict[str, Any]
    stored: dict[str, Any] | None
    line_after: dict[int, float | None]
    removed_hz: list[float]
    before: np.ndarray | None = None
    over_all: dict[str, float | None] | None = None


def line_noise(
    recipe: plans.Plan,
    work: dict[str, Any],
    mains: Mains,
    line_before: dict[int, float | None],
    duration: float,
) -> LineNoise:
    """Step 6 as the floor runs it, with its record: skipped by the rule (``line_noise_skip``), or the
    copy examined at the dataset's mains, fitted only where a line stands there (``examine_and_fit``),
    the kept stages applied as stored (``apply_stored``), and the status decided (``status_of``). A
    recording that is not ``cleaned`` or ``reduced`` keeps the samples it came with, the same array."""
    skip = line_noise_skip(mains, line_before, duration, int(work["data"].shape[0]))
    if skip is not None:
        line_noise_skipped(recipe, skip)
        line_after = dict(line_before)
        return LineNoise(
            work, line_block(mains, skip, line_before, line_after), None, line_after, []
        )
    assert mains.hz is not None
    examined, fitted = examine_and_fit(work, mains)
    if examined.unmeasurable:
        # a band of no bin, or a bin of no power, where the statistics read the spectrum: nothing
        # was assessed
        line_noise_skipped(recipe, steps.LINE_NOT_MEASURABLE)
        line_after = dict(line_before)
        line = line_block(
            mains,
            steps.LINE_NOT_MEASURABLE,
            line_before,
            line_after,
            detail=examined.unmeasurable_detail,
        )
        return LineNoise(work, line, None, line_after, [])
    stored = None if fitted is None else fitted.stored
    after = examined
    line_after = dict(line_before)
    removed_hz: list[float] = []
    before: np.ndarray | None = None
    over_all: dict[str, float | None] | None = None
    if stored is not None:
        # the copy before is held for the collateral measure until the bad-channel step has run
        before = np.asarray(work["data"])
        work = apply_stored(work, stored)
        removed_hz = [stored["frequencyHz"]]
        with guarded("line_noise_measure"):
            line_after = qc.line_noise_excess(work)
        with guarded("line_noise"):
            after = linenoise.examine(np.asarray(work["data"]), float(work["srate"]), mains.hz)
        over_all = collateral_all(before, work, mains)
    line = line_block(
        mains,
        status_of(examined, fitted, line_after[mains.hz]),
        line_before,
        line_after,
        before=examined,
        after=after,
        fitted=fitted,
    )
    line_noise_step(recipe, line, stored)
    return LineNoise(work, line, stored, line_after, removed_hz, before, over_all)


def collateral_all(
    before: np.ndarray, work: dict[str, Any], mains: Mains
) -> dict[str, float | None]:
    """The collateral over all channels the step received, between the copy before and the copy after
    the whole step (``qc.collateral``)."""
    assert mains.hz is not None
    with guarded("line_noise"):
        return qc.collateral(before, np.asarray(work["data"]), float(work["srate"]), mains.hz)


def with_collateral(
    line: dict[str, Any],
    over_all: dict[str, float | None] | None,
    before: np.ndarray | None,
    work: dict[str, Any],
    kept: np.ndarray,
    mains: Mains,
) -> dict[str, Any]:
    """The line block with its collateral: the signed share of power removed below the mains, in alpha
    and in beta, once over all channels the step received and once over the channels the bad-channel
    step keeps (``kept``, over the channels received), re-referenced to their own average. When that
    step keeps every channel the second set is the first. It is recorded and discards nothing: the
    measure cannot tell brain signal from noise that travels with the line. Null when no round was
    kept."""
    if over_all is None or before is None:
        return line
    assert mains.hz is not None
    with guarded("line_noise"):
        if kept.all():
            over_kept = dict(over_all)
        else:
            after = np.asarray(work["data"])
            if after.shape != (int(kept.sum()), before.shape[1]):
                raise RecordingError(INTERNAL_ERROR, "line_noise", "channel_mask_inconsistent")
            over_kept = qc.collateral(before[kept], after, float(work["srate"]), mains.hz)
        first, second = COLLATERAL_SETS
        return {**line, "collateral": {first: dict(over_all), second: over_kept}}


def measured(
    measure: plans.PlanStep,
    line_before: dict[int, float | None],
    line_after: dict[int, float | None],
    removed_hz: list[float],
) -> None:
    """Step 5's measurements: the excess before and after the line-noise step, and the frequency it
    cleaned (measured again only when a round was kept)."""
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
    recipe: plans.Plan,
    work: dict[str, Any],
    srate: float,
    duration: float,
    outside_s: float,
    remove: Remover,
) -> tuple[dict[str, Any], Branch | None, tuple[bool, ...]]:
    """Step 7: the rules and the location guard choose the branch, as the floor's own; ``remove``
    removes the channels it judges bad. The step is skipped (``too_short``) in a recording under
    ``steps.SHORT_RECORDING_S`` or with fewer seconds outside its flat stretches (``outside_s``) than
    ``steps.CHANNELS_MIN_OUTSIDE_FLAT_S``. The copy, the branch (None when the step was skipped) and
    which entering channels the guard counts as located."""
    short = duration < steps.SHORT_RECORDING_S
    if short:
        recipe.add_rule(steps.SHORT_RECORDING)
    entering = int(work["nbchan"])
    branch: Branch | None = None
    located: tuple[bool, ...] = ()
    if short:
        recipe.add_skip("bad_channels", steps.RANSAC_FUNCTION, "too_short")
    elif entering < steps.FEW_CHANNELS:
        recipe.add_rule("few-channels")
        recipe.add_skip("bad_channels", steps.RANSAC_FUNCTION, "few_channels")
    elif outside_s < steps.CHANNELS_MIN_OUTSIDE_FLAT_S:
        recipe.add_skip("bad_channels", steps.RANSAC_FUNCTION, "too_short")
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
    shares: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 7's record: the channels kept, those judged on noise alone and those not judged, over the
    signal channels, and the step with its measurements when it ran. ``shares`` is ``flatline``'s."""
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
                function, parameters = steps.RANSAC_FUNCTION, steps.ransac_parameters(shares)
            else:
                function, parameters = steps.NOLOCS_FUNCTION, steps.nolocs_parameters(shares)
            recipe.add_step(
                "bad_channels",
                function,
                parameters,
                description=steps.DESCRIPTIONS["bad_channels"],
                quality=quality,
            )
    return kept_final, noise_only, not_assessed


def windows_skip(duration: float, outside_s: float) -> str | None:
    """Whether step 8 is skipped, and why: ``too_short`` below ``steps.SHORT_RECORDING_S``, or with
    fewer seconds outside the flat stretches (``outside_s``) than ``steps.WINDOWS_MIN_OUTSIDE_FLAT_S``;
    None when the window step runs. ``process`` and ``replay`` both decide it here."""
    if duration < steps.SHORT_RECORDING_S or outside_s < steps.WINDOWS_MIN_OUTSIDE_FLAT_S:
        return "too_short"
    return None


def outside_seconds(work: dict[str, Any], spans: list[tuple[int, int]]) -> float:
    """The seconds of the copy outside ``spans``, the flat stretches channels share."""
    return float(outside(spans, int(work["pnts"])).sum()) / float(work["srate"])


def bad_windows(work: dict[str, Any], spans: list[tuple[int, int]]) -> np.ndarray:
    """The window step's sample mask over the whole copy (False is a bad window), judged on the samples
    outside ``spans``, the flat stretches channels share.

    A stretch with no signal would enter the estimate of each channel's clean power, which allows for a
    tenth of the windows to be dropouts and fails past that. So ``clean_windows`` gets the samples
    outside the stretches, joined (``without_samples``), and its mask is put back in their places; the
    stretches are not bad windows, they are flagged for their own reason.

    A window across a join is judged like any other. ``clean_windows`` measures nothing but the root
    mean square of a window's samples (it takes no difference and filters nothing), so the step at a
    join adds no power: the window's lies between that of its two parts, and it is over the threshold
    only when signal of one of them is. Its samples on both sides are then bad, under a second in all.
    Which samples eegprep is given is method logic held in the recipe, like ``shared_flat``, until
    ``clean_windows`` can be told of them (``tests/recipes/test_upstream_first.py`` names it).
    """
    if not spans:
        _, mask = clean_windows(work, **steps.WINDOWS_CALL)
        return np.asarray(mask, dtype=bool)
    keep = outside(spans, int(work["pnts"]))
    _, found = clean_windows(without_samples(work, keep), **steps.WINDOWS_CALL)
    mask = np.ones(keep.shape, dtype=bool)
    mask[keep] = np.asarray(found, dtype=bool)
    return mask


def windows_skipped(recipe: plans.Plan, reason: str) -> None:
    """Step 8 skipped: the rule's reason (``windows_skip``) is recorded; no mask is computed."""
    recipe.add_skip("bad_windows", steps.WINDOWS_FUNCTION, reason)


def windows_step(recipe: plans.Plan, sample_mask: np.ndarray, shares: bool = True) -> None:
    """Step 8's record: the bad windows of the sample mask. ``shares`` is ``flatline``'s."""
    counts = qc.sample_counts(sample_mask)
    recipe.add_step(
        "bad_windows",
        steps.WINDOWS_FUNCTION,
        steps.windows_parameters(shares),
        description=steps.DESCRIPTIONS["bad_windows"],
        quality={
            "nSegments": counts["nBadSegments"],
            "nSamplesRemoved": counts["nBad"],
            "percentGoodSamples": counts["percentGood"],
        },
    )


def qc_step(recipe: plans.Plan, metrics: dict[str, Any], share: float | None) -> None:
    """Step 9's record: the share of good channels and samples, and the rule that names a recording in
    which too few channels were judged (``share``, ``judged_share``; None for a floor without the rule,
    ``steps.shares_flat``), which is not a finding in a recording too short to be judged
    (``few_judged``)."""
    if share is not None and few_judged(share, recipe):
        recipe.add_rule(steps.FEW_CHANNELS_JUDGED)
    recipe.add_step(
        "qc",
        steps.QC_FUNCTION,
        steps.qc_parameters(share is not None),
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
    line: Mapping[str, Any],
    stored: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The content of ``_filters.json``: the drift filter, the line-noise measurement, what the
    line-noise step decided (``line_block``) and the Zapline-plus stages it kept (``zapline``: what
    ``linenoise.apply`` applies; null when no round was kept)."""
    return {
        "drift": drift_filter,
        "lineNoise": {
            "candidatesHz": list(qc.LINE_FREQUENCIES),
            "powerLineHzDeclared": power_line_hz_declared,
            "beforeDb": measure.quality["beforeDb"],
            "afterDb": measure.quality["afterDb"],
            "remeasured": bool(removed_hz),
            **{key: line[key] for key in LINE_KEYS},
            "zapline": None if stored is None else dict(stored),
        },
    }


def good_samples(
    sample_mask: np.ndarray | None, stretches: list[tuple[int, int]]
) -> np.ndarray | None:
    """The samples outside every bad segment the floor found: the window step's mask without the
    flat stretches channels share; None when the window step was skipped (nothing judged the samples)."""
    if sample_mask is None:
        return None
    return np.asarray(sample_mask, dtype=bool) & outside(stretches, int(sample_mask.size))


def remove_bad(
    spans: list[tuple[int, int]], branch: Branch, work: dict[str, Any], entering: int
) -> dict[str, Any]:
    """The floor's own removal: RANSAC, or the no-locations criterion with its checks, judged on the
    samples outside ``spans``, the flat stretches channels share.

    Both reject a channel for the share of windows in which it does not correlate with the others, and
    a stretch without signal gives windows that say nothing of a channel: they fail every channel that
    stopped, or dilute what a bad one did elsewhere. So eegprep judges the samples outside the
    stretches, joined (``without_samples``), and the channels it removes there are removed from the
    whole copy; nothing else of the joined copy is kept. RANSAC's noise score is of the same samples.

    The windows follow each other without overlap, 5 s for RANSAC and 2 s without locations, so a join
    lies in one, or in two when the filter eegprep applies first reaches over a boundary. The step
    between the two sides is in that window's correlation, which can fail a channel or pass one there;
    it is one window of the share a channel is allowed, and the recording's other windows hold one
    side each. This is method logic held in the recipe, like ``shared_flat``
    (``tests/recipes/test_upstream_first.py`` names it).
    """
    if spans:
        judged_on = without_samples(work, outside(spans, int(work["pnts"])))
        if branch == "ransac":
            _, judged = clean_channels(judged_on, **steps.ransac_call(), return_diagnostics=True)
            return without_channels(work, judged["removed_channels"])
        _, flagged = clean_channels_nolocs(judged_on, **steps.NOLOCS_CALL)
        del judged_on
        if not np.all(flagged):
            work = without_channels(work, flagged)
    elif branch == "ransac":
        return clean_channels(work, **steps.ransac_call())
    else:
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
    mains: Mains | None = None,
    *,
    recipe_id: str = steps.RECIPE_ID,
    recipe_version: str = steps.RECIPE_VERSION,
) -> FloorResult:
    """Run the floor on a loaded recording. Consumes ``loaded.eeg``.

    ``mains`` is the dataset's mains, which a run decides from all of the dataset's recordings before
    it processes any (``mains.survey``). Without one the recording is its own dataset
    (``mains.alone``): one recording's votes never decide, so its mains is the power-line frequency
    its metadata declare, or none.

    A recipe that starts from the floor (nemar-ica) passes its own ``recipe_id`` and
    ``recipe_version``, which name the plan; the steps and their parameters are the floor's either
    way, so the floor's part of that plan hashes, under the floor's name and version
    (``Plan.hash_as``), to the floor's own plan hash. Named as a floor older than the rules on shared
    flat stretches, it runs without them (``steps.shares_flat``).

    Every step, the bookkeeping that records it included, runs inside ``guarded(step)``: whatever
    it raises is that step's failure, with the step named, and never an anonymous internal error.
    """
    recipe = plans.Plan(recipe_id, recipe_version)
    power_line_hz_declared = loaded.power_line_hz_declared
    opened = open_recording(recipe, loaded)
    srate, signal_names = opened.srate, opened.signal_names
    shares = steps.shares_flat(recipe_id, recipe_version)
    work, kept_after_flatline, flat = flatline(recipe, opened.take(), signal_names, shares)
    work, drift_filter = drift(recipe, work)

    # 5 line noise: measure; 6 Zapline-plus at the dataset's mains, where a line stands there
    with guarded("line_noise_measure"):
        line_before = qc.line_noise_excess(work)
        measure = measure_step(recipe)
        if mains is None:
            mains = mains_rule.alone(line_before, power_line_hz_declared)
    done = line_noise(recipe, work, mains, line_before, opened.duration)
    work, line, stored = done.work, done.line, done.stored
    line_after, removed_hz, before, over_all = (
        done.line_after,
        done.removed_hz,
        done.before,
        done.over_all,
    )
    del done
    with guarded("line_noise_measure"):
        measured(measure, line_before, line_after, removed_hz)

    # the robust amplitude of every channel that passed the flatline step, before bad channels go; its
    # own step id (steps.PRE_CHECKS, counted at `preprocess`), because the qc step runs last
    # outside the flat stretches, whose constant samples have no amplitude (an older floor: everywhere)
    spans = flat.spans if shares else []
    outside_s = outside_seconds(work, spans)
    with guarded("qc_amplitude"):
        kept_samples = outside(spans, int(work["pnts"]))
        robust = qc.robust_amplitude(work["data"][:, kept_samples] if spans else work["data"])
        robust_names = names_where(signal_names, kept_after_flatline)

    # 7 bad channels
    work, branch, located = bad_channels(
        recipe, work, srate, opened.duration, outside_s, functools.partial(remove_bad, spans)
    )
    kept_final, noise_only, not_assessed = judged(
        recipe, work, signal_names, kept_after_flatline, branch, located, srate, shares
    )
    line = with_collateral(line, over_all, before, work, kept_final[kept_after_flatline], mains)
    del before

    # 8 bad windows: keep the sample mask, discard the cleaned copy
    sample_mask: np.ndarray | None = None
    window_skip = windows_skip(opened.duration, outside_s)
    if window_skip is not None:
        windows_skipped(recipe, window_skip)
    else:
        with guarded("bad_windows"):
            sample_mask = bad_windows(work, spans)
            if sample_mask.shape != (int(work["pnts"]),):
                raise RecordingError(INTERNAL_ERROR, "bad_windows", "sample_mask_inconsistent")
            windows_step(recipe, sample_mask, shares)

    # 9 qc
    with guarded("qc"):
        metrics = qc.floor_metrics(
            work=without_samples(work, kept_samples) if spans else work,
            n_input=opened.n_input,
            signal_names=signal_names,
            kept_after_flatline=kept_after_flatline,
            kept_final=kept_final,
            noise_only=noise_only,
            not_assessed=not_assessed,
            bad_channels_assessed=branch is not None,
            sample_mask=good_samples(sample_mask, flat.spans),
            robust=robust,
            robust_names=robust_names,
            line_before=line_before,
            line_after=line_after,
            removed_hz=removed_hz,
            line=line,
            duration_s=opened.duration,
            srate_hz=srate,
        )
        share = judged_share(kept_after_flatline, not_assessed) if shares else None
        qc_step(recipe, metrics, share)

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
        filters=filters_of(drift_filter, power_line_hz_declared, measure, removed_hz, line, stored),
        duration_s=opened.duration,
        srate_hz=srate,
        n_input=opened.n_input,
        line_before=line_before,
        line_after=line_after,
        flat_stretches=flat.every,
        shared_stretches=flat.most,
    )
