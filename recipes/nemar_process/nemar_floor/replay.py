"""The floor's working copy rebuilt from a loaded recording and its stored decisions (``decisions.py``).

``replay`` returns the ``FloorResult`` that ``pipeline.process`` returns on the same recording with
the floor's own values, without running the floor's searches: what the floor
measured or detected is read from its decisions, and only what changes the samples is run again,
by the same eegprep calls in the same order (docs/recipes.md, "The floor's decisions and replaying the floor"):

1. ``load``, from the loaded recording, as the floor records it;
2. ``pop_select`` of the signal channels, as the floor selects them;
3. ``clean_flatlines`` run again (``pipeline.flatline``): it removes the flat channels from the copy,
   and the channels it removes must be the ones the channel table calls flat, and the flat stretches
   it finds the ones the floor recorded (a floor older than the rule on a stretch most channels share
   is run without it, ``steps.shares_flat``);
4. ``clean_drifts`` run again, its kernel's SHA-256 held to ``_filters.json``;
5. the line-noise measurement, the dataset's mains and what the line-noise step decided read from
   ``_filters.json``, and the Zapline-plus stages it stores applied by the same ``linenoise.apply``
   call (``eegprep.zapline_plus_apply``): nothing is examined or fitted again, and whether the step
   ran is held to the floor's rule (``pipeline.line_noise_skip``);
6. the location guard evaluated again: its branch must be the stored one, and on the RANSAC branch
   the channels it counts as unlocated lose their position as before (``qc.unlocated_cleared``);
7. the channels the table calls bad removed as eegprep's ``clean_channels`` and
   ``clean_channels_nolocs`` remove the channels they flag (``remove_channels``), RANSAC and the
   no-locations criterion are not run;
8. the bad windows, the line-noise excess and the metrics read from the decisions, not measured (their
   amplitudes must be in microvolts, ``_in_microvolts``); the mask grid the decisions state must be
   the replayed copy's (``outputs.mask_grid`` with the stored profile, which is the input's: its
   length and rate), whether or not the window step ran.

Whatever is recomputed is held to what the decisions state, and at the end every step's function,
parameters and measurements, the skipped steps, the rules and the plan hash are held to them too: a
difference raises ``ReplayMismatch`` naming the step and what differed, never a silent fallback.
For a Zarr floor with a recorded signal export, replay checks the export's plan and includes it in
the stored floor's hash. The export is outside the decision steps that ICA runs again.
A recording the floor failed or skipped is not replayed: it ends as the floor's row says, with the
floor's status, code and step (``RecordingError`` or ``RecordingSkipped``).

``ReplayMismatch`` and ``decisions.DecisionsError`` are plain exceptions, not recording outcomes: the
recipe that starts from the floor (nemar-ica, card P2) maps them explicitly, a ``ReplayMismatch`` to
``floor_refused`` at step ``floor_decisions`` with the detail ``replay_mismatch``, and a document
``DecisionsError`` refuses to ``record_mismatch`` (docs/recipes.md). Raised inside an eegprep step's
``guarded`` block they would become that step's failure, so none is raised inside one.

The steps and their bookkeeping (parameters, measurements and rules) are ``pipeline.py``'s own
functions, which ``pipeline.process`` runs too: the floor run here and the floor replayed are one
function of the data, and only what the floor measured or detected comes from the decisions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from nemar_process.common import plan as plans
from nemar_process.common import qc, signal
from nemar_process.common.determinism import canonical_json
from nemar_process.common.errors import INTERNAL_ERROR, RecordingError, RecordingSkipped
from nemar_process.common.io import Loaded
from nemar_process.nemar_floor import decisions, linenoise, outputs, pipeline, steps
from nemar_process.nemar_floor.mains import Mains
from nemar_process.nemar_floor.pipeline import Branch, FloorResult

# What ``_filters.json`` lacks when it has no ``lineNoise.zapline`` key at all (a key holding null is a
# recording whose line-noise step was skipped).
MISSING = object()
# Microvolts as a stored floor may spell it: ASCII, the micro sign and the Greek mu.
MICROVOLTS = ("uV", "\u00b5V", "\u03bcV")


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
    ``update_clean_channel_mask`` (``pipeline.without_channels``); with nothing flagged they return
    the dataset as it is (float64).
    """
    removed = np.asarray(removed, dtype=bool)
    eeg["data"] = np.asarray(eeg["data"], dtype=np.float64)
    if removed.shape != (int(eeg["data"].shape[0]),):
        raise RecordingError(INTERNAL_ERROR, "bad_channels", "channel_mask_inconsistent")
    return pipeline.without_channels(eeg, removed)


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

    The steps are ``pipeline.process``'s own functions (``open_recording``, ``flatline``, ``drift``,
    ``measure_step``, ``line_noise_skip``, ``line_noise_skipped``, ``apply_stored``,
    ``line_noise_step``, ``measured``,
    ``bad_channels``, ``judged``, ``windows_skip``, ``windows_skipped``, ``windows_step``,
    ``qc_step``, ``filters_of``), each given what the floor decided in place of what it measured. ``recipe_id``
    and ``recipe_version`` are ``process``'s and name the plan (a recipe that starts from the floor
    names it as its own); its floor part, named as the decisions' recipe, must hash to the decisions'
    plan hash (``Plan.hash_as``).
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
    power_line_hz_declared = loaded.power_line_hz_declared

    # 1 load and 2 signal channels, as the floor runs them
    opened = pipeline.open_recording(recipe, loaded)
    if [channel["name"] for channel in document["channels"]] != opened.all_names:
        raise ReplayMismatch("load", "channel_names")
    srate, signal_names = opened.srate, opened.signal_names
    table = _table_masks(document, opened.indices)

    # 3 flatline, run again: its removal changes the copy, and it must remove the table's flat channels
    # and find the stretches the floor recorded
    shares = steps.shares_flat(document["recipe"]["id"], document["recipe"]["version"])
    work, kept_after_flatline, flat = pipeline.flatline(recipe, opened.take(), signal_names, shares)
    if not np.array_equal(~kept_after_flatline, table["flat"]):
        raise ReplayMismatch("flatline", "flat_channels")
    if [list(pair) for pair in flat.every] != decisions.flat_segments(document["steps"]):
        raise ReplayMismatch("flatline", "flat_stretches")
    if [list(row) for row in flat.most] != decisions.shared_segments(document["steps"]):
        raise ReplayMismatch("flatline", "shared_stretches")

    # 4 drift, run again and held to the stored filter
    work, drift_filter = pipeline.drift(recipe, work)
    if not _same(drift_filter, filters_stored["drift"]):
        raise ReplayMismatch("drift", "kernel")

    # 5 line noise: the measurement and the dataset's mains are read, not made
    line_before = _line_excess(line_stored["beforeDb"])
    measure = pipeline.measure_step(recipe)
    stored_zapline = line_stored.get("zapline", MISSING)
    if stored_zapline is MISSING or any(key not in line_stored for key in pipeline.LINE_KEYS):
        raise ReplayMismatch("line_noise", "filters")
    line = {key: line_stored[key] for key in pipeline.LINE_KEYS}
    try:
        mains = Mains(line["mainsHz"], line["mainsBasis"])
    except (ValueError, TypeError) as error:
        raise ReplayMismatch("line_noise", "mains") from error

    # 6 Zapline-plus: the floor's rule says whether it ran; the stages it kept are applied, never fitted
    skip = pipeline.line_noise_skip(mains, line_before, opened.duration, int(work["data"].shape[0]))
    if skip is None and line["detail"] in steps.LINE_NOT_MEASURABLE_DETAILS:
        # the floor found a band of no bin, or a bin of no power, where its statistics read the
        # spectrum, and assessed nothing: the spectrum is not taken again, the stored detail says so
        skip = steps.LINE_NOT_MEASURABLE
    stored: dict[str, Any] | None = None
    removed_hz: list[float] = []
    if skip is not None:
        kept_skip = stored_skips.get("line_noise")
        if (
            kept_skip is None
            or kept_skip["reason"] != skip
            or line["status"] != skip
            or stored_zapline is not None
        ):
            raise ReplayMismatch("line_noise", "skip")
        pipeline.line_noise_skipped(recipe, skip)
    else:
        if "line_noise" not in stored_steps or line["status"] in steps.LINE_SKIPS:
            raise ReplayMismatch("line_noise", "skip")
        if (stored_zapline is not None) != (line["status"] in steps.LINE_KEPT):
            raise ReplayMismatch("line_noise", "filters")
        if stored_zapline is not None:
            try:
                linenoise.filters_of(stored_zapline)
            except (ValueError, TypeError, KeyError) as error:
                raise ReplayMismatch("line_noise", "filters") from error
            if (stored_zapline["nChannels"], stored_zapline["nSamples"]) != (
                int(work["nbchan"]),
                int(work["pnts"]),
            ):
                raise ReplayMismatch("line_noise", "filters")
            work = pipeline.apply_stored(work, stored_zapline)
            stored = dict(stored_zapline)
            removed_hz = [stored["frequencyHz"]]
        pipeline.line_noise_step(recipe, line, stored)
    line_after = _line_excess(line_stored["afterDb"])
    pipeline.measured(measure, line_before, line_after, removed_hz)

    outside_s = pipeline.outside_seconds(work, flat.spans if shares else [])

    # 7 bad channels: the guard and the rules decide the branch as before; the table decides what goes
    removed = table["bad"][kept_after_flatline]

    def stored_removal(_branch: Branch, copy: dict[str, Any], _entering: int) -> dict[str, Any]:
        return remove_channels(copy, removed)

    work, branch, located = pipeline.bad_channels(
        recipe, work, srate, opened.duration, outside_s, stored_removal
    )
    stored_branch = stored_steps.get("bad_channels", {}).get("quality", {}).get("branch")
    if branch != stored_branch:
        raise ReplayMismatch("bad_channels", "branch")
    if branch is None and removed.any():
        raise ReplayMismatch("bad_channels", "bad_channels")
    kept_final, noise_only, not_assessed = pipeline.judged(
        recipe, work, signal_names, kept_after_flatline, branch, located, srate, shares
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
    window_skip = pipeline.windows_skip(opened.duration, outside_s)
    if window_skip is not None:
        pipeline.windows_skipped(recipe, window_skip)
        if windows is not None:
            raise ReplayMismatch("bad_windows", "sample_mask")
    else:
        n_samples = int(document["mask_grid"]["n_samples"])
        if windows is None or n_samples != int(work["pnts"]):
            raise ReplayMismatch("bad_windows", "sample_mask")
        sample_mask = _sample_mask(windows, n_samples)
        pipeline.windows_step(recipe, sample_mask, shares)

    # 9 qc: the stored metrics
    metrics = _in_microvolts(document["metrics"])
    share = pipeline.judged_share(kept_after_flatline, not_assessed) if shares else None
    pipeline.qc_step(recipe, metrics, share)

    filters = pipeline.filters_of(
        drift_filter, power_line_hz_declared, measure, removed_hz, line, stored
    )
    if not _same(filters, filters_stored):
        raise ReplayMismatch("line_noise_measure", "filters")
    _hold_plan(recipe, document)
    result = FloorResult(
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
        filters=filters,
        duration_s=opened.duration,
        srate_hz=srate,
        n_input=opened.n_input,
        line_before=line_before,
        line_after=line_after,
        flat_stretches=flat.every,
        shared_stretches=flat.most,
    )
    # the grid the floor read, whole, on every recording: the profile is the input's, so it is the
    # stored one, and the length and rate must be the copy's
    grid = document["mask_grid"]
    if not _same(outputs.mask_grid(result, grid["profile"]), grid):
        raise ReplayMismatch("bad_windows", "mask_grid")
    # the table names the dataset's mains, which the filters state
    if outputs.line_frequency(result) != row["line_hz"]:
        raise ReplayMismatch("line_noise_measure", "line_hz")
    return result


def _in_microvolts(stored: Mapping[str, Any]) -> dict[str, Any]:
    """The stored metrics, their amplitudes labeled ``qc.UNIT``. Before 1.0.0-b8 the Zarr floor labeled
    them with the unit its store states: another spelling of microvolts is the same unit, but ``V`` or
    ``mV`` on values in microvolts is a floor whose files are wrong, which is not replayed."""
    amplitude, spectrum = stored.get("robustAmplitude", {}), stored.get("spectrum", {})
    if amplitude.get("unit") not in MICROVOLTS:
        raise ReplayMismatch("qc", "unit")
    return {
        **stored,
        "robustAmplitude": {**amplitude, "unit": qc.UNIT},
        "spectrum": {**spectrum, "unit": qc.SPECTRUM_UNIT.format(qc.UNIT)},
    }


def _hold_plan(recipe: plans.Plan, document: Mapping[str, Any]) -> None:
    """Every step as the decisions state it (function, parameters, description, measurements), the
    skipped steps, the rules and, named as the decisions' recipe, the plan hash."""
    stored = document["steps"]
    skipped = document["skipped_steps"]
    named = document["recipe"]
    # Since b6 the Zarr floor can end with a signal export. Check its recorded plan without
    # rerunning the export, which writes a product and does not change the samples ICA takes.
    has_signal = False
    if document["mask_grid"]["profile"] == "serving" and named["version"] in {
        "1.0.0-b6",
        "1.0.0-b7",
        "1.0.0-b8",
    }:
        if stored and stored[-1]["step_id"] == signal.STEP_ID:
            export, stored = stored[-1], stored[:-1]
            if export["function"] != signal.FUNCTION:
                raise ReplayMismatch(signal.STEP_ID, "function")
            if not _same(export["parameters"], signal.parameters()):
                raise ReplayMismatch(signal.STEP_ID, "parameters")
            if export["description"] != signal.DESCRIPTION:
                raise ReplayMismatch(signal.STEP_ID, "description")
            has_signal = True
        elif skipped and skipped[-1]["step_id"] == signal.STEP_ID:
            export, skipped = skipped[-1], skipped[:-1]
            if export["function"] != signal.FUNCTION or export["reason"] not in signal.SKIPS:
                raise ReplayMismatch(signal.STEP_ID, "skipped_steps")
            has_signal = True
    if [step.step_id for step in recipe.steps] != [step["step_id"] for step in stored]:
        raise ReplayMismatch("plan", "steps")
    for step, kept in zip(recipe.steps, stored, strict=True):
        # The old Zarr load recorded its fixed read limit. Carry it into the replayed plan without
        # using it to load samples or taking any other parameter from the stored plan.
        if (
            named["version"] in {"1.0.0-b5", "1.0.0-b6"}
            and step.step_id == "load"
            and step.function == "eegprep_lean.load_recording"
            and "max_bytes" in kept["parameters"]
        ):
            step.parameters = {**step.parameters, "max_bytes": kept["parameters"]["max_bytes"]}
        for name, value in (
            ("function", step.function),
            ("parameters", step.parameters),
            ("description", step.description),
            ("quality", step.quality),
        ):
            if not _same(value, kept[name]):
                raise ReplayMismatch(step.step_id, name)
    if not _same(recipe.skipped, skipped):
        raise ReplayMismatch("plan", "skipped_steps")
    if not _same(recipe.rules, document["rules"]):
        raise ReplayMismatch("plan", "rules")
    rebuilt_hash = (
        plans.plan_hash(decisions.plan_of(document))
        if has_signal
        else recipe.hash_as(named["id"], named["version"], "qc")
    )
    if rebuilt_hash != document["plan_hash"]:
        raise ReplayMismatch("plan", "plan_hash")
