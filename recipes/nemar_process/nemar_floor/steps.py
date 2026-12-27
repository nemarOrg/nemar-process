"""The floor's step table: every value a step passes, in one place.

Each call below is the call ``process`` makes, and, through ``jsonable``, the parameters the record
states: the two cannot drift apart. Values eegprep applies without being asked (the defaults of the
function) are read from its signature at run time by ``plan.py``'s helpers, never copied here.

The values are the issue's and the plan's (docs/recipes.md has the table with the reasons).
"""

from __future__ import annotations

import math
from typing import Any

from eegprep import clean_flatlines, clean_windows

# Zapline-plus's options and their defaults are the keyword parameters of this function; the public
# ``zapline_plus`` passes its options through to it, so its signature is where the defaults are read.
from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import run_zapline_plus

from nemar_process.common import qc
from nemar_process.common.determinism import SEEDS
from nemar_process.common.params import signature_defaults

RECIPE_ID = "nemar-floor"
RECIPE_VERSION = "1.0.0-b8"

# Rules of the Zarr input's units (``pipeline.open_recording``): the reader estimated a unit for a row
# that states none, and rows left out for that reason are more than half of the EEG and untyped rows.
UNIT_ESTIMATED = "unit-estimated"
MOST_ROWS_WITHOUT_UNIT = "most-eeg-rows-without-unit"

# The order of the steps (docs/recipes.md). Flatline runs on the unfiltered copy, before the drift
# filter: after it, a flat stretch is no longer constant to within 20 machine epsilons, and none
# shorter than the whole recording is found (decision O1, evidence in docs/recipes.md).
STEP_ORDER = (
    "load",
    "signal_channels",
    "flatline",
    "drift",
    "line_noise_measure",
    "line_noise",
    "bad_channels",
    "bad_windows",
    "qc",
)

# The checkpoints the floor reports progress at (ADR 0134 decision 2): each step belongs to exactly one,
# in recipe order. The image's pipeline manifest declares this map, and
# tests/contract/test_checkpoint_maps.py checks it against the manifest contract.
CHECKPOINTS = (
    ("import", ("load", "signal_channels")),
    (
        "preprocess",
        (
            "flatline",
            "drift",
            "line_noise_measure",
            "line_noise",
            "qc_amplitude",
            "bad_channels",
            "bad_windows",
        ),
    ),
    ("quality", ("qc", "signal")),
)

# Steps of the record on the Zarr input only, after STEP_ORDER's: ``signal`` writes the recording's
# cleaned EEG (``common/signal.py``, nemar-cli ADR 0176), from 1.0.0-b6 on. They are in CHECKPOINTS,
# at `quality`, and not in STEP_ORDER, which the floor on a dataset directory and nemar-ica share and
# which write no signal; ``zarr_recipe.dataset_steps`` is STEP_ORDER's steps and then these.
ZARR_STEPS = ("signal",)

# Step ids that are not steps of the record but name where a recording can end: a measurement or a check
# made early, under its own id so a recording it refuses is counted where it stopped (ADR 0134). They are
# in CHECKPOINTS and not in STEP_ORDER (the record's processing steps are unchanged).
PRE_CHECKS = ("qc_amplitude",)

DESCRIPTIONS = {
    "load": "Load recording",
    "signal_channels": "Select the channels typed EEG",
    "flatline": "Detect flat-line channels",
    "drift": "Remove slow drifts",
    "line_noise_measure": "Measure line noise",
    "line_noise": (
        "Remove line noise at the dataset's mains frequency with Zapline-plus, where a line "
        "stands there (spatial filters fitted per chunk, kept only in chunks with a detected peak)"
    ),
    "bad_channels": "Detect bad channels",
    "bad_windows": "Detect bad windows",
    "qc": "Quality metrics",
}

# Rules (decision O4): a change to any of these is a recipe version bump.
SHORT_RECORDING_S = 60.0
SHORT_RECORDING = "short-recording"  # the rule's name in the record
FEW_CHANNELS = 4
MIN_NOLOCS_SRATE_HZ = 110.0  # clean_channels_nolocs raises below this
NOISE_CRITERION_SRATE_HZ = 100.0  # clean_channels applies its noise criterion above this

SIGNAL_CHANNEL_TYPES = ["EEG", "untyped"]

FLATLINE_FUNCTION = "eegprep.clean_flatlines"
FLATLINE_CALL: dict[str, Any] = {"max_flatline_duration": 5.0, "max_allowed_jitter": 20.0}
# eegprep removes nothing, and only logs a warning on this logger, when every channel has a flat
# portion (sccn/eegprep#535); the floor listens to it for the length of the call and fails.
FLATLINE_LOGGER = clean_flatlines.__module__
# A stretch in which every signal channel is constant at once (``clean_flatlines``'s own test, sample
# to sample) for at least this long is a property of the recording, not of a channel: it is flagged
# (``FLAT_ALL_REASON``) and left out of the copy ``clean_flatlines`` judges the channels on.
FLAT_ALL_MIN_S = 1.0
FLAT_ALL_LABEL = "flat_segment"
FLAT_ALL_REASON = "flat_all_channels"
# From 1.0.0-b8, a stretch most channels share is one too (nemarOrg/nemar-process#221). A channel whose
# constant runs of at least ``FLAT_ALL_MIN_S`` cover more than ``DEAD_CHANNEL_SHARE`` of the samples outside the
# all-channel stretches is dead: it is rejected as flat and counts in no shared stretch. Among the
# others, a run of at least ``FLAT_ALL_MIN_S`` in which at least ``FLAT_SHARED_SHARE`` of them, and at
# least ``FLAT_SHARED_MIN_CHANNELS`` channels, are constant at once is flagged ``FLAT_SHARED_REASON``.
DEAD_CHANNEL_SHARE = 0.5
FLAT_SHARED_SHARE = 0.6
FLAT_SHARED_MIN_CHANNELS = 2
FLAT_SHARED_REASON = "flat_most_channels"
# More than this share of the recording is in stretches most, but not all, channels share: the channels
# are judged on what is left, and a person should see whether they were rightly kept.
LONG_SHARED_FLAT_SHARE = 0.1
LONG_SHARED_FLAT = "long-shared-flat"
# The floors whose flatline step knew the all-channel stretches only, and which had no rule on the
# channels judged. A stored one is replayed by the rules it was decided by (``shares_flat``).
FLAT_ALL_ONLY_VERSIONS = frozenset({"1.0.0-b5", "1.0.0-b6", "1.0.0-b7"})
# At most this share of the signal channels were judged by the bad-channel step (none, when it was
# skipped): a channel rejected as flat, or that no criterion could judge, was not. The recording ends
# as it would, and the rule says that little of it was assessed, unless ``SHORT_RECORDING`` already does.
FEW_JUDGED_SHARE = 0.5
FEW_CHANNELS_JUDGED = "few-channels-judged"

DRIFT_FUNCTION = "eegprep.clean_drifts"
DRIFT_CALL: dict[str, Any] = {"transition": (0.25, 0.75), "attenuation": 80.0, "method": "fft"}

# Line noise: Zapline-plus (sccn/eegprep#1061, the port of the EEGLAB plugin), which replaced the
# conditional band-stops (nemarOrg/nemar-process#142; docs/recipes.md, "The line-noise step"). It is
# fitted once, its filters are stored, and the floor applies the stored filters with
# ``zapline_plus_apply`` (``nemar_floor/linenoise.py``), as ``replay`` does: no notch is applied.
ZAPLINE_FUNCTION = "eegprep.zapline_plus"
ZAPLINE_APPLY_FUNCTION = "eegprep.zapline_plus_apply"
# One frequency is ever cleaned: the peak of the whole-recording spectrum within 0.5 Hz of the
# dataset's mains (``mains.py`` decides the mains; ``qc.mains_statistics`` locates the peak), and only
# in a recording where a line stands there. Nothing is searched: the 47 to 63 Hz search of 1.0.0-b4
# found the shoulder of a notch the source applied, and cleaned a frequency that was not the mains.
# The value below is what the record's parameters state for ``noisefreqs``; the frequency itself is
# the recording's (``_filters.json``, ``lineNoise.peakHz``).
ZAPLINE_NOISEFREQS = "peak_near_mains"
# One round (docs/recipes.md, "The line-noise step"): the fixed count of components is 1 (under 9
# channels the method's own rule cannot choose any), the adaptive loop is off, so a chunk's fit depends
# on that chunk alone, and there is no extra pass (a second round is the floor's own decision,
# ``linenoise.fit``).
ZAPLINE_CALL: dict[str, Any] = {"fixedNremove": 1, "adaptiveSigma": False, "extra_pass_db": None}
# Every other option, at the Zapline-plus default read from eegprep's signature (``saveSpectra`` is
# left out: it keeps spectra in the in-memory report only and changes no decision). ``minfreq`` and
# ``maxfreq`` bound a search that an explicit frequency does not make.
ZAPLINE_APPLIED = (
    "minfreq",
    "maxfreq",
    "detectionWinsize",
    "coarseFreqDetectPowerDiff",
    "coarseFreqDetectLowerPowerDiff",
    "searchIndividualNoise",
    "freqDetectMultFine",
    "maxProportionAboveUpper",
    "maxProportionBelowLower",
    "adaptiveNremove",
    "noiseCompDetectSigma",
    "minsigma",
    "maxsigma",
    "chunkLength",
    "winSizeCompleteSpectrum",
    "detailedFreqBoundsUpper",
    "detailedFreqBoundsLower",
    "nkeep",
    "segmentLength",
    "minChunkLength",
    "prominenceQuantile",
)
# Zapline-plus estimates the whole recording's spectrum over at least 1 s windows of an eighth of it,
# and refuses a recording shorter than 8 s.
ZAPLINE_MIN_DURATION_S = 8.0
# How the step's filters are stored (``linenoise.ENCODINGS``): each chunk's two low-rank factors as
# Zapline-plus reports them (``unmixing``, ``mixing``), float64 little-endian, row-major, base64.
ZAPLINE_PROJECTOR_ENCODING = "lowrank_factors_float64le_base64"
# Which chunks of a fitted stage keep their removal: those where Zapline-plus detected a peak. This
# selection is method logic held in the recipe (the exception ``tests/recipes/test_upstream_first.py``
# names), retired when eegprep offers it as an option.
ZAPLINE_CHUNKS = "detected_peak_only"
# No chunk may remove more than round(C / COMPONENTS_CAP_DIVISOR) components (the method's cap), and
# a recording whose cap is 0 is not fitted (``too_few_channels``).
COMPONENTS_CAP_DIVISOR = 5
# A recording is fitted only where a line stands at the mains: the peak statistic ``E`` at least
# ``LINE_PRESENT_DB``. Without one, a dip statistic ``N`` at most ``SOURCE_NOTCHED_DB`` says the source
# filtered the mains out.
LINE_PRESENT_DB = 4.0
SOURCE_NOTCHED_DB = -6.0
# A round that does not lower ``E`` by at least this is undone. The value was set after the numbers
# of the 16 recordings with a line (of 25 examined) were seen: a post-hoc choice (docs/recipes.md).
ROUND_GAIN_DB = 1.0
# A second round runs when the floor's own excess at the mains is still above this after the first,
# and a recording with a round kept is ``cleaned`` at or under it, ``reduced`` above.
SECOND_ROUND_DB = 3.0
MAX_ROUNDS = 2
# Zapline-plus looks for a chunk's peak strictly within this of the frequency it is given. The peak
# near the mains is located on the whole-recording spectrum, whose grid is the rate over a power of
# two; when half that grid is above this tolerance (recordings under about 66 s, at any rate) a line
# can lie outside the engine's search, so the frequency given is then located on one window as long
# as the copy (``linenoise.given_frequency``).
ENGINE_PEAK_TOLERANCE_HZ = 0.05
# The detail of a recording whose spectrum has a bin of no power where the statistics read it: it is
# not fitted, and its word is ``frequency_not_measurable``.
LINE_ZERO_POWER_BIN = "zero_power_bin"
# The detail of a recording whose statistics read a band that holds no bin of the spectrum's grid (the
# dip band within 0.25 Hz of the mains, on the coarse grid of a short recording): it is not fitted,
# and its word is ``frequency_not_measurable``. An empty band is named before a bin of no power.
LINE_NO_BIN_IN_BAND = "no_bin_in_band"
# The details a ``frequency_not_measurable`` recording may carry, and no other may.
LINE_NOT_MEASURABLE_DETAILS = (LINE_ZERO_POWER_BIN, LINE_NO_BIN_IN_BAND)

# The one status word a recording's line-noise step ends with (``line_step`` in the table). A round was
# kept in the first two; no sample was changed in the others, of which the last four are skips: the
# step did not run.
LINE_CLEANED = "cleaned"
LINE_REDUCED = "reduced"
LINE_NOT_REDUCED = "not_reduced"
LINE_NONE = "no_line"
LINE_SOURCE_NOTCHED = "source_notched"
LINE_MAINS_UNDETERMINED = "mains_undetermined"
LINE_TOO_FEW_CHANNELS = "too_few_channels"
LINE_TOO_SHORT = "too_short"
LINE_NOT_MEASURABLE = "frequency_not_measurable"
LINE_KEPT = (LINE_CLEANED, LINE_REDUCED)
LINE_SKIPS = (
    LINE_MAINS_UNDETERMINED,
    LINE_NOT_MEASURABLE,
    LINE_TOO_SHORT,
    LINE_TOO_FEW_CHANNELS,
)
LINE_STATUSES = (*LINE_KEPT, LINE_NOT_REDUCED, LINE_NONE, LINE_SOURCE_NOTCHED, *LINE_SKIPS)
# What the spectrum of a recording that reached the test shows at the mains.
LINE_CLASSES = ("line_present", "source_notched", "no_line")

# The dataset's mains (``mains.py``): the survey's votes and the rule that turns counts into a mains.
MAINS_LINE_VOTE_DB = 3.0
MAINS_NOTCH_VOTE_DB = -3.0
MAINS_HARMONIC_HZ = 0.5
MAINS_STIMULATION_HZ = (3.0, 45.0)
MAINS_MIN_VOTES = 2
MAINS_VOTE_RATIO = 2
MAINS_NOTCH_SHARE = 0.1
MAINS_BASES = ("notch", "line", "line_with_harmonic", "declared", "undetermined")

# What a criterion measured is not returned, only the mask (sccn/eegprep#535); the RANSAC seed is
# ``clean_channels``'s default, which the floor does not pass (``determinism.SEEDS``).
#
# From 1.0.0-b8 the channels are judged on the samples outside the flat stretches channels share
# (``pipeline.remove_bad``), and not judged when those are fewer seconds than this: it gives RANSAC five
# windows of 5 s, of which a channel may fail two (``max_broken_time``), so no one or two spoil it.
CHANNELS_MIN_OUTSIDE_FLAT_S = 30.0
RANSAC_FUNCTION = "eegprep.clean_channels"
RANSAC_CALL: dict[str, Any] = {
    "corr_threshold": 0.8,
    "noise_threshold": 4.0,
    "window_len": 5.0,
    "max_broken_time": 0.4,
    "num_samples": 50,
    "subset_size": 0.25,
}
NOLOCS_FUNCTION = "eegprep.clean_channels_nolocs"
NOLOCS_CALL: dict[str, Any] = {
    "min_corr": 0.45,
    "ignored_quantile": 0.1,
    "window_len": 2.0,
    "max_broken_time": 0.5,
    "linenoise_aware": True,
}

WINDOWS_FUNCTION = "eegprep.clean_windows"
# The defaults of eegprep's pipeline function ``clean_artifacts`` (its ``WindowCriterion`` and
# ``WindowCriterionTolerances``): no lower bound, so a window is flagged for too much power only.
WINDOWS_CALL: dict[str, Any] = {"max_bad_channels": 0.25, "zthresholds": (-math.inf, 7)}
# From 1.0.0-b8 the windows are judged on the samples outside the flat stretches channels share
# (``pipeline.bad_windows``), and not judged at all when those are fewer seconds than this: the
# distribution ``clean_windows`` fits needs eleven windows, 4.4 s, and it raises under them.
WINDOWS_MIN_OUTSIDE_FLAT_S = 10.0
WINDOWS_APPLIED = (
    "window_len",
    "window_overlap",
    "max_dropout_fraction",
    "min_clean_fraction",
    "truncate_quant",
    "step_sizes",
    "shape_range",
)

QC_FUNCTION = "nemar_process.qc.floor_metrics"

MEASURE_FUNCTION = qc.SPECTRA_FUNCTION
SELECT_FUNCTION = "eegprep.pop_select"


def shares_flat(recipe_id: str, recipe_version: str) -> bool:
    """Whether a recipe's floor applies the rules on a stretch most channels share, on dead channels
    and on the channels judged, and judges and measures outside the stretches: every one but a ``nemar-floor`` of
    ``FLAT_ALL_ONLY_VERSIONS``."""
    return not (recipe_id == RECIPE_ID and recipe_version in FLAT_ALL_ONLY_VERSIONS)


def qc_parameters(judged: bool = True) -> dict[str, Any]:
    """The qc step's parameters, read from the constants the measurement applies, with the rule on the
    channels judged unless the floor had none (``shares_flat``).

    The plan hash is taken over what is recorded, so what is recorded is what ``qc.py`` uses and
    not a second copy of it: a change to the spectrum range or the scale changes the plan.
    """
    return {
        "spectrum_hz": list(qc.SPECTRUM_RANGE_HZ),
        "robust_amplitude": "{}*MAD".format(qc.MAD_SCALE),
        **({"rules": {"few_judged_share": FEW_JUDGED_SHARE}} if judged else {}),
    }


def flatline_parameters(shared: bool = True) -> dict[str, Any]:
    """The flatline step's parameters: the call, the rule on a stretch every channel shares and,
    unless the floor had none (``shares_flat``), those on dead channels and on a stretch most share."""
    rules: dict[str, Any] = {"flat_all_min_s": FLAT_ALL_MIN_S}
    if shared:
        rules.update(
            dead_channel_share=DEAD_CHANNEL_SHARE,
            flat_shared_share=FLAT_SHARED_SHARE,
            flat_shared_min_channels=FLAT_SHARED_MIN_CHANNELS,
            long_shared_flat_share=LONG_SHARED_FLAT_SHARE,
        )
    return {**FLATLINE_CALL, "rules": rules}


def removal_call() -> dict[str, Any]:
    """The keyword options the floor passes to ``zapline_plus`` beside the noise frequencies."""
    return dict(ZAPLINE_CALL)


def mains_rules() -> dict[str, Any]:
    """The constants of the mains survey (``mains.py``), as the line-noise step's parameters state them."""
    return {
        "line_vote_db": MAINS_LINE_VOTE_DB,
        "notch_vote_db": MAINS_NOTCH_VOTE_DB,
        "harmonic_hz": MAINS_HARMONIC_HZ,
        "stimulation_hz": list(MAINS_STIMULATION_HZ),
        "min_votes": MAINS_MIN_VOTES,
        "vote_ratio": MAINS_VOTE_RATIO,
        "notch_share": MAINS_NOTCH_SHARE,
        "bases": list(MAINS_BASES),
    }


def removal_parameters() -> dict[str, Any]:
    """The line-noise step's parameters: the noise frequency (the peak near the dataset's mains), the
    options passed, the defaults Zapline-plus applies to the rest, how the fitted filters are applied
    and stored, and the rules: what gates the step, which chunks keep their removal, when a round is
    kept, the statistics they read and how the dataset's mains is decided."""
    return {
        "noisefreqs": ZAPLINE_NOISEFREQS,
        **signature_defaults(run_zapline_plus, ZAPLINE_APPLIED),
        **removal_call(),
        "apply": ZAPLINE_APPLY_FUNCTION,
        "projector_encoding": ZAPLINE_PROJECTOR_ENCODING,
        "rules": {
            "min_duration_s": ZAPLINE_MIN_DURATION_S,
            "components_cap_divisor": COMPONENTS_CAP_DIVISOR,
            "line_present_db": LINE_PRESENT_DB,
            "source_notched_db": SOURCE_NOTCHED_DB,
            "round_gain_db": ROUND_GAIN_DB,
            "second_round_db": SECOND_ROUND_DB,
            "max_rounds": MAX_ROUNDS,
            "engine_peak_tolerance_hz": ENGINE_PEAK_TOLERANCE_HZ,
            "chunks": ZAPLINE_CHUNKS,
            "statistics": qc.mains_parameters(),
            "collateral": qc.collateral_parameters(),
            "mains": mains_rules(),
        },
    }


def components_cap(channels: int) -> int:
    """The most components a chunk may remove: round(C / 5), halves up (no channel count gives one)."""
    return math.floor(channels / COMPONENTS_CAP_DIVISOR + 0.5)


def bad_channel_rules(shared: bool = True) -> dict[str, Any]:
    """The constants that decide whether the bad-channel step runs and which branch it takes, the one
    on the samples outside the flat stretches unless the floor had none (``shares_flat``)."""
    return {
        "short_recording_s": SHORT_RECORDING_S,
        "few_channels": FEW_CHANNELS,
        "min_located_channels": qc.MIN_LOCATED_CHANNELS,
        "min_nolocs_srate_hz": MIN_NOLOCS_SRATE_HZ,
        **({"min_outside_flat_s": CHANNELS_MIN_OUTSIDE_FLAT_S} if shared else {}),
    }


def ransac_call() -> dict[str, Any]:
    """RANSAC's call: the floor's values, which a recipe that starts from the floor takes as they are."""
    return dict(RANSAC_CALL)


def ransac_parameters(shared: bool = True) -> dict[str, Any]:
    """The RANSAC branch's parameters: the call, the seed eegprep fixes inside (no argument) and
    the rules that decided to run it."""
    return {
        **ransac_call(),
        "rng_seed": SEEDS["clean_channels.ransac"],
        "rules": bad_channel_rules(shared),
    }


def nolocs_parameters(shared: bool = True) -> dict[str, Any]:
    """The no-locations branch's parameters: the call and the rules that decided to run it."""
    return {**NOLOCS_CALL, "rules": bad_channel_rules(shared)}


def windows_parameters(shared: bool = True) -> dict[str, Any]:
    """The window step's parameters: the call, what eegprep applies, and the rules that gate it, the
    one on the samples outside the flat stretches unless the floor had none (``shares_flat``)."""
    rules = {"short_recording_s": SHORT_RECORDING_S}
    if shared:
        rules["min_outside_flat_s"] = WINDOWS_MIN_OUTSIDE_FLAT_S
    return {
        **signature_defaults(clean_windows, WINDOWS_APPLIED),
        "max_bad_channels": WINDOWS_CALL["max_bad_channels"],
        # JSON holds no infinity: a bound that is infinite (no bound on that side) is stated as null
        "zthresholds": [
            float(bound) if math.isfinite(bound) else None for bound in WINDOWS_CALL["zthresholds"]
        ],
        "rules": rules,
    }
