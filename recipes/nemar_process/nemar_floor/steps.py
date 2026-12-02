"""The floor's step table: every value a step passes, in one place.

Each call below is the call ``process`` makes, and, through ``jsonable``, the parameters the record
states: the two cannot drift apart. Values eegprep applies without being asked (the defaults of the
function) are read from its signature at run time by ``plan.py``'s helpers, never copied here.

The values are the issue's and the plan's (docs/recipes.md has the table with the reasons).
"""

from __future__ import annotations

from typing import Any

from eegprep import clean_flatlines, clean_windows

# Zapline-plus's options and their defaults are the keyword parameters of this function; the public
# ``zapline_plus`` passes its options through to it, so its signature is where the defaults are read.
from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import run_zapline_plus

from nemar_process.common import qc
from nemar_process.common.determinism import SEEDS
from nemar_process.common.params import signature_defaults

RECIPE_ID = "nemar-floor"
RECIPE_VERSION = "1.0.0-b3"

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
# in STEP_ORDER's order. A literal, like STEP_ORDER: nemar-cli's registry holds the same map for this
# recipe version (shared/compute-recipes.ts), and tests/contract/test_checkpoint_maps.py compares this
# text with the pinned vectors. A change of either is a new recipe version on both sides.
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
    ("quality", ("qc",)),
)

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
        "Remove line noise at 50 or 60 Hz and its harmonics with Zapline-plus "
        "(spatial filters fitted per chunk)"
    ),
    "bad_channels": "Detect bad channels",
    "bad_windows": "Detect bad windows",
    "qc": "Quality metrics",
}

# Rules (decision O4): a change to any of these is a recipe version bump.
SHORT_RECORDING_S = 60.0
FEW_CHANNELS = 4
MIN_NOLOCS_SRATE_HZ = 110.0  # clean_channels_nolocs raises below this
NOISE_CRITERION_SRATE_HZ = 100.0  # clean_channels applies its noise criterion above this

SIGNAL_CHANNEL_TYPES = ["EEG", "untyped"]

FLATLINE_FUNCTION = "eegprep.clean_flatlines"
FLATLINE_CALL: dict[str, Any] = {"max_flatline_duration": 5.0, "max_allowed_jitter": 20.0}
# eegprep removes nothing, and only logs a warning on this logger, when every channel has a flat
# portion (sccn/eegprep#535); the floor listens to it for the length of the call and fails.
FLATLINE_LOGGER = clean_flatlines.__module__

DRIFT_FUNCTION = "eegprep.clean_drifts"
DRIFT_CALL: dict[str, Any] = {"transition": (0.25, 0.75), "attenuation": 80.0, "method": "fft"}

# Line noise: Zapline-plus (sccn/eegprep#1061, the port of the EEGLAB plugin), which replaced the
# conditional band-stops (nemarOrg/nemar-process#142; docs/recipes.md, "The line-noise step"). It is
# fitted once, its filters are stored, and the floor applies the stored filters with
# ``zapline_plus_apply`` (``nemar_floor/linenoise.py``), as ``replay`` does: no notch is applied.
ZAPLINE_FUNCTION = "eegprep.zapline_plus"
ZAPLINE_APPLY_FUNCTION = "eegprep.zapline_plus_apply"
# The noise frequencies are detected (``noisefreqs`` None), between 3 Hz below 50 Hz and 3 Hz above
# 60 Hz: half of Zapline-plus's ``detectionWinsize`` (6 Hz), the window its own ``'line'`` mode
# searches around a line frequency. Not its 17 to 99 Hz default, because the floor runs on every
# dataset without knowing its paradigm and a steady-state response (an auditory 40 Hz response, a
# visual flicker response) is a narrow-band peak that detection over that range removes as noise;
# not ``'line'``, which cleans only the stronger of 50 and 60 Hz. The harmonics are not searched: ZapLine
# removes them with their fundamental when four things hold (docs/recipes.md, "The line-noise step"):
# they share the fundamental's spatial pattern (each pattern takes components of its own); their
# patterns fit under the cap of round(C/5) components a chunk; the line period is a whole number of
# samples (else the boxcar leaves part of every harmonic in the smoothed part, which no component
# touches); and the fundamental is detected.
ZAPLINE_NOISEFREQS = None
# ``extra_pass_db`` (an EEGPrep extension of sccn/eegprep#1061, the owner's ruling of 2026-12-01): after
# the plugin's own cleaning, a noise frequency whose excess over its surroundings is still above 3 dB is
# fitted and cleaned once more (one extra stage, at most once per frequency). It takes out most of what
# the boxcar's fractional last tap leaves when the line period is not a whole number of samples
# (docs/recipes.md, "What it leaves"); what is left after it is measured and recorded.
ZAPLINE_CALL: dict[str, Any] = {"minfreq": 47.0, "maxfreq": 63.0, "extra_pass_db": 3.0}
# Every other option, at the Zapline-plus default read from eegprep's signature (``saveSpectra`` is
# left out: it keeps spectra in the in-memory report only and changes no decision).
ZAPLINE_APPLIED = (
    "fixedNremove",
    "detectionWinsize",
    "coarseFreqDetectPowerDiff",
    "coarseFreqDetectLowerPowerDiff",
    "searchIndividualNoise",
    "freqDetectMultFine",
    "maxProportionAboveUpper",
    "maxProportionBelowLower",
    "adaptiveNremove",
    "noiseCompDetectSigma",
    "adaptiveSigma",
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

# What a criterion measured is not returned, only the mask (sccn/eegprep#535); the RANSAC seed is
# ``clean_channels``'s default, which the floor does not pass (``determinism.SEEDS``).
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
WINDOWS_CALL: dict[str, Any] = {"max_bad_channels": 0.2, "zthresholds": (-3.5, 5.0)}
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


def qc_parameters() -> dict[str, Any]:
    """The qc step's parameters, read from the constants the measurement applies.

    The plan hash is taken over what is recorded, so what is recorded is what ``qc.py`` uses and
    not a second copy of it: a change to the spectrum range or the scale changes the plan.
    """
    return {
        "spectrum_hz": list(qc.SPECTRUM_RANGE_HZ),
        "robust_amplitude": "{}*MAD".format(qc.MAD_SCALE),
    }


def removal_call() -> dict[str, Any]:
    """The keyword options the floor passes to ``zapline_plus`` beside the noise frequencies."""
    return dict(ZAPLINE_CALL)


def removal_parameters() -> dict[str, Any]:
    """The line-noise step's parameters: the noise frequencies (None: detected), the options passed,
    the defaults Zapline-plus applies to the rest, how the fitted filters are applied and stored, and
    the rule that gates the step."""
    return {
        "noisefreqs": ZAPLINE_NOISEFREQS,
        **signature_defaults(run_zapline_plus, ZAPLINE_APPLIED),
        **removal_call(),
        "apply": ZAPLINE_APPLY_FUNCTION,
        "projector_encoding": ZAPLINE_PROJECTOR_ENCODING,
        "rules": {"min_duration_s": ZAPLINE_MIN_DURATION_S},
    }


def bad_channel_rules() -> dict[str, Any]:
    """The constants that decide whether the bad-channel step runs and which branch it takes."""
    return {
        "short_recording_s": SHORT_RECORDING_S,
        "few_channels": FEW_CHANNELS,
        "min_located_channels": qc.MIN_LOCATED_CHANNELS,
        "min_nolocs_srate_hz": MIN_NOLOCS_SRATE_HZ,
    }


def ransac_call() -> dict[str, Any]:
    """RANSAC's call: the floor's values, which a recipe that starts from the floor takes as they are."""
    return dict(RANSAC_CALL)


def ransac_parameters() -> dict[str, Any]:
    """The RANSAC branch's parameters: the call, the seed eegprep fixes inside (no argument) and
    the rules that decided to run it."""
    return {
        **ransac_call(),
        "rng_seed": SEEDS["clean_channels.ransac"],
        "rules": bad_channel_rules(),
    }


def nolocs_parameters() -> dict[str, Any]:
    """The no-locations branch's parameters: the call and the rules that decided to run it."""
    return {**NOLOCS_CALL, "rules": bad_channel_rules()}


def windows_parameters() -> dict[str, Any]:
    """The window step's parameters: the call, what eegprep applies, and the rule that gates it."""
    return {
        **signature_defaults(clean_windows, WINDOWS_APPLIED),
        **WINDOWS_CALL,
        "rules": {"short_recording_s": SHORT_RECORDING_S},
    }
