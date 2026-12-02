"""The floor's line-noise step: Zapline-plus fitted once, its filters stored, the stored filters applied.

``fit`` runs eegprep's ``zapline_plus`` on the working copy after the drift filter (with the options of
``steps.removal_parameters``) and returns what it fitted as the object ``_filters.json`` holds under
``lineNoise.zapline`` (``stored``): the noise frequencies it detected, in the order it cleaned them, its
stages (one per frequency, then one more for each frequency whose excess was still above
``extra_pass_db`` after it, each with its frequency and pass) and for each stage its chunks (sample
ranges), the noise peak and the smoothing period of each chunk, the components each removed and each
chunk's filter; and per frequency the excess Zapline-plus measured before the extra pass and at the end.
``apply`` decodes that object and applies its stages in order with eegprep's ``zapline_plus_apply``,
which never fits. The floor calls ``fit`` then ``apply`` on the same
copy, and ``replay`` calls ``apply`` alone on the same copy with the stored object, so the floor run
here and the floor replayed are one function of the data and the stored filters (gate I1).

A chunk's filter is the removal ``y = s + r - mixing @ (unmixing @ r)`` (``s`` the boxcar-smoothed
chunk, ``r`` the rest with its mean removed): ``unmixing`` (``k`` by channels) gives ZapLine's
normalized noise reference and ``mixing`` (channels by ``k``) its regression weights, ``k`` at most the
components the chunk removes, as ``zapline_plus`` reports them in ``report["filters"]`` and applies
them itself while fitting. The stored form is named by ``projectorEncoding``, and ``ENCODINGS`` holds
the one this layer reads, ``lowrank_factors_float64le_base64``: per chunk ``factorComponents``
(``k``) and the two factors as float64, little-endian, row-major, base64, null for a chunk that
removed nothing. A stored object of another encoding is refused (b3 is unpublished, so there is no
earlier encoding to read). The factors are ``16 * C * k`` bytes a chunk where the whole matrix would be
``8 * C * C``, and the recipe makes neither: it encodes and decodes eegprep's report, no numerics
(``test_upstream_first.py``).

``zapline_plus_apply`` applies factors the way the fit does, so on one host and one CPU the samples the
floor hands on are the bytes ``zapline_plus`` computed while fitting, and two runs store the same bytes
(the floor pins every thread pool to one, ``determinism.pinned_threads``, and ``zapline_plus`` limits
BLAS to one thread inside the call). Across hosts or CPU kinds the bytes are not promised: the BLAS and
LAPACK kernels underneath may round differently.
"""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from eegprep import zapline_plus, zapline_plus_apply

from nemar_process.common.determinism import rounded
from nemar_process.nemar_floor import steps

DTYPE = "<f8"
# Zapline-plus's measurements of one noise frequency (``analyticsResults``) that ``_filters.json``
# keeps, rounded to six decimals; a value Zapline-plus could not measure (NaN) is null.
ANALYTICS = (
    "sigmaFinal",
    "proportionRemoved",
    "proportionRemovedNoise",
    "proportionRemovedBelowNoise",
    "proportionBelowLower",
    "proportionAboveUpper",
    "ratioNoiseRaw",
    "ratioNoiseClean",
    "noisePowerRawDb",
    "noisePowerCleanDb",
)
ANALYTICS_DECIMALS = 6
# The one encoding this layer writes and reads, and the keys of a chunk stored in it.
FACTORS_ENCODING = "lowrank_factors_float64le_base64"
FACTOR_CHUNK_KEYS = (
    "start",
    "stop",
    "noisePeakHz",
    "smoothingPeriod",
    "componentsRemoved",
    "foundNoise",
    "factorComponents",
    "unmixing",
    "mixing",
)
STAGE_KEYS = ("frequencyHz", "pass", *ANALYTICS, "chunks")
STORED_KEYS = (
    "function",
    "apply",
    "projectorEncoding",
    "nChannels",
    "nSamples",
    "spectrumWindowS",
    "noiseFrequenciesHz",
    "extraPassDb",
    "excessDbBeforeExtraPass",
    "excessDbFinal",
    "stages",
)
# A stage's pass: the plugin's own cleaning of a frequency, or the extra one (``extra_pass_db``).
PASSES = (1, 2)


def _measured(value: Any) -> float | None:
    number = float(value)
    return rounded(number, ANALYTICS_DECIMALS) if math.isfinite(number) else None


def encoded(matrix: np.ndarray) -> str:
    """A float64 matrix as the base64 text of its little-endian, row-major bytes."""
    return base64.b64encode(np.ascontiguousarray(matrix, dtype=DTYPE).tobytes()).decode("ascii")


def decoded(text: Any, rows: int, columns: int) -> np.ndarray:
    """A stored matrix as a ``rows`` by ``columns`` float64 array; ValueError when it is not one."""
    if not isinstance(text, str):
        raise ValueError("a factor is base64 text")
    try:
        data = base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as error:
        raise ValueError("a factor is base64 text") from error
    if len(data) != rows * columns * 8:
        raise ValueError("a factor is not of its shape")
    matrix = np.frombuffer(data, dtype=DTYPE).reshape(rows, columns).astype(np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("a factor holds a value that is not finite")
    return matrix


def _factor_chunk(chunk: Mapping[str, Any]) -> dict[str, Any]:
    """One chunk of ``report["filters"]`` in the factors encoding."""
    removed = int(chunk["n_removed"])
    unmixing = np.asarray(chunk["unmixing"], dtype=np.float64)
    mixing = np.asarray(chunk["mixing"], dtype=np.float64)
    return {
        "factorComponents": int(unmixing.shape[0]) if removed else 0,
        "unmixing": encoded(unmixing) if removed else None,
        "mixing": encoded(mixing) if removed else None,
    }


def _factor_filter(chunk: Mapping[str, Any], channels: int) -> dict[str, Any]:
    """One stored chunk in the factors encoding as the factors ``zapline_plus_apply`` takes."""
    _shaped(chunk, FACTOR_CHUNK_KEYS)
    removed, rank = chunk["componentsRemoved"], chunk["factorComponents"]
    if not (_count(removed) and _count(rank)) or rank > removed:
        raise ValueError("a chunk's factors have at most the components it removes")
    if not removed:
        if (rank, chunk["unmixing"], chunk["mixing"]) != (0, None, None):
            raise ValueError("a chunk that removes nothing has no factors")
        return {"unmixing": None, "mixing": None, "projector": np.zeros((0, 0))}
    return {
        "unmixing": decoded(chunk["unmixing"], rank, channels),
        "mixing": decoded(chunk["mixing"], channels, rank),
        "projector": None,
    }


# projectorEncoding -> (what a chunk is stored as, how a stored chunk is read back)
ENCODINGS = {FACTORS_ENCODING: (_factor_chunk, _factor_filter)}


def fit(work: Mapping[str, Any]) -> dict[str, Any]:
    """Zapline-plus on the working copy, with the floor's options: what it fitted, as stored. The copy
    is not changed (``apply`` changes it)."""
    data = np.asarray(work["data"])
    view = {"data": data, "srate": float(work["srate"]), "trials": 1, "etc": {}}
    _, report = zapline_plus(view, steps.ZAPLINE_NOISEFREQS, **steps.removal_call())
    analytics = report["analyticsResults"]
    stored_as, _ = ENCODINGS[steps.ZAPLINE_PROJECTOR_ENCODING]
    stages = []
    for index, (frequency, passed, stage) in enumerate(
        zip(
            analytics["stageFrequencies"],
            analytics["stagePasses"],
            report["filters"],
            strict=True,
        )
    ):
        chunks = [
            {
                "start": int(chunk["start"]),
                "stop": int(chunk["stop"]),
                "noisePeakHz": float(chunk["noise_peak"]),
                "smoothingPeriod": float(chunk["smoothing_period"]),
                "componentsRemoved": int(chunk["n_removed"]),
                "foundNoise": bool(analytics["foundNoise"][index][number]),
                **stored_as(chunk),
            }
            for number, chunk in enumerate(stage)
        ]
        stages.append(
            {
                "frequencyHz": float(frequency),
                "pass": int(passed),
                **{name: _measured(analytics[name][index]) for name in ANALYTICS},
                "chunks": chunks,
            }
        )
    threshold = report["config"]["extra_pass_db"]
    return {
        "function": steps.ZAPLINE_FUNCTION,
        "apply": steps.ZAPLINE_APPLY_FUNCTION,
        "projectorEncoding": steps.ZAPLINE_PROJECTOR_ENCODING,
        "nChannels": int(data.shape[0]),
        "nSamples": int(data.shape[1]),
        "spectrumWindowS": float(report["config"]["winSizeCompleteSpectrum"]),
        "noiseFrequenciesHz": [float(f) for f in report["config"]["noisefreqs"]],
        # the extra pass's threshold and, per noise frequency in the order cleaned, its excess before
        # the extra pass and at the end (Zapline-plus's measure, six decimals, null where unmeasured)
        "extraPassDb": None if threshold is None else float(threshold),
        "excessDbBeforeExtraPass": [
            _measured(v) for v in analytics.get("excessDbBeforeExtraPass", [])
        ],
        "excessDbFinal": [_measured(v) for v in analytics.get("excessDbFinal", [])],
        "stages": stages,
    }


def _count(value: Any) -> bool:
    """Whether ``value`` is a whole number of zero or more (not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _shaped(value: Any, keys: tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or tuple(sorted(value)) != tuple(sorted(keys)):
        raise ValueError("the stored filters are not of their format")
    return value


def filters_of(stored: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """The stored object as the ``filters`` of a report ``zapline_plus_apply`` takes: one list per noise
    frequency, in the order cleaned, of one entry per chunk with its factors decoded. ValueError when
    the object is not of its format."""
    _shaped(stored, STORED_KEYS)
    if (stored["function"], stored["apply"]) != (
        steps.ZAPLINE_FUNCTION,
        steps.ZAPLINE_APPLY_FUNCTION,
    ):
        raise ValueError("the stored filters are another step's")
    encoding = stored["projectorEncoding"]
    if not isinstance(encoding, str) or encoding not in ENCODINGS:
        raise ValueError("the stored filters are in an encoding this layer does not read")
    _, read_back = ENCODINGS[encoding]
    channels, samples = stored["nChannels"], stored["nSamples"]
    if not all(_count(value) and value >= 1 for value in (channels, samples)):
        raise ValueError("the stored filters name no channels or no samples")
    listed = [_shaped(entry, STAGE_KEYS) for entry in stored["stages"]]
    _hold_stages(stored, listed)
    stages = []
    for entry in listed:
        stage = []
        # the chunks of a frequency cover the samples once, in order: [0, stop) ... [start, nSamples)
        bounds = [0] + [chunk["stop"] for chunk in entry["chunks"]]
        if not entry["chunks"] or bounds[-1] != samples:
            raise ValueError("the chunks do not cover the samples")
        for chunk, start, stop in zip(entry["chunks"], bounds[:-1], bounds[1:], strict=True):
            if not isinstance(chunk, Mapping):
                raise ValueError("the stored filters are not of their format")
            if not (_count(chunk.get("start")) and _count(chunk.get("stop"))):
                raise ValueError("a chunk's range is two sample indices")
            if (chunk["start"], chunk["stop"]) != (start, stop) or not start < stop:
                raise ValueError("the chunks do not cover the samples")
            removal = read_back(chunk, channels)
            if not all(
                isinstance(chunk[key], float) and math.isfinite(chunk[key]) and chunk[key] > 0
                for key in ("noisePeakHz", "smoothingPeriod")
            ):
                raise ValueError("a chunk's noise peak and smoothing period are positive numbers")
            stage.append(
                {
                    "start": chunk["start"],
                    "stop": chunk["stop"],
                    "noise_peak": chunk["noisePeakHz"],
                    "smoothing_period": chunk["smoothingPeriod"],
                    "n_removed": chunk["componentsRemoved"],
                    **removal,
                }
            )
        stages.append(stage)
    return stages


def _hold_stages(stored: Mapping[str, Any], listed: list[Mapping[str, Any]]) -> None:
    """The stages are each frequency's own pass, in the order cleaned, then the extra passes, each
    frequency at most once and in the same order; the excess lists have one value per frequency."""
    frequencies = stored["noiseFrequenciesHz"]
    if not isinstance(frequencies, list) or len(set(frequencies)) != len(frequencies):
        raise ValueError("the stored frequencies are not the cleaned ones")
    passes = [entry["pass"] for entry in listed]
    if any(isinstance(p, bool) or p not in PASSES for p in passes):
        raise ValueError("a stage's pass is 1 or 2")
    first = [entry["frequencyHz"] for entry in listed if entry["pass"] == 1]
    extra = [entry["frequencyHz"] for entry in listed if entry["pass"] == 2]
    if first != frequencies or passes != sorted(passes):
        raise ValueError("the stored frequencies are not the cleaned ones")
    if extra != [f for f in frequencies if f in extra] or len(set(extra)) != len(extra):
        raise ValueError("an extra pass is not one of a cleaned frequency")
    threshold = stored["extraPassDb"]
    if threshold is None:
        if extra or stored["excessDbBeforeExtraPass"] or stored["excessDbFinal"]:
            raise ValueError("extra passes without their threshold")
        return
    if not (isinstance(threshold, float) and math.isfinite(threshold) and threshold > 0):
        raise ValueError("the extra pass's threshold is a positive number")
    for key in ("excessDbBeforeExtraPass", "excessDbFinal"):
        values = stored[key]
        if not isinstance(values, list) or len(values) != len(frequencies):
            raise ValueError("the excess is one value per frequency")
        if not all(v is None or (isinstance(v, float) and math.isfinite(v)) for v in values):
            raise ValueError("an excess is a number or null")


def apply(work: dict[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """The working copy with the stored filters applied by ``zapline_plus_apply``, stage by stage in
    the order stored (each frequency's own pass, then the extra passes); unchanged when Zapline-plus
    found no noise frequency. ValueError
    when the stored filters are not of their format or not for this copy's channels and samples."""
    stages = filters_of(stored)
    data = np.asarray(work["data"])
    if (stored["nChannels"], stored["nSamples"]) != data.shape:
        raise ValueError("the stored filters are for another copy")
    if not stages:
        return work
    work["data"] = zapline_plus_apply(data, {"filters": stages})
    return work


def quality(stored: Mapping[str, Any]) -> dict[str, Any]:
    """The step's measurements, read from the stored object alone so that a replay states the same."""
    listed = stored["stages"]
    return {
        "noiseFrequenciesHz": list(stored["noiseFrequenciesHz"]),
        "spectrumWindowS": stored["spectrumWindowS"],
        "excessDbBeforeExtraPass": list(stored["excessDbBeforeExtraPass"]),
        "excessDbFinal": list(stored["excessDbFinal"]),
        "stageFrequenciesHz": [entry["frequencyHz"] for entry in listed],
        "stagePasses": [entry["pass"] for entry in listed],
        "nChunks": [len(entry["chunks"]) for entry in listed],
        "componentsRemoved": [
            [chunk["componentsRemoved"] for chunk in entry["chunks"]] for entry in listed
        ],
        "noisePowerRawDb": [entry["noisePowerRawDb"] for entry in listed],
        "noisePowerCleanDb": [entry["noisePowerCleanDb"] for entry in listed],
    }
