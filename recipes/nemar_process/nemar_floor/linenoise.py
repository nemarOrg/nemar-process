"""The floor's line-noise step: Zapline-plus fitted once, its filters stored, the stored filters applied.

``fit`` runs eegprep's ``zapline_plus`` on the working copy after the drift filter (with the options of
``steps.removal_parameters``) and returns what it fitted as the object ``_filters.json`` holds under
``lineNoise.zapline`` (``stored``): the noise frequencies it detected, in the order it cleaned them, and
for each its chunks (sample ranges), the noise peak and the smoothing period of each chunk, the
components each removed and each chunk's projector. ``apply`` decodes that object and applies it with
eegprep's ``zapline_plus_apply``, which never fits. The floor calls ``fit`` then ``apply`` on the same
copy, and ``replay`` calls ``apply`` alone on the same copy with the stored object, so the floor run
here and the floor replayed are one function of the data and the stored filters (gate I1).

A chunk's projector is the channels-by-channels matrix ``P`` that ``zapline_plus_apply`` applies as
``y = s + r - P @ r`` (``s`` the boxcar-smoothed chunk, ``r`` the rest, mean removed), exactly as
``zapline_plus`` reports it (``report["filters"]``): float64, little-endian, row-major, as base64, null
for a chunk that removed nothing. Stored whole it is exact, so the samples the floor hands on are the
bytes ``zapline_plus`` computed while fitting. It is also ``8 * C * C`` bytes a chunk (512 KiB at 256
channels before base64), which is what bounds the record (docs/recipes.md, "The line-noise step:
Zapline-plus"): its rank is at most the components the chunk removes, but storing its factors needs
them from eegprep (a decomposition here would be numerics in a recipe, ``test_upstream_first.py``).

Nothing here computes on samples or matrices: it encodes and decodes eegprep's own report, and the
floor pins every thread pool to one around it (``determinism.pinned_threads``; ``zapline_plus`` also
limits BLAS to one thread inside the call), so two runs on the same image store the same bytes.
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
CHUNK_KEYS = (
    "start",
    "stop",
    "noisePeakHz",
    "smoothingPeriod",
    "componentsRemoved",
    "foundNoise",
    "projector",
)
FREQUENCY_KEYS = ("frequencyHz", *ANALYTICS, "chunks")
STORED_KEYS = (
    "function",
    "apply",
    "projectorEncoding",
    "nChannels",
    "nSamples",
    "spectrumWindowS",
    "noiseFrequenciesHz",
    "frequencies",
)


def _measured(value: Any) -> float | None:
    number = float(value)
    return rounded(number, ANALYTICS_DECIMALS) if math.isfinite(number) else None


def encoded(matrix: np.ndarray) -> str:
    """A float64 matrix as the base64 text of its little-endian, row-major bytes."""
    return base64.b64encode(np.ascontiguousarray(matrix, dtype=DTYPE).tobytes()).decode("ascii")


def decoded(text: Any, rows: int, columns: int) -> np.ndarray:
    """A stored matrix as a ``rows`` by ``columns`` float64 array; ValueError when it is not one."""
    if not isinstance(text, str):
        raise ValueError("a projector is base64 text")
    try:
        data = base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as error:
        raise ValueError("a projector is base64 text") from error
    if len(data) != rows * columns * 8:
        raise ValueError("a projector is not of its shape")
    matrix = np.frombuffer(data, dtype=DTYPE).reshape(rows, columns).astype(np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("a projector holds a value that is not finite")
    return matrix


def fit(work: Mapping[str, Any]) -> dict[str, Any]:
    """Zapline-plus on the working copy, with the floor's options: what it fitted, as stored. The copy
    is not changed (``apply`` changes it)."""
    data = np.asarray(work["data"])
    view = {"data": data, "srate": float(work["srate"]), "trials": 1, "etc": {}}
    _, report = zapline_plus(view, steps.ZAPLINE_NOISEFREQS, **steps.removal_call())
    analytics = report["analyticsResults"]
    frequencies = []
    for index, (frequency, stage) in enumerate(
        zip(report["config"]["noisefreqs"], report["filters"], strict=True)
    ):
        chunks = [
            {
                "start": int(chunk["start"]),
                "stop": int(chunk["stop"]),
                "noisePeakHz": float(chunk["noise_peak"]),
                "smoothingPeriod": float(chunk["smoothing_period"]),
                "componentsRemoved": int(chunk["n_removed"]),
                "foundNoise": bool(analytics["foundNoise"][index][number]),
                "projector": encoded(chunk["projector"]) if int(chunk["n_removed"]) else None,
            }
            for number, chunk in enumerate(stage)
        ]
        frequencies.append(
            {
                "frequencyHz": float(frequency),
                **{name: _measured(analytics[name][index]) for name in ANALYTICS},
                "chunks": chunks,
            }
        )
    return {
        "function": steps.ZAPLINE_FUNCTION,
        "apply": steps.ZAPLINE_APPLY_FUNCTION,
        "projectorEncoding": steps.ZAPLINE_PROJECTOR_ENCODING,
        "nChannels": int(data.shape[0]),
        "nSamples": int(data.shape[1]),
        "spectrumWindowS": float(report["config"]["winSizeCompleteSpectrum"]),
        "noiseFrequenciesHz": [float(f) for f in report["config"]["noisefreqs"]],
        "frequencies": frequencies,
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
    frequency, in the order cleaned, of one entry per chunk with its projector decoded. ValueError when
    the object is not of its format."""
    _shaped(stored, STORED_KEYS)
    if (stored["function"], stored["apply"], stored["projectorEncoding"]) != (
        steps.ZAPLINE_FUNCTION,
        steps.ZAPLINE_APPLY_FUNCTION,
        steps.ZAPLINE_PROJECTOR_ENCODING,
    ):
        raise ValueError("the stored filters are another step's")
    channels, samples = stored["nChannels"], stored["nSamples"]
    if not all(_count(value) and value >= 1 for value in (channels, samples)):
        raise ValueError("the stored filters name no channels or no samples")
    listed = [_shaped(entry, FREQUENCY_KEYS) for entry in stored["frequencies"]]
    if [entry["frequencyHz"] for entry in listed] != stored["noiseFrequenciesHz"]:
        raise ValueError("the stored frequencies are not the cleaned ones")
    stages = []
    for entry in listed:
        stage = []
        # the chunks of a frequency cover the samples once, in order: [0, stop) ... [start, nSamples)
        bounds = [0] + [chunk["stop"] for chunk in entry["chunks"]]
        if not entry["chunks"] or bounds[-1] != samples:
            raise ValueError("the chunks do not cover the samples")
        for chunk, start, stop in zip(entry["chunks"], bounds[:-1], bounds[1:], strict=True):
            _shaped(chunk, CHUNK_KEYS)
            if not (_count(chunk["start"]) and _count(chunk["stop"])):
                raise ValueError("a chunk's range is two sample indices")
            if (chunk["start"], chunk["stop"]) != (start, stop) or not start < stop:
                raise ValueError("the chunks do not cover the samples")
            if not all(
                isinstance(chunk[key], float) and math.isfinite(chunk[key]) and chunk[key] > 0
                for key in ("noisePeakHz", "smoothingPeriod")
            ):
                raise ValueError("a chunk's noise peak and smoothing period are positive numbers")
            removed = chunk["componentsRemoved"]
            if not _count(removed):
                raise ValueError("a chunk removes a count of components")
            if removed:
                projector = decoded(chunk["projector"], channels, channels)
            elif chunk["projector"] is None:
                projector = np.zeros((0, 0))
            else:
                raise ValueError("a chunk that removes nothing has no projector")
            stage.append(
                {
                    "start": chunk["start"],
                    "stop": chunk["stop"],
                    "noise_peak": chunk["noisePeakHz"],
                    "smoothing_period": chunk["smoothingPeriod"],
                    "n_removed": removed,
                    "projector": projector,
                }
            )
        stages.append(stage)
    return stages


def apply(work: dict[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """The working copy with the stored filters applied by ``zapline_plus_apply``, frequency by
    frequency in the order cleaned; unchanged when Zapline-plus found no noise frequency. ValueError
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
    listed = stored["frequencies"]
    return {
        "noiseFrequenciesHz": list(stored["noiseFrequenciesHz"]),
        "spectrumWindowS": stored["spectrumWindowS"],
        "nChunks": [len(entry["chunks"]) for entry in listed],
        "componentsRemoved": [
            [chunk["componentsRemoved"] for chunk in entry["chunks"]] for entry in listed
        ],
        "noisePowerRawDb": [entry["noisePowerRawDb"] for entry in listed],
        "noisePowerCleanDb": [entry["noisePowerCleanDb"] for entry in listed],
    }
