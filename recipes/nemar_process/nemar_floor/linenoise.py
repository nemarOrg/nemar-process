"""The floor's line-noise step: at most two rounds of Zapline-plus at one frequency, stored, then applied.

The step cleans one frequency, the peak of the whole-recording spectrum within 0.5 Hz of the dataset's
mains (``mains.py``), and only in a recording where a line stands there (``examine``: the peak statistic
``E`` of ``qc.mains_statistics`` at least ``steps.LINE_PRESENT_DB``). Every other recording keeps its
samples as the drift filter left them. On a short recording, whose whole-recording spectrum has too
coarse a grid for the engine's own search, the frequency given is located on one window as long as the
copy instead (``given_frequency``).

A round (``one_round``) is eegprep's ``zapline_plus`` on a copy with that one frequency given, a fixed
count of one component, the adaptive loop off and no extra pass (``steps.ZAPLINE_CALL``), every other
option at its default. Its report holds exactly one stage. Every chunk of that stage in which
Zapline-plus detected no peak (``foundNoise`` false) has its removal set to nothing, and the stage is
applied to the round's input with ``zapline_plus_apply``. With the adaptive loop off a chunk's fit
depends on that chunk alone, so setting a chunk's removal to nothing before the filters are applied
equals never fitting it. This selection of chunks is method logic held in the recipe, an exception to
the rule that recipes hold none (``tests/recipes/test_upstream_first.py`` names it); it goes when
eegprep offers it as an option.

``fit`` runs at most ``steps.MAX_ROUNDS`` rounds and keeps a round only when it lowers ``E`` by at
least ``steps.ROUND_GAIN_DB`` (the peak located again on the copy measured): a first round that does
not is undone and nothing is stored; a second round runs only when the floor's own excess at the mains
(``qc.line_noise_excess``) is still above ``steps.SECOND_ROUND_DB`` after the first, and is undone the
same way. What it returns is what ``_filters.json`` holds under ``lineNoise.zapline`` (``stored``): the
frequency, and each kept stage with its round number and its chunks (sample ranges, the noise peak and
the smoothing period, whether a peak was detected, the components removed and the filter), or None
when no round was kept. ``apply`` decodes that object and applies its stages in order with eegprep's
``zapline_plus_apply``, which never fits. The floor calls ``fit`` then ``apply`` on the same copy, and
``replay`` calls ``apply`` alone on the same copy with the stored object, so the floor run here and the
floor replayed are one function of the data and the stored filters (gate I1).

A chunk's filter is the removal ``y = s + r - mixing @ (unmixing @ r)`` (``s`` the boxcar-smoothed
chunk, ``r`` the rest with its mean removed): ``unmixing`` (``k`` by channels) gives ZapLine's
normalized noise reference and ``mixing`` (channels by ``k``) its regression weights, ``k`` at most the
components the chunk removes, as ``zapline_plus`` reports them in ``report["filters"]``. The stored
form is named by ``projectorEncoding``, and ``ENCODINGS`` holds the one this layer reads,
``lowrank_factors_float64le_base64``: per chunk ``factorComponents`` (``k``) and the two factors as
float64, little-endian, row-major, base64, null for a chunk that removes nothing. A stored object of
another encoding is refused, and so is one in which a chunk without a detected peak removes a
component, or a chunk removes more than the method's cap of round(C / 5).

``zapline_plus_apply`` applies factors the way the fit does, so on one host and one CPU the samples the
floor hands on are the bytes the rounds computed, and two runs store the same bytes (the floor pins
every thread pool to one, ``determinism.pinned_threads``, and ``zapline_plus`` limits BLAS to one
thread inside the call). Across hosts or CPU kinds the bytes are not promised: the BLAS and LAPACK
kernels underneath may round differently.
"""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from eegprep import zapline_plus, zapline_plus_apply

from nemar_process.common import qc
from nemar_process.common.determinism import rounded
from nemar_process.nemar_floor import steps

DTYPE = "<f8"
# The statistics of the mains line are stored to six decimals; one that could not be measured is null.
STATISTIC_DECIMALS = 6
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
STAGE_KEYS = ("round", "frequencyHz", "chunks")
# The keys of one fitted round as the line-noise block lists it, kept or undone (``Fitted.rounds``).
ROUND_KEYS = ("round", "kept", "frequencyHz", "gridHz", "nChunks", "nChunksWithPeak")
STORED_KEYS = (
    "function",
    "apply",
    "projectorEncoding",
    "nChannels",
    "nSamples",
    "frequencyHz",
    "stages",
)


class StageUnexpected(ValueError):
    """Zapline-plus's report is not what one explicit frequency with these options gives: more or
    fewer than one stage, or a chunk that removes more than the method's cap. The recording fails at
    the line-noise step (``step_failed``, this class's name)."""


def statistic(value: Any) -> float | None:
    """A statistic as stored: six decimals, null when it has no value or is not finite."""
    if value is None:
        return None
    number = float(value)
    return rounded(number, STATISTIC_DECIMALS) if math.isfinite(number) else None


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
    if not int(chunk["n_removed"]):
        return {"factorComponents": 0, "unmixing": None, "mixing": None}
    unmixing = np.asarray(chunk["unmixing"], dtype=np.float64)
    mixing = np.asarray(chunk["mixing"], dtype=np.float64)
    return {
        "factorComponents": int(unmixing.shape[0]),
        "unmixing": encoded(unmixing),
        "mixing": encoded(mixing),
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
        return {"unmixing": None, "mixing": None}
    return {
        "unmixing": decoded(chunk["unmixing"], rank, channels),
        "mixing": decoded(chunk["mixing"], channels, rank),
    }


# projectorEncoding -> (what a chunk is stored as, how a stored chunk is read back)
ENCODINGS = {FACTORS_ENCODING: (_factor_chunk, _factor_filter)}


def one_round(
    data: np.ndarray, rate: float, peak_hz: float
) -> tuple[np.ndarray, list[dict[str, Any]], list[bool]]:
    """One round on a copy (channels by samples): the copy after it, the stage as applied (the chunks
    of Zapline-plus's report, those without a detected peak with their removal set to nothing) and,
    per chunk, whether a peak was detected. The copy handed in is not changed.

    ``StageUnexpected`` when the report does not hold exactly one stage or a chunk removes more than
    round(C / 5) components.
    """
    view = {"data": data, "srate": float(rate), "trials": 1, "etc": {}}
    # only the report is kept: the engine's own cleaned copy is dropped at once
    report = zapline_plus(view, [peak_hz], **steps.removal_call())[1]
    if len(report["filters"]) != 1:
        raise StageUnexpected("one explicit frequency gives one stage")
    found = [bool(value) for value in report["analyticsResults"]["foundNoise"][0]]
    cap = steps.components_cap(int(data.shape[0]))
    stage = []
    for chunk, has_peak in zip(report["filters"][0], found, strict=True):
        if int(chunk["n_removed"]) > cap:
            raise StageUnexpected("a chunk removes more components than the cap")
        chunk = dict(chunk)
        if not has_peak:
            # the recipe's own selection of chunks (the module docstring): no detected peak, no removal
            chunk["n_removed"] = 0
            chunk["unmixing"] = None
            chunk["mixing"] = None
        stage.append(chunk)
    return zapline_plus_apply(data, {"filters": [stage]}), stage, found


@dataclass(frozen=True)
class Examined:
    """What the spectrum of a copy shows at the mains: the peak's frequency, the peak statistic ``E``,
    the dip statistic ``N`` (``qc.mains_statistics``), the spectrum's grid, and the class they give."""

    peak_hz: float
    peak_db: float | None
    dip_db: float | None
    grid_hz: float = 0.0
    band_empty: bool = False

    @property
    def unmeasurable(self) -> bool:
        """Whether the statistics have no value (a band they read holds no bin of the grid, or the
        spectrum has a bin of no power where they read it): the recording is not fitted."""
        return self.peak_db is None or self.dip_db is None

    @property
    def unmeasurable_detail(self) -> str | None:
        """Why the statistics have no value, the detail of a ``frequency_not_measurable`` recording:
        ``steps.LINE_NO_BIN_IN_BAND`` for a band that holds no bin, else ``steps.LINE_ZERO_POWER_BIN``;
        None for a recording that is measurable."""
        if not self.unmeasurable:
            return None
        return steps.LINE_NO_BIN_IN_BAND if self.band_empty else steps.LINE_ZERO_POWER_BIN

    @property
    def line_class(self) -> str:
        present, notched, none = steps.LINE_CLASSES
        if self.peak_db is not None and self.peak_db >= steps.LINE_PRESENT_DB:
            return present
        if self.dip_db is not None and self.dip_db <= steps.SOURCE_NOTCHED_DB:
            return notched
        return none


def examine(data: np.ndarray, rate: float, mains: float) -> Examined:
    """The mains statistics of a copy (channels by samples)."""
    spectrum, freqs = qc.mains_spectrum(data, rate)
    peak_hz, peak_db, dip_db = qc.mains_statistics(spectrum, freqs, mains)
    return Examined(
        peak_hz, peak_db, dip_db, qc.grid_hz(freqs), qc.mains_band_empty(freqs, mains, peak_hz)
    )


def given_frequency(
    data: np.ndarray, rate: float, mains: float, examined: Examined
) -> tuple[float, float]:
    """The frequency the engine is given for a copy, and the grid it was located on.

    It is the peak ``examined`` located on the whole-recording spectrum when half that spectrum's grid
    is at most ``steps.ENGINE_PEAK_TOLERANCE_HZ``, the tolerance within which Zapline-plus looks for a
    chunk's peak. On a coarser grid (a short recording) the line can lie outside that search, so the
    frequency is located the same way, the largest value within 0.5 Hz of the mains, on the engine's
    estimator with one window as long as the copy (``qc.peak_on_one_window``). The class and the peak
    statistic stay on the whole-recording spectrum either way.
    """
    if examined.grid_hz / 2.0 <= steps.ENGINE_PEAK_TOLERANCE_HZ:
        return examined.peak_hz, examined.grid_hz
    return qc.peak_on_one_window(data, rate, mains)


def excess_at(data: np.ndarray, rate: float, mains: int) -> float | None:
    """The floor's own excess at the mains on a copy (``qc.line_noise_excess``)."""
    eeg = {"data": data, "pnts": int(data.shape[1]), "srate": float(rate)}
    return qc.line_noise_excess(eeg, (mains,))[mains]


@dataclass(frozen=True)
class Fitted:
    """What ``fit`` decided: every round it fitted, kept or undone (``rounds``: its number, whether it
    was kept, the frequency given to the engine, the grid that frequency was located on, its chunks
    and its chunks with a detected peak, so that an undone round says whether no chunk had a peak or
    the fit did not help), and the stored object of the rounds it kept (None when it kept none: the
    first round was undone)."""

    rounds: tuple[dict[str, Any], ...]
    stored: dict[str, Any] | None

    @property
    def rounds_fitted(self) -> int:
        return len(self.rounds)

    @property
    def rounds_kept(self) -> int:
        return 0 if self.stored is None else len(self.stored["stages"])


def _lowered(before: float | None, after: float | None) -> bool:
    """Whether a round lowered the peak statistic by at least ``steps.ROUND_GAIN_DB``; a statistic
    without a value lowers nothing."""
    return before is not None and after is not None and before - after >= steps.ROUND_GAIN_DB


def second_round_due(left: float | None) -> bool:
    """Whether a second round runs after a kept first one: the floor's own excess at the mains
    (``excess_at``, not the peak statistic) on the first round's copy has a value above
    ``steps.SECOND_ROUND_DB``, and the recipe allows two rounds."""
    return steps.MAX_ROUNDS > 1 and left is not None and left > steps.SECOND_ROUND_DB


def _round(
    number: int, kept: bool, given_hz: float, grid: float, found: list[bool]
) -> dict[str, Any]:
    """One fitted round as listed (``ROUND_KEYS``): its number, whether it was kept, the frequency
    given to the engine, the grid that frequency was located on, its chunks and its chunks with a
    detected peak."""
    values = (number, kept, float(given_hz), float(grid), len(found), sum(found))
    return dict(zip(ROUND_KEYS, values, strict=True))


def fit(work: Mapping[str, Any], mains: int, examined: Examined) -> Fitted:
    """At most two rounds on the working copy at the frequency ``given_frequency`` locates on it, each
    kept only when it lowers the peak statistic by at least ``steps.ROUND_GAIN_DB`` (the module
    docstring). The copy is not changed (``apply`` changes it)."""
    data = np.asarray(work["data"])
    rate = float(work["srate"])
    given_hz, grid = given_frequency(data, rate, mains, examined)
    first, stage, found = one_round(data, rate, given_hz)
    after_first = examine(first, rate, mains)
    if not _lowered(examined.peak_db, after_first.peak_db):
        # undone: the recording keeps the copy it came with
        return Fitted((_round(1, False, given_hz, grid, found),), None)
    kept = [_stage(1, given_hz, stage, found)]
    rounds = [_round(1, True, given_hz, grid, found)]
    if second_round_due(excess_at(first, rate, mains)):
        second, stage, found = one_round(first, rate, given_hz)
        del first  # the second round's copy is all that is still read
        helped = _lowered(after_first.peak_db, examine(second, rate, mains).peak_db)
        del second
        if helped:
            kept.append(_stage(2, given_hz, stage, found))
        rounds.append(_round(2, helped, given_hz, grid, found))
    return Fitted(
        tuple(rounds),
        {
            "function": steps.ZAPLINE_FUNCTION,
            "apply": steps.ZAPLINE_APPLY_FUNCTION,
            "projectorEncoding": steps.ZAPLINE_PROJECTOR_ENCODING,
            "nChannels": int(data.shape[0]),
            "nSamples": int(data.shape[1]),
            "frequencyHz": float(given_hz),
            "stages": kept,
        },
    )


def _stage(
    number: int, peak_hz: float, stage: list[dict[str, Any]], found: list[bool]
) -> dict[str, Any]:
    """One kept stage as stored: its round, its frequency and its chunks."""
    stored_as, _ = ENCODINGS[steps.ZAPLINE_PROJECTOR_ENCODING]
    return {
        "round": number,
        "frequencyHz": float(peak_hz),
        "chunks": [
            {
                "start": int(chunk["start"]),
                "stop": int(chunk["stop"]),
                "noisePeakHz": float(chunk["noise_peak"]),
                "smoothingPeriod": float(chunk["smoothing_period"]),
                "componentsRemoved": int(chunk["n_removed"]),
                "foundNoise": has_peak,
                **stored_as(chunk),
            }
            for chunk, has_peak in zip(stage, found, strict=True)
        ],
    }


def _count(value: Any) -> bool:
    """Whether ``value`` is a whole number of zero or more (not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _shaped(value: Any, keys: tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or tuple(sorted(value)) != tuple(sorted(keys)):
        raise ValueError("the stored filters are not of their format")
    return value


def filters_of(stored: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """The stored object as the ``filters`` of a report ``zapline_plus_apply`` takes: one list per kept
    round, in order, of one entry per chunk with its factors decoded. ValueError when the object is not
    of its format."""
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
        # the chunks of a stage cover the samples once, in order: [0, stop) ... [start, nSamples)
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
    """The stages are the kept rounds, 1 then 2, at least one and at most ``steps.MAX_ROUNDS``, each at
    the stored frequency; no chunk without a detected peak removes a component, and no chunk removes
    more than the cap of round(C / 5)."""
    frequency = stored["frequencyHz"]
    if not (isinstance(frequency, float) and math.isfinite(frequency) and frequency > 0):
        raise ValueError("the stored frequency is a positive number")
    rounds = [entry["round"] for entry in listed]
    if not rounds or rounds != list(range(1, len(rounds) + 1)) or len(rounds) > steps.MAX_ROUNDS:
        raise ValueError("the stored stages are not the kept rounds, in order")
    if any(isinstance(number, bool) for number in rounds):
        raise ValueError("a stage's round is a whole number")
    if any(entry["frequencyHz"] != frequency for entry in listed):
        raise ValueError("a stage is not at the stored frequency")
    cap = steps.components_cap(stored["nChannels"])
    for entry in listed:
        if not isinstance(entry["chunks"], list):
            raise ValueError("the stored filters are not of their format")
        for chunk in entry["chunks"]:
            if not isinstance(chunk, Mapping) or not isinstance(chunk.get("foundNoise"), bool):
                raise ValueError("a chunk says whether a peak was detected")
            removed = chunk.get("componentsRemoved")
            if not _count(removed):
                raise ValueError("a chunk's components are a count")
            if removed and not chunk["foundNoise"]:
                raise ValueError("a chunk without a detected peak removes nothing")
            if removed > cap:
                raise ValueError("a chunk removes more components than the cap")


def apply(work: dict[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """The working copy with the stored filters applied by ``zapline_plus_apply``, stage by stage in
    the order stored (the kept rounds). ValueError when the stored filters are not of their format or
    not for this copy's channels and samples."""
    stages = filters_of(stored)
    data = np.asarray(work["data"])
    if (stored["nChannels"], stored["nSamples"]) != data.shape:
        raise ValueError("the stored filters are for another copy")
    work["data"] = zapline_plus_apply(data, {"filters": stages})
    return work


def chunk_counts(stored: Mapping[str, Any] | None) -> dict[str, Any]:
    """What the kept stages did, per stage, read from the stored object alone so that a replay states
    the same: the chunks, the chunks with a detected peak and the components each chunk removed."""
    listed = [] if stored is None else stored["stages"]
    return {
        "nChunks": [len(entry["chunks"]) for entry in listed],
        "nChunksWithPeak": [
            sum(1 for chunk in entry["chunks"] if chunk["foundNoise"]) for entry in listed
        ],
        "componentsRemoved": [
            [chunk["componentsRemoved"] for chunk in entry["chunks"]] for entry in listed
        ],
    }
