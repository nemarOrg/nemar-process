"""Measurement only: what the recipes report about a recording, assembled from eegprep's own output.

Nothing here changes a signal. Where eegprep has no public function for a number the floor reports,
this module calls the one it has and does arithmetic on the answer, and says so beside the call
with the upstream gap it stands for (docs/upstream.md):

* the spectrum is eegprep's ``compute_spectra`` (sccn/eegprep#536: no public spectrum or line-noise helper);
  the line-noise excess and the median spectrum are arithmetic on its output;
* the robust amplitude is a median absolute deviation, NumPy median arithmetic (sccn/eegprep#536);
* the location guard is a rank test of the channel positions (sccn/eegprep#539: ``clean_channels`` accepts
  degenerate locations silently);
* the samples ASR repaired (``asr_repaired``) are found by comparing its input and its output with
  eegprep's own rule from ``clean_artifacts`` (sccn/eegprep#684: ``clean_asr`` does not return its
  repaired mask);
* the statistics of the mains line (``mains_spectrum``, ``mains_statistics``, ``peak_on_one_window``)
  are arithmetic on the line-noise engine's own estimator (Zapline-plus's ``pwelch``, a private module
  of eegprep), with a window that is not floored to whole seconds (the engine floors an eighth of the
  recording to whole seconds for its own spectrum, so the two spectra are not the same);
* the share of power a step removed in a band (``reference_spectrum``, ``removed_share``) is arithmetic
  on SciPy's Welch estimate, the one import of ``scipy.signal`` in the recipes package
  (``tests/recipes/test_upstream_first.py`` names it): eegprep has no public spectrum of a chosen
  window (sccn/eegprep#536).

The percentages are read from eegprep's own masks (``etc.clean_channel_mask`` for channels and the
sample mask ``clean_windows`` returns), never recomputed from the data.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# sccn/eegprep#536 and the risk of a private import (docs/upstream.md): eegprep's spectrum estimator, in a module that is not documented
# API (it imports matplotlib, which ``nemar_process.common`` points at a non-interactive backend).
# One test pins its answer; this is one of the two files that import such a module (the other is
# ``plan.py``, which imports the filter design).
from eegprep.functions.sigprocfunc.spectopo import compute_spectra

# sccn/eegprep#539: eegprep's own "has finite coordinates" test, also not documented API.
from eegprep.plugins.EEG_BIDS.coords import chanloc_has_coords

# The line-noise engine's own estimator (MATLAB's ``pwelch`` with a Hann window, half overlap), a
# private module of eegprep's Zapline-plus port: the mains statistics are read from it, with a window
# that is not floored to whole seconds.
from eegprep.plugins.zapline_plus._zapline import pwelch

# Measurement only (the module docstring): the Welch estimate of the collateral measure.
from scipy.signal import welch

from nemar_process.common.determinism import rounded
from nemar_process.common.params import signature_defaults

SPECTRA_FUNCTION = "eegprep.functions.sigprocfunc.spectopo.compute_spectra"
LINE_FREQUENCIES = (50, 60)
# The ten spectrum bins around a line frequency that are the baseline: the legacy `linenoise_magn`
# of sccn/NEMAR-pipeline takes bins ind-6:ind-2 and ind+2:ind+6.
NEIGHBOR_BIN_OFFSETS = (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6)
SPECTRUM_RANGE_HZ = (1, 70)
MAD_SCALE = 1.4826
MIN_LOCATED_CHANNELS = 4


# ---- locations --------------------------------------------------------------------------------


def located(chanloc: dict[str, Any]) -> bool:
    """Whether a channel has finite Cartesian coordinates, by eegprep's own test."""
    return bool(chanloc_has_coords(chanloc))


def count_located(chanlocs: list[dict[str, Any]]) -> int:
    return sum(1 for chanloc in chanlocs if located(chanloc))


@dataclass(frozen=True)
class LocationGuard:
    """Whether the channel positions are good enough for the RANSAC criterion.

    ``located`` says for each channel, in order, whether it has finite coordinates.
    """

    usable: bool
    located: tuple[bool, ...]

    @property
    def n_located(self) -> int:
        return sum(self.located)


def location_guard(chanlocs: list[dict[str, Any]]) -> LocationGuard:
    """More than half of the signal channels and at least four have finite X, Y, Z, and the
    unit-length position vectors have numerical rank 3.

    More than half, as ``clean_channels`` requires since sccn/eegprep#650 (``clean_channels.m``'s
    ``length([chanlocs.X]) > n/2``): exactly half located would be refused there with a
    ``ValueError``, so it takes the no-locations branch here.

    ``clean_channels`` raises nothing for positions that are one point, a line or a plane through
    the origin and silently removes a large part of the channels (sccn/eegprep#539), so the rank is tested
    here, before the call. It is a rank test, not a decomposition of the data.
    """
    flags = tuple(located(c) for c in chanlocs)
    points = [
        [float(c["X"]), float(c["Y"]), float(c["Z"])]
        for c, flag in zip(chanlocs, flags, strict=True)
        if flag
    ]
    n_located = len(points)
    if n_located < MIN_LOCATED_CHANNELS or 2 * n_located <= len(chanlocs):
        return LocationGuard(False, flags)
    matrix = np.asarray(points, dtype=np.float64)
    lengths = np.sqrt((matrix**2).sum(axis=1))
    unit = matrix[lengths > 0] / lengths[lengths > 0][:, None]
    rank = int(np.linalg.matrix_rank(unit)) if len(unit) else 0
    return LocationGuard(rank >= 3, flags)


# A channel's position fields in eegprep's ``chanlocs``: the Cartesian, EEGLAB's polar and the spherical.
POSITION_FIELDS = ("X", "Y", "Z", "theta", "radius", "sph_theta", "sph_phi", "sph_radius")


def unlocated_cleared(eeg: dict[str, Any], located: tuple[bool, ...]) -> dict[str, Any]:
    """A shallow copy of ``eeg`` in which each channel the guard counts as unlocated (``located``)
    has no position, for ``clean_channels``.

    eegprep's ``chanloc_has_coords``, which the guard follows, counts a channel with a NaN coordinate
    as unlocated; ``clean_channels`` counts it as located (sccn/eegprep#650) and then refuses the
    non-finite position with a ``ValueError`` (sccn/eegprep#609). Such a channel, unlocated for the
    guard but with a coordinate given (``_given``), gets every position field (``POSITION_FIELDS``) as
    the loaders give a channel with no position, an empty array, which both count as missing, so
    RANSAC uses the channels the guard counted, as it did before those changes; a channel with no
    coordinate given is left as it is. The clearing persists: ``clean_channels`` returns the copy's
    entries, so every later step, nemar-ica's ICLabel and its ``_chanlocs.tsv`` (``n/a`` in every
    place) included, sees the channel as one with no position, never with a theta and radius its
    coordinates do not support. The recording's own entries are not changed.
    """
    chanlocs = list(eeg["chanlocs"])
    if len(located) != len(chanlocs):
        raise ValueError("one located flag per channel")
    cleared = [
        {**chanloc, **{key: np.empty(0) for key in POSITION_FIELDS}}
        if not flag and any(_given(chanloc.get(key)) for key in ("X", "Y", "Z"))
        else chanloc
        for chanloc, flag in zip(chanlocs, located, strict=True)
    ]
    return {**eeg, "chanlocs": cleared}


def _given(value: Any) -> bool:
    """Whether a coordinate is there at all, by ``clean_channels``'s rule (its ``_is_missing_coord``,
    sccn/eegprep#650, MATLAB's ``isempty``): None, ``''`` and an empty sequence or array are missing;
    anything else, NaN included, is given."""
    if value is None or (isinstance(value, str) and value == ""):
        return False
    if isinstance(value, np.ndarray):
        return value.size > 0
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return True


# ---- spectra ----------------------------------------------------------------------------------


def spectra_db(eeg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Channels by frequencies, in dB of the power spectral density, and the frequencies.

    eegprep's Welch estimate: 1 s symmetric Hamming windows, no overlap, all of the data.
    """
    spectra, freqs, _ = compute_spectra(eeg["data"], int(eeg["pnts"]), float(eeg["srate"]))
    return np.asarray(spectra), np.asarray(freqs)


def line_noise_parameters() -> dict[str, Any]:
    """The plan parameters of the line-noise measurement: what eegprep's estimator applies by
    default (read from its signature) and the choices of the measurement itself."""
    return {
        **signature_defaults(compute_spectra, ("percent", "winsize", "overlap", "nfft", "wintype")),
        "frequencies_hz": list(LINE_FREQUENCIES),
        "peak": "nearest_bin",
        "neighbor_bin_offsets": list(NEIGHBOR_BIN_OFFSETS),
        "statistic": "mean_over_channels_of_db",
    }


def line_noise_excess(
    eeg: dict[str, Any], frequencies: tuple[int, ...] = LINE_FREQUENCIES
) -> dict[int, float | None]:
    """For each line frequency, the dB excess of its bin over the ten bins around it.

    The legacy ``linenoise_magn``: the mean over channels of the dB at the bin nearest the
    frequency, minus the mean over channels and over the ten neighboring bins. ``None`` where the
    neighborhood does not fit under the Nyquist bin, or the result is not finite.
    """
    spectra, freqs = spectra_db(eeg)
    found: dict[int, float | None] = {}
    for frequency in frequencies:
        i = int(np.argmin(np.abs(freqs - frequency)))
        low, high = i + NEIGHBOR_BIN_OFFSETS[0], i + NEIGHBOR_BIN_OFFSETS[-1]
        if low < 0 or high >= len(freqs):
            found[frequency] = None
            continue
        neighbors = [i + offset for offset in NEIGHBOR_BIN_OFFSETS]
        with np.errstate(invalid="ignore"):
            excess = float(np.mean(spectra[:, i]) - np.mean(spectra[:, neighbors]))
        found[frequency] = excess if math.isfinite(excess) else None
    return found


def spectrum_summary(eeg: dict[str, Any]) -> dict[str, Any]:
    """The median over channels of the dB at each integer hertz from 1 to 70 (or Nyquist)."""
    if eeg["data"].shape[0] == 0:
        return {"frequenciesHz": [], "medianDb": []}
    spectra, freqs = spectra_db(eeg)
    first, last = SPECTRUM_RANGE_HZ
    hertz, medians = [], []
    for frequency in range(first, last + 1):
        hits = np.flatnonzero(np.abs(freqs - frequency) < 1e-6)
        if len(hits) == 0:
            continue
        median = float(np.median(spectra[:, hits[0]]))
        hertz.append(frequency)
        medians.append(rounded(median, 3) if math.isfinite(median) else None)
    return {"frequenciesHz": hertz, "medianDb": medians}


# ---- the mains line: the statistics the floor's line-noise step decides on -----------------------

# The whole-recording spectrum's window, in seconds: an eighth of the recording, at least 1 s and at
# most 300 s (the engine floors the eighth to whole seconds for its own spectrum; this one does not).
MAINS_WINDOW_S = (1.0, 300.0)
MAINS_WINDOW_SHARE = 8.0
# The peak is the largest value within this of the mains; its baseline is the two bands from
# ``PEAK_BASELINE_HZ[0]`` to ``PEAK_BASELINE_HZ[1]`` below and above the peak.
PEAK_SEARCH_HZ = 0.5
PEAK_BASELINE_HZ = (1.0, 3.0)
# The dip is the median within this of the mains; its baseline is the two bands from
# ``DIP_BASELINE_HZ[0]`` to ``DIP_BASELINE_HZ[1]`` below and above the mains.
DIP_SEARCH_HZ = 0.25
DIP_BASELINE_HZ = (1.5, 3.0)
# The collateral measure's Welch estimate: Hann windows of 4 s, half overlap, no detrending.
COLLATERAL_WINDOW_S = 4.0
COLLATERAL_OVERLAP_S = 2.0
# Channels whose Welch estimate is taken at a time (``reference_spectrum``): the re-referenced block
# and its segments are the only copies made.
COLLATERAL_CHANNEL_BLOCK = 8
# Its bands, in hertz: below the mains (from 11 to 1 Hz under it), alpha and beta.
COLLATERAL_BELOW_HZ = (11.0, 1.0)
COLLATERAL_ALPHA_HZ = (8.0, 13.0)
COLLATERAL_BETA_HZ = (20.0, 30.0)


def _mean_db(data: np.ndarray, length: int, rate: float) -> tuple[np.ndarray, np.ndarray]:
    power, freqs = pwelch(np.ascontiguousarray(data.T), length, rate)
    with np.errstate(divide="ignore"):
        return (10.0 * np.log10(power)).mean(axis=1), np.asarray(freqs)


def mains_spectrum(data: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """``S(f)``: the mean over channels of the dB of the engine's own estimator on the whole copy
    (channels by samples), over a window of an eighth of it (``MAINS_WINDOW_S``, not floored to whole
    seconds), and the frequencies."""
    duration = data.shape[1] / rate
    low, high = MAINS_WINDOW_S
    length = round(max(low, min(high, duration / MAINS_WINDOW_SHARE)) * rate)
    return _mean_db(data, length, rate)


def grid_hz(freqs: np.ndarray) -> float:
    """The grid of a spectrum: the distance between two of its frequencies (``rate / nfft``)."""
    return float(freqs[1] - freqs[0])


def peak_on_one_window(data: np.ndarray, rate: float, mains: float) -> tuple[float, float]:
    """The frequency of the largest value within ``PEAK_SEARCH_HZ`` of the mains (the first, when
    several are equal) on the engine's estimator with one window as long as the copy, and that
    spectrum's grid: where the line is, on the finest grid the copy gives."""
    spectrum, freqs = _mean_db(data, int(data.shape[1]), rate)
    near = np.abs(freqs - mains) <= PEAK_SEARCH_HZ
    return float(freqs[near][np.argmax(spectrum[near])]), grid_hz(freqs)


def _two_bands(freqs: np.ndarray, center: float, inner: float, outer: float) -> np.ndarray:
    return ((freqs >= center - outer) & (freqs <= center - inner)) | (
        (freqs >= center + inner) & (freqs <= center + outer)
    )


def _mains_bands(
    freqs: np.ndarray, mains: float, peak_hz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bands ``mains_statistics`` reads besides the peak search: the peak's two side bands, the
    dip band within ``DIP_SEARCH_HZ`` of the mains, and the dip's two side bands."""
    return (
        _two_bands(freqs, peak_hz, *PEAK_BASELINE_HZ),
        np.abs(freqs - mains) <= DIP_SEARCH_HZ,
        _two_bands(freqs, mains, *DIP_BASELINE_HZ),
    )


def mains_band_empty(freqs: np.ndarray, mains: float, peak_hz: float) -> bool:
    """Whether a band ``mains_statistics`` reads holds no bin of the grid (the dip band within 0.25 Hz
    of the mains on a coarse grid): a statistic of such a band has no value, whatever the signal."""
    return not all(band.any() for band in _mains_bands(freqs, mains, peak_hz))


def mains_statistics(
    spectrum: np.ndarray, freqs: np.ndarray, mains: float
) -> tuple[float, float | None, float | None]:
    """The peak frequency, the peak statistic ``E`` and the dip statistic ``N`` of a spectrum
    (``mains_spectrum``) at the mains.

    The peak is the frequency of the largest value within ``PEAK_SEARCH_HZ`` of the mains (the first,
    when several are equal). ``E`` is that value minus the mean over the two bands 1 to 3 Hz below and
    above the peak. ``N`` is the median within ``DIP_SEARCH_HZ`` of the mains minus the mean over the
    two bands 1.5 to 3 Hz below and above the mains: far below zero where the source filtered the
    mains out. When any value of the spectrum that either statistic reads is not finite (a bin of
    no power), or either statistic is not finite (a band that holds no bin of the grid, as within
    0.25 Hz of the mains on a coarse one: ``mains_band_empty``), neither has a value: both are None
    (``linenoise.Examined.unmeasurable``).
    """
    near = np.abs(freqs - mains) <= PEAK_SEARCH_HZ
    peak_hz = float(freqs[near][np.argmax(spectrum[near])])
    peak_sides, middle, dip_sides = _mains_bands(freqs, mains, peak_hz)
    if not np.isfinite(spectrum[near | peak_sides | middle | dip_sides]).all():
        return peak_hz, None, None
    # an empty band's median or mean is nan, with numpy's warning: the guard below says so instead
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        peak = float(spectrum[near].max() - spectrum[peak_sides].mean())
        dip = float(np.median(spectrum[middle]) - spectrum[dip_sides].mean())
    if not (math.isfinite(peak) and math.isfinite(dip)):
        return peak_hz, None, None
    return peak_hz, peak, dip


def reference_spectrum(data: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The mean over channels of the dB of the Welch spectrum (Hann, 4 s windows, 2 s overlap, no
    detrending) of the copy re-referenced to its channel average, and the frequencies.

    It is taken ``COLLATERAL_CHANNEL_BLOCK`` channels at a time, so that neither the re-referenced
    copy nor Welch's segments are ever held for the whole recording. The channels' dB are added one
    channel at a time, in order, which is the sum ``mean(axis=0)`` takes over the whole array, so the
    value is that of the whole array to the bit (``tests/recipes/test_qc.py``)."""
    average = data.mean(axis=0, keepdims=True)
    total: np.ndarray | None = None
    freqs = np.empty(0)
    for start in range(0, int(data.shape[0]), COLLATERAL_CHANNEL_BLOCK):
        freqs, power = welch(
            data[start : start + COLLATERAL_CHANNEL_BLOCK] - average,
            fs=rate,
            window="hann",
            nperseg=int(COLLATERAL_WINDOW_S * rate),
            noverlap=int(COLLATERAL_OVERLAP_S * rate),
            detrend=False,
            axis=1,
        )
        with np.errstate(divide="ignore"):
            block = 10.0 * np.log10(power)
        for row in block:
            if total is None:
                total = row.copy()
            else:
                total += row
    if total is None:
        raise ValueError("a spectrum of no channel")
    return total / data.shape[0], np.asarray(freqs)


def removed_share(
    freqs: np.ndarray, before: np.ndarray, after: np.ndarray, low: float, high: float
) -> float | None:
    """``R(low, high)``: one minus ``10 ** ((mean_after - mean_before) / 10)``, each mean over the bins
    from ``low`` to ``high`` Hz of a ``reference_spectrum``. Signed: a negative share means power rose.
    None where the band holds no bin or the result is not finite."""
    band = (freqs >= low) & (freqs <= high)
    if not band.any():
        return None
    with np.errstate(invalid="ignore", over="ignore"):
        share = float(1.0 - 10.0 ** ((after[band].mean() - before[band].mean()) / 10.0))
    return share if math.isfinite(share) else None


def collateral(
    before: np.ndarray, after: np.ndarray, rate: float, mains: float
) -> dict[str, float | None]:
    """The signed share of power removed between two copies (channels by samples) below the mains, in
    alpha and in beta (``removed_share`` of their ``reference_spectrum``), to six decimals."""
    spectrum_before, freqs = reference_spectrum(before, rate)
    spectrum_after, _ = reference_spectrum(after, rate)
    under, over = COLLATERAL_BELOW_HZ
    bands = {
        "below": (mains - under, mains - over),
        "alpha": COLLATERAL_ALPHA_HZ,
        "beta": COLLATERAL_BETA_HZ,
    }
    return {
        name: rounded(removed_share(freqs, spectrum_before, spectrum_after, low, high), 6)
        for name, (low, high) in bands.items()
    }


def collateral_parameters() -> dict[str, Any]:
    """The collateral measure's constants, as the line-noise step's parameters state them."""
    return {
        "window_s": COLLATERAL_WINDOW_S,
        "overlap_s": COLLATERAL_OVERLAP_S,
        "below_mains_hz": list(COLLATERAL_BELOW_HZ),
        "alpha_hz": list(COLLATERAL_ALPHA_HZ),
        "beta_hz": list(COLLATERAL_BETA_HZ),
        "reference": "channel_average",
    }


def mains_parameters() -> dict[str, Any]:
    """The constants of the mains statistics, as the line-noise step's parameters state them."""
    return {
        "window_s": list(MAINS_WINDOW_S),
        "window_share": MAINS_WINDOW_SHARE,
        "peak_search_hz": PEAK_SEARCH_HZ,
        "peak_baseline_hz": list(PEAK_BASELINE_HZ),
        "dip_search_hz": DIP_SEARCH_HZ,
        "dip_baseline_hz": list(DIP_BASELINE_HZ),
    }


# ---- amplitude, masks and counts --------------------------------------------------------------


def robust_amplitude(data: np.ndarray) -> np.ndarray:
    """Per channel: 1.4826 times the median absolute deviation, in the unit of the samples."""
    centers = np.median(data, axis=1, keepdims=True)
    return MAD_SCALE * np.median(np.abs(data - centers), axis=1)


# A sample counts as unchanged by ASR's repair when the sum over the channels of the absolute change is
# below this, in microvolts: eegprep's own rule, the one clean_artifacts applies when it cuts the bursts
# ASR repairs (BurstRejection). clean_asr returns no mask of what it repaired (an upstream gap).
ASR_UNCHANGED_UV = 1e-8
ASR_COMPARE_BLOCK = 65536  # samples compared at a time, so the comparison holds no third full copy


def asr_repaired(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Which samples ASR's repair changed: True where the sum over the channels of
    ``|after - before|`` reaches ``ASR_UNCHANGED_UV`` (eegprep's rule in ``clean_artifacts``).
    Arithmetic on the input and on eegprep's output, block by block; nothing is changed. It stands for
    a mask ``clean_asr`` does not return (sccn/eegprep#684), and goes when eegprep returns one."""
    before = np.asarray(before)
    after = np.asarray(after)
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("the repair is not the input's shape")
    changed = np.zeros(before.shape[1], dtype=bool)
    for start in range(0, before.shape[1], ASR_COMPARE_BLOCK):
        stop = start + ASR_COMPARE_BLOCK
        moved = np.sum(np.abs(after[:, start:stop] - before[:, start:stop]), axis=0)
        changed[start:stop] = moved >= ASR_UNCHANGED_UV
    return changed


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The maximal stretches of False in a mask, as (start, length), in time order."""
    padded = np.concatenate(([True], np.asarray(mask, dtype=bool), [True]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == -1)
    ends = np.flatnonzero(edges == 1)
    return [(int(s), int(e - s)) for s, e in zip(starts, ends, strict=True)]


def channel_counts(
    *,
    n_input: int,
    n_signal: int,
    kept_after_flatline: np.ndarray,
    kept_final: np.ndarray,
    noise_only: np.ndarray,
    not_assessed: np.ndarray,
    bad_channels_assessed: bool,
) -> dict[str, Any]:
    """Channel counts over the signal channels, from the masks the steps returned.

    Every signal channel is in exactly one of four groups: flat (the flatline step removed it), bad
    (the bad-channel step removed it), not assessed (the bad-channel step did not judge it: it did
    not run, or the channel has no coordinates and the noise criterion needs a higher sampling rate)
    or good (judged and kept). ``noise_only`` marks the channels without coordinates that only the
    noise criterion judged, whether they passed or not; they are in ``nBad`` or ``nGood`` too.

    ``percentGood`` is the share of the signal channels reported good, so a channel nothing judged
    counts against it. When the bad-channel step did not run no channel was judged beyond flatline,
    and what would claim a channel is good or bad is None: zero would read as an assessment.
    """
    flat = int((~kept_after_flatline).sum())
    counts: dict[str, Any] = {
        "nInput": int(n_input),
        "nSignal": int(n_signal),
        "nFlatline": flat,
        "nBad": None,
        "nNoiseOnly": int(noise_only.sum()),
        "nNotAssessed": int(not_assessed.sum()),
        "nGood": None,
        "percentGood": None,
        "assessed": ["flatline"],
    }
    if bad_channels_assessed:
        good = int((kept_final & ~not_assessed).sum())
        counts["nBad"] = int((kept_after_flatline & ~kept_final).sum())
        counts["nGood"] = good
        counts["percentGood"] = rounded(100.0 * good / n_signal, 4)
        counts["assessed"] = ["flatline", "bad_channels"]
    return counts


def sample_counts(sample_mask: np.ndarray) -> dict[str, Any]:
    """Sample counts from the mask ``clean_windows`` returned."""
    mask = np.asarray(sample_mask, dtype=bool)
    good = int(mask.sum())
    return {
        "nTotal": int(mask.size),
        "nBad": int(mask.size - good),
        "nGood": good,
        "percentGood": rounded(100.0 * good / mask.size, 4),
        "nBadSegments": len(runs(mask)),
    }


def _by_frequency(values: dict[int, float | None]) -> dict[str, float | None]:
    return {str(frequency): rounded(value, 3) for frequency, value in sorted(values.items())}


# The unit of the samples a recipe is handed: every loader of either input converts to microvolts, so it
# is never the unit a store states its own values in.
UNIT = "uV"
SPECTRUM_UNIT = "dB of power spectral density, {}^2/Hz"


def floor_metrics(
    *,
    work: dict[str, Any],
    n_input: int,
    signal_names: list[str],
    kept_after_flatline: np.ndarray,
    kept_final: np.ndarray,
    noise_only: np.ndarray,
    not_assessed: np.ndarray,
    bad_channels_assessed: bool,
    sample_mask: np.ndarray | None,
    robust: np.ndarray,
    robust_names: list[str],
    line_before: dict[int, float | None],
    line_after: dict[int, float | None],
    removed_hz: Sequence[float],
    line: Mapping[str, Any],
    duration_s: float,
    srate_hz: float,
) -> dict[str, Any]:
    """The body of ``_qc.json``: everything over the signal channels, never the whole file.

    ``work`` is the working copy after the bad channels were removed (the spectrum is over the
    channels that remain), without the samples of the flat stretches channels share, if any; ``robust`` is measured earlier, on the copy that still holds the bad
    channels, and is passed in with its channel names.
    """
    return {
        "channels": channel_counts(
            n_input=n_input,
            n_signal=len(signal_names),
            kept_after_flatline=kept_after_flatline,
            kept_final=kept_final,
            noise_only=noise_only,
            not_assessed=not_assessed,
            bad_channels_assessed=bad_channels_assessed,
        ),
        "samples": None if sample_mask is None else sample_counts(sample_mask),
        "lineNoise": {
            "beforeDb": _by_frequency(line_before),
            "afterDb": _by_frequency(line_after),
            "removedHz": sorted(removed_hz),
            # what the line-noise step decided at the dataset's mains: the mains and its basis, the
            # status word, and the peak statistic before and after the step (null where the step
            # measured none); a peak left after a kept round is a line the floor left
            "mainsHz": line["mainsHz"],
            "mainsBasis": line["mainsBasis"],
            "status": line["status"],
            "peakDbBefore": line["peakDbBefore"],
            "peakDbAfter": line["peakDbAfter"],
            "roundsKept": line["roundsKept"],
        },
        "robustAmplitude": {
            "unit": UNIT,
            "names": list(robust_names),
            "values": [rounded(value, 4) for value in robust],
        },
        "spectrum": {
            "unit": SPECTRUM_UNIT.format(UNIT),
            **spectrum_summary(work),
        },
        "durationS": rounded(duration_s, 6),
        "samplingRateHz": rounded(srate_hz, 6),
    }
