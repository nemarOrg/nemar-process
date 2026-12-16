"""QC measurement: what is reported about a recording, checked against independent arithmetic.

The line-noise and spectrum numbers are compared with SciPy's own Welch estimator, used here as the
oracle (the recipes themselves never import it: tests/recipes/test_upstream_first.py). The counts
are compared with hand-built masks.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from nemar_process.common import io, qc
from recipe_support import DATASET, TEST_LOAD_BOUND
from scipy import signal as scipy_signal


def eeg_like(data, srate):
    data = np.asarray(data, dtype=np.float64)
    return {"data": data, "pnts": data.shape[1], "srate": float(srate), "nbchan": data.shape[0]}


def noise(channels, seconds, srate, seed=0):
    return np.random.default_rng(seed).standard_normal((channels, int(seconds * srate)))


def sinusoid(frequency, amplitude, seconds, srate):
    t = np.arange(int(seconds * srate)) / srate
    return amplitude * np.sin(2 * np.pi * frequency * t)


def welch_db(data, srate):
    """The estimator EEGLAB's spectopo uses, from SciPy: 1 s symmetric Hamming windows, no overlap."""
    nperseg = round(srate)
    window = scipy_signal.windows.hamming(nperseg, sym=True)
    freqs, power = scipy_signal.welch(
        data, fs=srate, window=window, nperseg=nperseg, noverlap=0, detrend=False
    )
    return freqs, 10 * np.log10(power)


def oracle_excess(data, srate, frequency):
    freqs, db = welch_db(data, srate)
    i = int(np.argmin(np.abs(freqs - frequency)))
    neighbors = [i - 6, i - 5, i - 4, i - 3, i - 2, i + 2, i + 3, i + 4, i + 5, i + 6]
    return float(np.mean(db[:, i]) - np.mean(db[:, neighbors]))


# ---- line noise -------------------------------------------------------------------------------


def test_the_line_noise_excess_is_the_legacy_formula_checked_against_scipys_welch():
    srate = 250
    data = noise(4, 30, srate) + sinusoid(50, 5.0, 30, srate) + sinusoid(60, 1.0, 30, srate)
    found = qc.line_noise_excess(eeg_like(data, srate))
    assert set(found) == {50, 60}
    for frequency in (50, 60):
        assert found[frequency] == pytest.approx(oracle_excess(data, srate, frequency), abs=1e-6)
    low, high = found[60], found[50]
    assert low is not None
    assert high is not None
    assert high > low > 0


def test_white_noise_has_no_excess_at_either_frequency():
    found = qc.line_noise_excess(eeg_like(noise(6, 60, 250), 250))
    for frequency in (50, 60):
        excess = found[frequency]
        assert excess is not None
        assert abs(excess) < 1.5


def test_the_excess_is_the_mean_over_channels_of_the_db_not_the_db_of_a_mean():
    srate = 250
    data = noise(2, 30, srate)
    data[0] += sinusoid(50, 20.0, 30, srate)
    found = qc.line_noise_excess(eeg_like(data, srate))
    assert found[50] == pytest.approx(oracle_excess(data, srate, 50), abs=1e-6)
    only_one = qc.line_noise_excess(eeg_like(data[:1], srate))[50]
    mean_of_dbs = found[50]
    assert mean_of_dbs is not None
    assert only_one is not None
    assert mean_of_dbs < only_one


def test_a_frequency_whose_neighborhood_does_not_fit_under_nyquist_is_not_measurable():
    low = qc.line_noise_excess(eeg_like(noise(3, 30, 128), 128))
    assert low[50] is not None
    assert low[60] is None  # nyquist is 64 Hz and the neighborhood reaches 66 Hz
    very_low = qc.line_noise_excess(eeg_like(noise(3, 30, 100), 100))
    assert very_low == {50: None, 60: None}


def test_both_frequencies_are_measurable_at_200_and_250_hz():
    for srate in (200, 250, 500):
        found = qc.line_noise_excess(eeg_like(noise(3, 30, srate), srate))
        assert all(value is not None for value in found.values()), srate


def test_a_value_that_is_not_finite_is_reported_as_not_measurable():
    data = noise(3, 30, 250)
    data[1, 100] = np.nan  # the loader refuses such data; the measurement does not trust that
    found = qc.line_noise_excess(eeg_like(data, 250))
    assert found == {50: None, 60: None}


# ---- spectrum ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("srate", "top"), [(200, 70), (250, 70), (128, 64), (100, 50)])
def test_the_spectrum_has_a_bin_for_each_integer_hertz_up_to_70_or_nyquist(srate, top):
    summary = qc.spectrum_summary(eeg_like(noise(3, 20, srate), srate))
    assert summary["frequenciesHz"] == list(range(1, top + 1))
    assert len(summary["medianDb"]) == top


def test_the_spectrum_is_the_median_over_channels_of_the_db_at_each_bin():
    srate = 200
    data = noise(3, 30, srate)
    data[0] *= 3.0
    data[1] *= 0.5
    summary = qc.spectrum_summary(eeg_like(data, srate))
    freqs, db = welch_db(data, srate)
    expected = [round(float(np.median(db[:, int(f)])), 3) for f in summary["frequenciesHz"]]
    assert summary["medianDb"] == pytest.approx(expected, abs=1.1e-3)
    assert all(round(v, 3) == v for v in summary["medianDb"])
    assert freqs[10] == 10.0


def test_the_spectrum_of_no_channels_is_empty_not_invented():
    summary = qc.spectrum_summary(eeg_like(np.zeros((0, 4000)), 200))
    assert summary == {"frequenciesHz": [], "medianDb": []}


# ---- robust amplitude -------------------------------------------------------------------------


def test_the_robust_amplitude_is_1_4826_times_the_median_absolute_deviation():
    data = np.array(
        [[1.0, 2.0, 3.0, 4.0, 100.0], [0.0, 0.0, 0.0, 0.0, 0.0], [5.0, 5.0, 7.0, 9.0, 9.0]]
    )
    values = qc.robust_amplitude(data)
    # median 3, absolute deviations 2 1 0 1 97, median 1
    assert values[0] == pytest.approx(1.4826)
    assert values[1] == 0.0
    # median 7, absolute deviations 2 2 0 2 2, median 2
    assert values[2] == pytest.approx(2 * 1.4826)


def test_the_robust_amplitude_of_gaussian_noise_is_its_standard_deviation():
    data = 7.0 * noise(3, 200, 250)
    assert qc.robust_amplitude(data) == pytest.approx([7.0] * 3, rel=0.02)


# ---- runs and counts --------------------------------------------------------------------------


def test_runs_are_the_maximal_stretches_of_false_with_their_start_and_length():
    t, f = True, False
    assert qc.runs(np.array([t, t, t])) == []
    assert qc.runs(np.array([f, f, f])) == [(0, 3)]
    assert qc.runs(np.array([f, t, t])) == [(0, 1)]
    assert qc.runs(np.array([t, t, f])) == [(2, 1)]
    assert qc.runs(np.array([t, f, f, t, f, t, t, f, f, f])) == [(1, 2), (4, 1), (7, 3)]
    assert qc.runs(np.array([f, t, f, t, f])) == [(0, 1), (2, 1), (4, 1)]
    assert qc.runs(np.array([], dtype=bool)) == []


def mask_of(values):
    return np.array(values, dtype=bool)


def counts_of(**overrides):
    """channel_counts over six signal channels (eight in the file), every channel kept and judged."""
    arguments = {
        "n_input": 8,
        "n_signal": 6,
        "kept_after_flatline": np.ones(6, dtype=bool),
        "kept_final": np.ones(6, dtype=bool),
        "noise_only": np.zeros(6, dtype=bool),
        "not_assessed": np.zeros(6, dtype=bool),
        "bad_channels_assessed": True,
    }
    arguments.update(overrides)
    return qc.channel_counts(**arguments)


def test_channel_counts_come_from_the_masks():
    counts = counts_of(
        kept_after_flatline=np.array([True, True, False, True, True, True]),
        kept_final=np.array([True, False, False, True, True, True]),
    )
    assert counts == {
        "nInput": 8,
        "nSignal": 6,
        "nFlatline": 1,
        "nBad": 1,
        "nNoiseOnly": 0,
        "nNotAssessed": 0,
        "nGood": 4,
        "percentGood": 66.6667,
        "assessed": ["flatline", "bad_channels"],
    }


def test_a_channel_judged_on_noise_alone_is_good_or_bad_like_any_other_and_counted_apart():
    counts = counts_of(
        kept_final=np.array([True, False, True, True, True, True]),
        noise_only=np.array([False, True, False, False, True, True]),
    )
    assert (counts["nBad"], counts["nGood"], counts["nNoiseOnly"]) == (1, 5, 3)
    assert counts["percentGood"] == 83.3333


def test_a_channel_the_step_did_not_judge_is_never_counted_good():
    counts = counts_of(not_assessed=np.array([False, False, False, False, True, True]))
    assert (counts["nGood"], counts["nNotAssessed"], counts["nBad"]) == (4, 2, 0)
    assert counts["percentGood"] == 66.6667  # of all six: the two it could not judge are not good
    assert counts["assessed"] == ["flatline", "bad_channels"]


def test_when_bad_channels_were_not_assessed_what_would_claim_good_or_bad_is_null():
    mask = np.array([True, True, False, True])
    counts = qc.channel_counts(
        n_input=4,
        n_signal=4,
        kept_after_flatline=mask,
        kept_final=mask,
        noise_only=np.zeros(4, dtype=bool),
        not_assessed=mask.copy(),
        bad_channels_assessed=False,
    )
    assert counts["nFlatline"] == 1
    assert counts["nNotAssessed"] == 3
    assert (counts["nBad"], counts["nGood"], counts["percentGood"]) == (None, None, None)
    assert counts["assessed"] == ["flatline"]


@pytest.mark.parametrize(
    ("after_flat", "final", "noise_only", "not_assessed"),
    [
        ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
        ([1, 1, 0, 1, 1], [1, 0, 0, 1, 1], [0, 1, 0, 0, 1], [0, 0, 0, 0, 1]),
        ([0, 1, 1, 1, 0], [0, 1, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0]),
    ],
)
def test_every_signal_channel_is_in_exactly_one_of_flat_bad_not_assessed_or_good(
    after_flat, final, noise_only, not_assessed
):
    counts = counts_of(
        n_signal=5,
        kept_after_flatline=mask_of(after_flat),
        kept_final=mask_of(final),
        noise_only=mask_of(noise_only),
        not_assessed=mask_of(not_assessed),
    )
    assert counts["nFlatline"] + counts["nBad"] + counts["nNotAssessed"] + counts["nGood"] == 5


def test_sample_counts_come_from_the_sample_mask():
    mask = np.array([True, False, False, True, True, False, True, True, True, True])
    assert qc.sample_counts(mask) == {
        "nTotal": 10,
        "nBad": 3,
        "nGood": 7,
        "percentGood": 70.0,
        "nBadSegments": 2,
    }


# ---- the location guard -----------------------------------------------------------------------


def chanlocs_of(points):
    return [
        {"labels": "C{}".format(i), "X": None if p is None else float(p[0])}
        | ({"Y": None, "Z": None} if p is None else {"Y": float(p[1]), "Z": float(p[2])})
        for i, p in enumerate(points)
    ]


def head(count=19, seed=1):
    """Points on a sphere of radius 80 mm, spread in all three dimensions."""
    rng = np.random.default_rng(seed)
    points = rng.standard_normal((count, 3))
    return 80.0 * points / np.sqrt((points**2).sum(axis=1, keepdims=True))


def test_the_real_fixture_locations_are_usable():
    loaded = io.load(io.discover(DATASET)[0], max_channel_samples=TEST_LOAD_BOUND)
    signal = io.signal_channel_indices(loaded.eeg)
    guard = qc.location_guard([loaded.eeg["chanlocs"][i] for i in signal])
    assert guard.usable is True
    assert guard.n_located == 19
    assert len(guard.located) == 21


def test_a_head_of_points_is_usable_and_the_rank_is_three():
    guard = qc.location_guard(chanlocs_of(head()))
    assert guard.usable is True


@pytest.mark.parametrize(
    ("label", "points"),
    [
        ("one point", [(10.0, 20.0, 30.0)] * 8),
        ("a line", [(10.0 + 5 * i, 0.0, 0.0) for i in range(8)]),
        (
            "a plane through the origin",
            [(float(x), float(y), 0.0) for x in range(-2, 3) for y in range(-2, 2)],
        ),
    ],
)
def test_degenerate_geometry_is_not_usable_though_every_channel_is_located(label, points):
    guard = qc.location_guard(chanlocs_of(points))
    assert guard.n_located == len(points), label  # enough positions, and not enough of a head
    assert guard.usable is False, label


def test_fewer_than_half_of_the_channels_located_is_not_usable():
    points = list(head(10)) + [None] * 11
    guard = qc.location_guard(chanlocs_of(points))
    assert (guard.usable, guard.n_located, len(guard.located)) == (False, 10, 21)
    assert qc.location_guard(chanlocs_of(list(head(11)) + [None] * 10)).usable is True


def test_exactly_half_of_the_channels_located_is_not_usable():
    """``clean_channels`` needs more than half of the channels located (sccn/eegprep#650) and raises
    on exactly half, so exactly half takes the no-locations branch."""
    guard = qc.location_guard(chanlocs_of(list(head(10)) + [None] * 10))
    assert (guard.usable, guard.n_located, len(guard.located)) == (False, 10, 20)
    assert qc.location_guard(chanlocs_of(list(head(11)) + [None] * 10)).usable is True


def test_a_channel_with_a_nan_coordinate_reaches_ransac_with_no_position_at_all():
    """A channel the guard counts as unlocated but that gives a coordinate (NaN) gets every position
    field as the loaders give none, an empty array, theta and radius included; a channel with no
    coordinate given is left as it is; the recording's own entries are not changed."""
    chanlocs = chanlocs_of([*head(3), (float("nan"), 1.0, 2.0), None])
    chanlocs[3]["theta"], chanlocs[3]["radius"] = 12.5, 0.3
    chanlocs[4]["theta"] = 40.0  # no coordinate given: not touched
    eeg = {"chanlocs": chanlocs, "data": np.zeros((5, 3))}
    guard = qc.location_guard(chanlocs)
    assert guard.located == (True, True, True, False, False)
    cleared = qc.unlocated_cleared(eeg, guard.located)["chanlocs"]
    assert cleared[:3] == chanlocs[:3]
    assert cleared[4] is chanlocs[4]
    for key in qc.POSITION_FIELDS:
        assert isinstance(cleared[3][key], np.ndarray), key
        assert cleared[3][key].size == 0, key
    assert cleared[3]["labels"] == "C3"
    assert np.isnan(chanlocs[3]["X"])  # the recording's own entry is unchanged
    assert chanlocs[3]["theta"] == 12.5
    assert qc.unlocated_cleared(eeg, guard.located)["data"] is eeg["data"]
    with pytest.raises(ValueError, match="one located flag per channel"):
        qc.unlocated_cleared(eeg, guard.located[:3])


@pytest.mark.parametrize(
    ("value", "given"),
    [
        (None, False),
        ("", False),
        ([], False),
        (np.empty(0), False),
        (float("nan"), True),
        (0.0, True),
    ],
)
def test_a_coordinate_is_given_by_clean_channels_rule(value, given):
    from eegprep.plugins.clean_rawdata.clean_channels import _is_missing_coord

    assert qc._given(value) is given
    assert _is_missing_coord(value) is not given  # eegprep's own rule, the one RANSAC applies


def test_fewer_than_four_located_channels_is_not_usable_even_when_they_are_most_of_the_set():
    guard = qc.location_guard(chanlocs_of(list(head(3))))
    assert (guard.usable, guard.n_located) == (False, 3)


def test_no_locations_at_all_is_not_usable():
    guard = qc.location_guard(chanlocs_of([None] * 6))
    assert (guard.usable, guard.n_located) == (False, 0)


def test_a_channel_at_the_origin_is_dropped_from_the_rank_test_only():
    points = [(0.0, 0.0, 0.0), *map(tuple, head(8))]
    guard = qc.location_guard(chanlocs_of(points))
    assert guard.n_located == 9
    assert guard.usable is True


def test_the_import_eegprep_gives_for_the_located_test_has_the_answers_the_guard_relies_on():
    assert qc.located({"X": 1.0, "Y": 2.0, "Z": 3.0}) is True
    assert qc.located({"X": None, "Y": 2.0, "Z": 3.0}) is False
    assert qc.located({"X": np.nan, "Y": 2.0, "Z": 3.0}) is False
    assert qc.located({"X": np.array([]), "Y": 2.0, "Z": 3.0}) is False
    assert qc.located({}) is False


def test_the_zapline_plus_defaults_the_floor_records_come_from_where_it_reads_them():
    """The floor records Zapline-plus's option defaults from the signature of ``run_zapline_plus``, in
    a module of eegprep's plugin that is not in its exports (``nemar_floor/steps.py``; docs/upstream.md):
    pinned here with the other private import, so an eegprep that moves the function or changes a
    default fails by name, before a recorded parameter or the plan hash moves."""
    import inspect

    from eegprep.plugins.zapline_plus import clean_data_with_zapline_plus as module
    from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import run_zapline_plus

    assert module.__name__ == "eegprep.plugins.zapline_plus.clean_data_with_zapline_plus"
    assert run_zapline_plus.__module__ == module.__name__
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(run_zapline_plus).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    assert defaults == {
        "noisefreqs": None,
        "fixedNremove": 1,
        "minfreq": 17.0,
        "maxfreq": 99.0,
        "detectionWinsize": 6.0,
        "coarseFreqDetectPowerDiff": 4.0,
        "coarseFreqDetectLowerPowerDiff": 1.76091259055681,
        "searchIndividualNoise": True,
        "freqDetectMultFine": 2.0,
        "maxProportionAboveUpper": 0.005,
        "maxProportionBelowLower": 0.005,
        "adaptiveNremove": True,
        "noiseCompDetectSigma": 3.0,
        "adaptiveSigma": True,
        "minsigma": 2.5,
        "maxsigma": 5.0,
        "chunkLength": 0,
        "winSizeCompleteSpectrum": 300,
        "detailedFreqBoundsUpper": (-0.05, 0.05),
        "detailedFreqBoundsLower": (-0.4, 0.1),
        "nkeep": 0,
        "segmentLength": 1.0,
        "minChunkLength": 30.0,
        "prominenceQuantile": 0.95,
        "saveSpectra": False,
        # an EEGPrep extension (sccn/eegprep#1061): one more pass where a line is left above it
        "extra_pass_db": None,
    }


# ---- the assembled body -----------------------------------------------------------------------


def assembled(**overrides):
    srate = 200
    arguments = {
        "work": eeg_like(noise(3, 30, srate), srate),
        "n_input": 5,
        "signal_names": ["a", "b", "c", "d"],
        "kept_after_flatline": np.array([True, True, True, False]),
        "kept_final": np.array([True, True, False, False]),
        "noise_only": np.array([False, False, False, False]),
        "not_assessed": np.array([False, False, False, False]),
        "bad_channels_assessed": True,
        "sample_mask": np.array([True, False, True, True]),
        "robust": np.array([1.23456, 2.0, 3.0]),
        "robust_names": ["a", "b", "c"],
        "line_before": {60: None, 50: 1.23456},
        "line_after": {50: 1.0, 60: None},
        "removed_hz": [60, 50],
        "line": {
            "mainsHz": 50,
            "mainsBasis": "line",
            "status": "reduced",
            "peakDbBefore": 12.5,
            "peakDbAfter": 5.25,
            "roundsKept": 2,
            "roundsFitted": 2,  # not a metric: the block holds more than the metrics read
        },
        "unit": "uV",
        "duration_s": 30.0,
        "srate_hz": 200.0,
    }
    arguments.update(overrides)
    return qc.floor_metrics(**arguments)


def test_the_floor_metrics_are_the_counts_the_line_noise_and_the_rounded_measurements():
    metrics = assembled()
    assert metrics["channels"]["nGood"] == 2
    assert metrics["channels"]["nInput"] == 5
    assert metrics["samples"]["percentGood"] == 75.0
    assert metrics["lineNoise"] == {
        "beforeDb": {"50": 1.235, "60": None},
        "afterDb": {"50": 1.0, "60": None},
        "removedHz": [50, 60],
        "mainsHz": 50,
        "mainsBasis": "line",
        "status": "reduced",
        "peakDbBefore": 12.5,
        "peakDbAfter": 5.25,
        "roundsKept": 2,
    }
    assert metrics["robustAmplitude"] == {
        "unit": "uV",
        "names": ["a", "b", "c"],
        "values": [1.2346, 2.0, 3.0],
    }
    assert metrics["spectrum"]["frequenciesHz"] == list(range(1, 71))
    assert metrics["spectrum"]["unit"] == "dB of power spectral density, uV^2/Hz"
    assert (metrics["durationS"], metrics["samplingRateHz"]) == (30.0, 200.0)


def test_the_amplitude_and_the_spectrum_state_the_unit_the_input_states():
    """In place of "as loaded": the unit is the one handed in, which the floor reads from the input
    (the loaders' microvolts, or what a store of the serving copy states)."""
    metrics = assembled(unit="mV")
    assert metrics["robustAmplitude"]["unit"] == "mV"
    assert metrics["spectrum"]["unit"] == "dB of power spectral density, mV^2/Hz"
    assert "as loaded" not in json.dumps(metrics)


def test_a_skipped_line_noise_step_states_its_word_and_no_peak():
    skipped = {
        "mainsHz": None,
        "mainsBasis": "undetermined",
        "status": "mains_undetermined",
        "peakDbBefore": None,
        "peakDbAfter": None,
        "roundsKept": 0,
    }
    line = assembled(line=skipped, removed_hz=[])["lineNoise"]
    assert (line["status"], line["mainsHz"], line["peakDbAfter"]) == (
        "mains_undetermined",
        None,
        None,
    )


def test_a_skipped_window_step_leaves_the_samples_null_and_never_a_hundred_percent():
    metrics = assembled(sample_mask=None)
    assert metrics["samples"] is None


def test_the_qc_name_the_records_use_is_the_function_in_the_common_layer():
    import nemar_process.qc

    assert nemar_process.qc.floor_metrics is qc.floor_metrics


# ---- the statistics of the mains line ------------------------------------------------------------


def flat_spectrum(step=0.25):
    freqs = np.arange(40.0, 60.0 + step / 2, step)
    return np.zeros(freqs.size), freqs


def test_the_peak_statistic_is_the_largest_value_near_the_mains_over_its_two_side_bands():
    spectrum, freqs = flat_spectrum()
    spectrum[freqs == 50.25] = 10.0
    spectrum[(freqs >= 47.25) & (freqs <= 49.25)] = 2.0  # 1 to 3 Hz below the peak
    peak_hz, peak_db, dip_db = qc.mains_statistics(spectrum, freqs, 50)
    assert peak_hz == 50.25
    assert peak_db == pytest.approx(10.0 - 1.0)  # the side bands hold 2 below and 0 above: mean 1
    # the dip reads the median within 0.25 Hz of the mains (0, 0 and the peak) over 1.5 to 3 Hz away
    side = spectrum[((freqs >= 47.0) & (freqs <= 48.5)) | ((freqs >= 51.5) & (freqs <= 53.0))]
    assert dip_db == pytest.approx(0.0 - side.mean())
    assert side.mean() > 0.5


def test_the_peak_is_looked_for_within_half_a_hertz_and_the_first_of_equals_wins():
    spectrum, freqs = flat_spectrum()
    spectrum[freqs == 50.75] = 30.0  # outside the half hertz: not the peak
    spectrum[freqs == 49.5] = 5.0
    spectrum[freqs == 50.5] = 5.0
    peak_hz, peak_db, _dip_db = qc.mains_statistics(spectrum, freqs, 50)
    assert peak_hz == 49.5
    # its side bands, 1 to 3 Hz away, are 18 bins that hold the other two values
    assert peak_db == pytest.approx(5.0 - (5.0 + 30.0) / 18)


def test_a_source_notch_is_a_dip_far_under_its_side_bands_and_no_peak():
    spectrum, freqs = flat_spectrum()
    spectrum[np.abs(freqs - 50.0) <= 1.0] = -20.0
    _peak_hz, peak_db, dip_db = qc.mains_statistics(spectrum, freqs, 50)
    assert dip_db == pytest.approx(-20.0)
    assert peak_db is not None
    assert peak_db < 0.0


def test_a_statistic_that_is_not_finite_has_no_value():
    spectrum, freqs = flat_spectrum()
    spectrum[freqs == 52.0] = -np.inf  # a bin of no power in a side band
    _peak_hz, peak_db, dip_db = qc.mains_statistics(spectrum, freqs, 50)
    assert (peak_db, dip_db) == (None, None)


def test_a_dip_band_that_holds_no_bin_gives_neither_statistic():
    """8.1 s at 250 Hz: the mains spectrum's window is 253 samples, padded to 256, a grid of 0.977 Hz
    whose bins nearest 60 Hz (59.57 and 60.55) are both more than 0.25 Hz from it. The dip band holds
    nothing, so the dip has no value, and then neither statistic has one. The floor's line-noise step
    on that copy assesses nothing, and its block says why: ``no_bin_in_band``, not a bin of no power."""
    from nemar_process.common import plan as plans
    from nemar_process.nemar_floor import pipeline, steps
    from nemar_process.nemar_floor.mains import Mains

    data = noise(4, 8.1, 250)
    spectrum, freqs = qc.mains_spectrum(data, 250.0)
    assert not (np.abs(freqs - 60.0) <= qc.DIP_SEARCH_HZ).any()
    peak_hz, peak_db, dip_db = qc.mains_statistics(spectrum, freqs, 60)
    assert (peak_db, dip_db) == (None, None)
    assert qc.mains_band_empty(freqs, 60, peak_hz)

    recipe = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    work = {"data": data, "srate": 250.0, "pnts": data.shape[1], "nbchan": data.shape[0]}
    before = qc.line_noise_excess(work)
    assert before[60] is not None  # the step is not skipped before it examines the copy
    done = pipeline.line_noise(recipe, work, Mains(60, "line"), before, data.shape[1] / 250.0)
    assert (done.line["status"], done.line["detail"]) == (
        "frequency_not_measurable",
        "no_bin_in_band",
    )
    assert done.work["data"] is data
    assert done.stored is None


def test_the_mains_spectrum_is_the_engines_own_over_an_eighth_of_the_recording():
    from eegprep.plugins.zapline_plus._zapline import pwelch

    data = noise(4, 300, 250)
    spectrum, freqs = qc.mains_spectrum(data, 250.0)
    # 300 s: windows of 37.5 s, 9,375 samples, which the engine pads to 16,384
    power, expected = pwelch(np.ascontiguousarray(data.T), 9375, 250.0)
    assert np.array_equal(freqs, expected)
    assert freqs.size == 8193
    assert np.array_equal(spectrum, (10.0 * np.log10(power)).mean(axis=1))
    # under 8 s the window is 1 s, and over 40 minutes it stays 300 s
    assert qc.mains_spectrum(noise(2, 6, 250), 250.0)[1].size == 129
    assert qc.MAINS_WINDOW_S == (1.0, 300.0)


def test_the_removed_share_is_signed_and_reads_its_band_alone():
    freqs = np.arange(0.0, 60.0, 0.25)
    before = np.zeros(freqs.size)
    after = before.copy()
    after[(freqs >= 8) & (freqs <= 13)] = -3.0103  # half the power in alpha
    after[(freqs >= 20) & (freqs <= 30)] = 3.0103  # twice the power in beta
    assert qc.removed_share(freqs, before, after, 8.0, 13.0) == pytest.approx(0.5, abs=1e-4)
    assert qc.removed_share(freqs, before, after, 20.0, 30.0) == pytest.approx(-1.0, abs=1e-4)
    assert qc.removed_share(freqs, before, after, 39.0, 49.0) == 0.0
    assert qc.removed_share(freqs, before, after, 70.0, 80.0) is None  # no bin in the band


def test_the_collateral_is_the_welch_estimate_of_the_average_referenced_copies():
    from scipy import signal

    rate = 250.0
    before = noise(6, 60, rate)
    t = np.arange(before.shape[1]) / rate
    gains = np.arange(1.0, 7.0)[:, None]
    after = before - 0.3 * gains * np.sin(2 * np.pi * 10.0 * t)
    found = qc.collateral(before, after, rate, 50)

    def spectrum(data):
        referenced = data - data.mean(axis=0, keepdims=True)
        freqs, power = signal.welch(
            referenced, fs=rate, window="hann", nperseg=1000, noverlap=500, detrend=False, axis=1
        )
        return freqs, (10.0 * np.log10(power)).mean(axis=0)

    freqs, one = spectrum(before)
    _, two = spectrum(after)
    band = (freqs >= 8.0) & (freqs <= 13.0)
    assert found["alpha"] == round(1.0 - 10.0 ** ((two[band].mean() - one[band].mean()) / 10.0), 6)
    assert set(found) == {"below", "alpha", "beta"}
    assert found["alpha"] != 0.0
    assert found["beta"] is not None
    assert abs(found["beta"]) < 1e-6  # nothing was changed in beta


@pytest.mark.parametrize("channels", [1, 8, 9, 19, 64])
def test_the_reference_spectrum_in_channel_blocks_is_the_whole_arrays_to_the_bit(channels):
    """The spectrum is taken a few channels at a time to bound its memory, and its value is still the
    whole array's, bit for bit, across block boundaries (the order of the sum is kept)."""
    from scipy import signal

    rate = 250.0
    data = 10.0 * noise(channels, 30, rate, seed=channels)
    referenced = data - data.mean(axis=0, keepdims=True)
    freqs, power = signal.welch(
        referenced, fs=rate, window="hann", nperseg=1000, noverlap=500, detrend=False, axis=1
    )
    spectrum, found = qc.reference_spectrum(data, rate)
    assert np.array_equal(found, freqs)
    assert np.array_equal(spectrum, (10.0 * np.log10(power)).mean(axis=0))
    assert qc.COLLATERAL_CHANNEL_BLOCK < 19
