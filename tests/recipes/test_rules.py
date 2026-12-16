"""Each rule of the floor flips exactly at its constant, and a test says where.

A boundary is one sample, one channel, one hertz or a fraction of a decibel from the other side, so
each case below is a pair of recordings on the two sides of it. A recording that is far from the
line proves only that the rule exists; one next to it proves the comparison (`<` or `<=`) and the
constant. The recordings are real EEGLAB sets written by eegprep, of channels that share a source,
which is what scalp channels look like to a criterion that compares channels with each other.
"""

from __future__ import annotations

import numpy as np
import pytest
from nemar_process.common import io, qc
from nemar_process.nemar_floor import linenoise, pipeline, process, steps
from nemar_process.nemar_floor.mains import Mains
from recipe_support import (
    TEST_LOAD_BOUND,
    correlated_channels,
    sphere_positions,
    step_of,
    write_set,
)

RATE = 250.0
MINUTE = 15_000  # 60 s at 250 Hz, written out so that it does not move with the constant it tests


def floor_of(tmp_path, data, rate=RATE, mains=None, **options):
    write_set(tmp_path / "sub-01" / "eeg" / "sub-01_task-x_eeg.set", data, srate=rate, **options)
    (recording,) = io.discover(tmp_path)
    return process(io.load(recording, max_channel_samples=TEST_LOAD_BOUND), mains)


def reasons(result, step_id):
    return {s["reason"] for s in result.plan.skipped if s["step_id"] == step_id}


def test_the_rule_constants_are_the_ones_the_tests_below_are_built_around():
    """If a constant moves, the recordings must move with it: fail here, by name, first."""
    assert steps.SHORT_RECORDING_S == 60.0
    assert steps.FEW_CHANNELS == 4
    assert steps.MIN_NOLOCS_SRATE_HZ == 110.0
    assert steps.NOISE_CRITERION_SRATE_HZ == 100.0
    assert steps.ZAPLINE_MIN_DURATION_S == 8.0
    assert qc.LINE_FREQUENCIES == (50, 60)
    assert qc.MIN_LOCATED_CHANNELS == 4


# ---- short-recording: a duration under 60 s -----------------------------------------------------


@pytest.mark.parametrize(
    ("samples", "short"),
    [
        pytest.param(MINUTE - 1, True, id="59.996 s, one sample under"),
        pytest.param(MINUTE, False, id="60.000 s, exactly the minimum"),
    ],
)
def test_the_bad_channel_and_window_steps_need_a_recording_of_a_minute(tmp_path, samples, short):
    result = floor_of(tmp_path, correlated_channels(np.random.default_rng(52), 6, samples))
    assert result.duration_s == samples / RATE
    expected = {"too_short"} if short else set()
    assert reasons(result, "bad_channels") == expected
    assert reasons(result, "bad_windows") == expected
    assert ("short-recording" in result.plan.rules) is short
    assert result.plan.has_step("bad_channels") is not short
    assert result.plan.has_step("bad_windows") is not short


# ---- few-channels: fewer than 4 channels reach the step -----------------------------------------


@pytest.mark.parametrize(
    ("channels", "flat", "few"),
    [
        pytest.param(3, (), True, id="3 channels"),
        pytest.param(4, (), False, id="4 channels, the minimum"),
        pytest.param(4, (3,), True, id="4 channels, one flat: 3 reach the step"),
        pytest.param(5, (4,), False, id="5 channels, one flat: 4 reach the step"),
    ],
)
def test_the_bad_channel_step_needs_four_channels_after_the_flatline_step(
    tmp_path, channels, flat, few
):
    data = correlated_channels(np.random.default_rng(53), channels, MINUTE + 250 * 10)
    for index in flat:
        data[index, :] = 5.0
    result = floor_of(tmp_path, data)
    assert reasons(result, "bad_channels") == ({"few_channels"} if few else set())
    assert ("few-channels" in result.plan.rules) is few
    assert result.plan.has_step("bad_channels") is not few
    assert result.plan.has_step("bad_windows")  # the window step does not need the channels
    assert step_of(result.plan, "flatline").quality["nRemoved"] == len(flat)


# ---- the sampling rate the no-locations criterion needs: above 110 Hz --------------------------


@pytest.mark.parametrize(
    ("rate", "runs"),
    [
        pytest.param(110.0, False, id="110 Hz, which clean_channels_nolocs refuses"),
        pytest.param(111.0, True, id="111 Hz, the first it accepts"),
    ],
)
def test_the_no_locations_criterion_needs_a_rate_above_110_hertz(tmp_path, rate, runs):
    data = correlated_channels(np.random.default_rng(51), 6, int(rate * 70))
    result = floor_of(tmp_path, data, rate)
    if runs:
        assert reasons(result, "bad_channels") == set()
        assert result.bad_channels_branch == "nolocs"
    else:
        assert reasons(result, "bad_channels") == {"sampling_rate_too_low"}
        assert result.bad_channels_branch is None
    assert result.plan.has_step("bad_windows")


# ---- the noise criterion of clean_channels: above 100 Hz ---------------------------------------


def noisy_channel_without_coordinates(tmp_path, rate, tone_hz):
    """Ten channels, eight with positions; the last, which has none, carries a strong tone that is
    outside the band the noise criterion keeps (it can only be found by that criterion)."""
    samples = int(rate * 70)
    data = correlated_channels(np.random.default_rng(54), 10, samples)
    data[9] += 30.0 * np.sin(2 * np.pi * tone_hz * np.arange(samples) / rate)
    names = ["Ch{}".format(i + 1) for i in range(10)]
    return floor_of(tmp_path, data, rate, labels=names, locations=sphere_positions(names[:8])).plan


def test_clean_channels_judges_noise_at_101_hertz_and_not_at_100(tmp_path):
    """Fixes `NOISE_CRITERION_SRATE_HZ` against eegprep itself, on both sides of it."""
    above = noisy_channel_without_coordinates(tmp_path / "above", 101.0, 50.25)
    quality = step_of(above, "bad_channels").quality
    assert quality["noiseCriterionApplied"] is True
    assert quality["removedChannels"] == ["Ch10"]

    at = noisy_channel_without_coordinates(tmp_path / "at", 100.0, 40.0)
    quality = step_of(at, "bad_channels").quality
    assert quality["noiseCriterionApplied"] is False
    assert quality["removedChannels"] == []
    assert quality["notAssessedChannels"] == ["Ch9", "Ch10"]


# ---- the line-noise step: Zapline-plus needs 8 s and a measurable line frequency ----------------


def line_noise_floor(tmp_path, samples, rate=RATE):
    time = np.arange(samples) / rate
    data = correlated_channels(np.random.default_rng(50), 8, samples)
    return floor_of(
        tmp_path, data + 2.0 * np.sin(2 * np.pi * 50.0 * time), rate=rate, mains=Mains(50, "line")
    )


@pytest.mark.parametrize(
    ("samples", "short"),
    [
        pytest.param(int(8 * RATE) - 1, True, id="7.996 s, one sample under"),
        pytest.param(int(8 * RATE), False, id="8.000 s, exactly the minimum"),
    ],
)
def test_zapline_plus_needs_eight_seconds(tmp_path, samples, short):
    """Under 8 s Zapline-plus has no whole-recording spectrum (it refuses the recording): the step is
    skipped and the 50 Hz line stays; from 8 s it runs and removes it.

    At 8 s the whole-recording spectrum has windows of 1 s, so its grid is about 1 Hz and the peak is
    located at 49.8 Hz for a line at 50 Hz, outside the 0.05 Hz within which Zapline-plus looks for a
    chunk's peak: the frequency given to the engine is located on one window as long as the copy
    (``linenoise.given_frequency``), within 0.05 Hz of the line."""
    result = line_noise_floor(tmp_path, samples)
    assert result.duration_s == samples / RATE
    assert result.plan.has_step("line_noise") is not short
    assert reasons(result, "line_noise") == ({"too_short"} if short else set())
    assert result.line_before[50] > 10.0
    if short:
        assert result.filters["lineNoise"]["zapline"] is None
        assert result.line_after == result.line_before
    else:
        quality = step_of(result.plan, "line_noise").quality
        assert abs(quality["peakHz"] - 50.0) <= 0.5
        assert quality["class"] == "line_present"
        assert (quality["status"], quality["roundsFitted"], quality["roundsKept"]) == (
            "cleaned",
            1,
            1,
        )
        (only,) = quality["rounds"]
        assert abs(only["frequencyHz"] - 50.0) <= 0.05
        assert abs(quality["peakHz"] - 50.0) > 0.05  # the coarse grid missed it
        assert (only["nChunks"], only["nChunksWithPeak"], only["kept"]) == (1, 1, True)
        assert result.line_after[50] < result.line_before[50] - 10.0


@pytest.mark.parametrize(
    ("rate", "measurable"),
    [
        pytest.param(111.0, False, id="111 Hz, the 50 Hz neighborhood passes Nyquist"),
        pytest.param(112.0, True, id="112 Hz, it fits"),
    ],
)
def test_zapline_plus_needs_a_measurable_line_frequency(tmp_path, rate, measurable):
    """The step runs when the floor can measure the excess at the mains: at 111 Hz the tenth neighbor
    of 50 Hz is past the last bin and it is not measurable; at 112 Hz it is."""
    result = line_noise_floor(tmp_path, int(rate * 70), rate=rate)
    assert (result.line_before[50] is not None) is measurable
    assert result.line_before[60] is None
    assert result.plan.has_step("line_noise") is measurable
    expected = set() if measurable else {"frequency_not_measurable"}
    assert reasons(result, "line_noise") == expected


# ---- the line-noise step's own rules: each flips exactly at its constant ------------------------


def test_a_line_stands_from_four_decibels_and_a_source_notch_from_six_under():
    def examined(peak_db, dip_db):
        return linenoise.Examined(50.0, peak_db, dip_db).line_class

    assert examined(4.0, 0.0) == "line_present"
    assert examined(3.999999, 0.0) == "no_line"
    assert examined(3.999999, -6.0) == "source_notched"
    assert examined(3.999999, -5.999999) == "no_line"
    assert examined(4.0, -30.0) == "line_present"  # a peak is read before a dip
    assert examined(None, None) == "no_line"  # a statistic without a value shows nothing
    assert (steps.LINE_PRESENT_DB, steps.SOURCE_NOTCHED_DB) == (4.0, -6.0)


def test_a_round_is_kept_from_one_decibel_lower():
    assert linenoise._lowered(12.0, 11.0)
    assert not linenoise._lowered(12.0, 11.000001)
    assert not linenoise._lowered(12.0, 13.0)  # a round that raised the peak
    assert not linenoise._lowered(12.0, None)
    assert steps.ROUND_GAIN_DB == 1.0


def test_a_kept_round_is_cleaned_up_to_three_decibels_left_and_reduced_above():
    examined = linenoise.Examined(50.0, 20.0, 0.0)
    stored = {"stages": [{}]}
    one = ({"round": 1, "kept": True},)
    two = (*one, {"round": 2, "kept": False})
    assert pipeline.status_of(examined, linenoise.Fitted(one, stored), 3.0) == "cleaned"
    assert pipeline.status_of(examined, linenoise.Fitted(one, stored), 3.000001) == "reduced"
    assert pipeline.status_of(examined, linenoise.Fitted(two, stored), None) == "reduced"
    undone = ({"round": 1, "kept": False},)
    assert pipeline.status_of(examined, linenoise.Fitted(undone, None), 0.0) == "not_reduced"
    assert pipeline.status_of(examined, None, 0.0) == "line_present"
    assert pipeline.status_of(linenoise.Examined(50.0, 1.0, -9.0), None, 0.0) == "source_notched"
    assert pipeline.status_of(linenoise.Examined(50.0, 1.0, 0.0), None, 0.0) == "no_line"
    assert steps.SECOND_ROUND_DB == 3.0


@pytest.mark.parametrize(
    ("channels", "status"),
    [
        pytest.param(2, "too_few_channels", id="2 channels, a cap of no component"),
        pytest.param(3, "cleaned", id="3 channels, a cap of one"),
    ],
)
def test_the_line_noise_step_needs_a_cap_of_one_component(tmp_path, channels, status):
    samples = int(RATE * 30)
    time = np.arange(samples) / RATE
    data = correlated_channels(np.random.default_rng(51), channels, samples)
    gains = np.arange(1, channels + 1)[:, None]
    result = floor_of(
        tmp_path, data + 2.0 * gains * np.sin(2 * np.pi * 50.0 * time), mains=Mains(50, "line")
    )
    assert result.line["status"] == status
    assert reasons(result, "line_noise") == ({status} if channels == 2 else set())
    assert (result.filters["lineNoise"]["zapline"] is None) is (channels == 2)
