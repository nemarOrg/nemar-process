"""A stretch that is flat in every channel is a property of the recording, not of a channel.

Real EEGLAB sets written by eegprep (``write_set``), loaded by the floor's loader and run through the
whole floor and, once, through the command: nothing of the recipe is replaced.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from nemar_process.common import determinism, io, table
from nemar_process.common.errors import RecordingError
from nemar_process.nemar_floor import decisions, outputs, pipeline, process, replay, steps
from nemar_process.nemar_floor.recipe import BIDS_RECIPE
from recipe_support import TEST_LOAD_BOUND, correlated_channels, make_context, step_of, write_set

RATE = 250.0
SECONDS = 70
SET = "sub-01/eeg/sub-01_task-pause_eeg.set"
TAIL = int(8 * RATE)


def normal(seed=21, seconds=SECONDS):
    return 10.0 * correlated_channels(np.random.default_rng(seed), 8, int(RATE * seconds))


def with_flat_tail(data, samples=TAIL):
    """The recording with its last ``samples`` held at the value before them, on every channel: an
    amplifier that stopped, or a pause every channel shares."""
    data = data.copy()
    data[:, -samples:] = data[:, [-samples - 1]]
    return data


def loaded_set(root, data):
    write_set(root / SET, data, srate=RATE)
    (recording,) = io.discover(root)
    return recording, io.load(recording, max_channel_samples=TEST_LOAD_BOUND)


def floored(root, data):
    _recording, loaded = loaded_set(root, data)
    with determinism.pinned_threads():
        return process(loaded)


def test_flatline_a_constant_tail_on_every_channel_is_one_flagged_segment(tmp_path):
    data = with_flat_tail(normal())
    result = floored(tmp_path, data)
    samples = data.shape[1]
    # the held value starts one sample before the tail: 8 s and one sample are constant
    assert result.flat_stretches == [(samples - TAIL - 1, samples)]
    quality = step_of(result.plan, "flatline").quality
    assert (quality["nRemoved"], quality["removedChannels"]) == (0, [])
    assert quality["nFlatAllChannels"] == 1
    assert quality["flatAllChannelsS"] == pytest.approx(8.0, abs=1 / RATE)
    assert result.kept_after_flatline.all()
    assert result.work["data"].shape[1] == samples  # the samples stay: the floor cuts nothing
    rows = outputs.flat_rows(result)
    assert rows == [[samples - TAIL - 1, samples, "flat_segment", "flat_all_channels"]]
    texts = outputs.segment_texts(result)
    assert texts is not None
    seconds, mask = texts
    assert "\tflat_segment\tflat_all_channels\n" in mask
    flat_lines = [line for line in seconds.splitlines() if line.endswith("flat_all_channels")]
    assert len(flat_lines) == 1
    onset, duration = (float(cell) for cell in flat_lines[0].split("\t")[:2])
    assert duration == pytest.approx(8.0, abs=1 / RATE)
    assert onset + duration == pytest.approx(SECONDS)
    # the stretch is not a good sample, whatever the window step says of it
    good = pipeline.good_samples(result.sample_mask, result.flat_stretches)
    assert good is not None
    assert not good[samples - TAIL :].any()
    assert result.metrics["samples"]["nGood"] == int(good.sum())


def test_flatline_one_more_channel_flat_elsewhere_loses_that_channel_only(tmp_path):
    data = with_flat_tail(normal())
    start = int(20 * RATE)
    data[3, start : start + int(6 * RATE)] = data[3, start]  # 6 s, in the fourth channel alone
    result = floored(tmp_path, data)
    quality = step_of(result.plan, "flatline").quality
    assert quality["removedChannels"] == ["Ch4"]
    assert quality["nFlatAllChannels"] == 1
    assert list(~result.kept_after_flatline) == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert len(result.flat_stretches) == 1
    assert result.work["data"].shape[1] == data.shape[1]


def test_flatline_the_shared_tail_alone_does_not_cost_a_channel_its_own_flat_stretch_does(tmp_path):
    """Without the rule every channel has a flat portion of 8 s and eegprep removes none."""
    from eegprep import clean_flatlines

    _recording, loaded = loaded_set(tmp_path, with_flat_tail(normal()))
    _eeg, found = clean_flatlines(loaded.eeg, **steps.FLATLINE_CALL, return_diagnostics=True)
    assert found["detected_channels"].all()
    assert found["removal_suppressed"] is not None


def test_flatline_a_recording_constant_on_every_channel_throughout_fails(tmp_path):
    data = np.tile(np.arange(1.0, 9.0)[:, None], (1, int(RATE * SECONDS)))
    with pytest.raises(RecordingError) as raised:
        floored(tmp_path, data)
    error = raised.value
    assert (error.code, error.step) == ("all_channels_flat", "flatline")
    assert error.detail == "seconds_outside_flat_0"  # no sample lies outside the stretch


def test_flatline_every_channel_flat_outside_the_shared_stretch_still_fails(tmp_path):
    """Each channel is also flat for 6 s of its own, at its own time: nothing is left to keep."""
    data = with_flat_tail(normal())
    for channel in range(8):
        start = int((2 + 7 * channel) * RATE)
        data[channel, start : start + int(6 * RATE)] = data[channel, start]
    with pytest.raises(RecordingError) as raised:
        floored(tmp_path, data)
    error = raised.value
    assert (error.code, error.step) == ("all_channels_flat", "flatline")
    assert error.detail == "seconds_outside_flat_61"  # 70 s less the 8 s and one sample


def test_flatline_a_shared_stretch_under_a_second_is_not_one():
    data = normal(seconds=10)
    data[:, 500:740] = data[:, [500]]  # 240 samples, 0.96 s
    assert pipeline.flat_stretches(data, RATE) == []
    data[:, 500:750] = data[:, [500]]  # 250 samples, 1 s
    assert pipeline.flat_stretches(data, RATE) == [(500, 750)]
    data[0, 600] += 1e-3  # one channel moves: two runs, 100 and 149 samples, each under a second
    assert pipeline.flat_stretches(data, RATE) == []


def test_flatline_the_stretches_are_found_across_the_comparison_blocks(monkeypatch):
    data = normal(seconds=20)
    data[:, 900:2300] = data[:, [900]]
    whole = pipeline.flat_stretches(data, RATE)
    monkeypatch.setattr(pipeline, "FLAT_COMPARE_BLOCK", 1000)
    assert pipeline.flat_stretches(data, RATE) == whole == [(900, 2300)]


def test_flatline_the_product_carries_the_segment_and_a_replay_finds_it_again(tmp_path):
    recording, loaded = loaded_set(tmp_path / "dataset", with_flat_tail(normal()))
    directory = tmp_path / "product"
    with determinism.pinned_threads():
        inputs = loaded.inputs
        result = process(loaded)
        product = outputs.write_product(recording, make_context(), directory, result, inputs)
        document = decisions.from_product(directory, product.record_path, product.row)
        again = replay.replay(
            io.load(recording, max_channel_samples=TEST_LOAD_BOUND),
            decisions.loads(decisions.text(document).encode()),
        )
    assert decisions.flat_segments(document["steps"]) == [list(result.flat_stretches[0])]
    assert again.flat_stretches == result.flat_stretches
    assert outputs.segment_texts(again) == outputs.segment_texts(result)
    assert np.array_equal(again.work["data"], result.work["data"])
    mask = (
        directory / product.record_path.replace("signalJourney.json", "samplemask.tsv")
    ).read_text()
    assert mask.count("flat_all_channels") == 1
    # a document whose stretch was moved no longer renders the file the record names
    moved = json.loads(decisions.text(document))
    flat = next(step for step in moved["steps"] if step["step_id"] == "flatline")
    flat["quality"]["flatAllChannels"][0][0] += 1
    with pytest.raises(decisions.DecisionsError, match="content_digest"):
        decisions.verify(moved)


def test_flatline_a_short_recording_with_a_shared_stretch_writes_the_segment_tables(tmp_path):
    """Under 60 s the window step is skipped: the tables hold the stretch alone, and are the
    flatline step's."""
    recording, loaded = loaded_set(tmp_path / "dataset", with_flat_tail(normal(seconds=30)))
    directory = tmp_path / "product"
    with determinism.pinned_threads():
        inputs = loaded.inputs
        result = process(loaded)
        product = outputs.write_product(recording, make_context(), directory, result, inputs)
        document = decisions.from_product(directory, product.record_path, product.row)
    assert result.sample_mask is None
    assert result.metrics["samples"] is None
    assert outputs.segment_tables_written(result)
    assert document["bad_windows"] is None
    owners = {
        target["location"].rsplit("_", 1)[-1]: step["stepId"]
        for step in product.record["processingSteps"]
        for target in step["outputTargets"]
        if target.get("location", "").endswith(("badsegments.tsv", "samplemask.tsv"))
    }
    assert owners == {"badsegments.tsv": "flatline", "samplemask.tsv": "flatline"}
    assert product.row["n_bad_segments"] is None


def test_flatline_the_command_succeeds_on_a_recording_every_channel_pauses_in(cli, tmp_path):
    write_set(tmp_path / "ds" / SET, with_flat_tail(normal()), srate=RATE)
    out = tmp_path / "out"
    code, _out, _err = cli("run", "nemar-floor", "--dataset-dir", tmp_path / "ds", "--out", out)
    assert code == 0
    (row,) = table.read_rows(out / "desc-nemarfloor_recordings.tsv", BIDS_RECIPE.columns)
    assert (row["status"], row["n_bad_channels"]) == ("succeeded", 0)
    segments = (
        out / "sub-01" / "eeg" / "sub-01_task-pause_desc-nemarfloor_badsegments.tsv"
    ).read_text()
    flat = [line.split("\t") for line in segments.splitlines() if "flat_all_channels" in line]
    assert len(flat) == 1
    assert float(flat[0][1]) == pytest.approx(8.0, abs=1 / RATE)
