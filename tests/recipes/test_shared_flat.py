"""A flat stretch most channels share is a bad segment, not a reason to reject the channels (#221).

The thresholds are held on arrays (``pipeline.shared_flat``), and what the floor does of them on real
EEGLAB sets written by eegprep (``write_set``), loaded by the floor's loader and run through the whole
floor, its product, its decisions, their replay and, once, the command. Nothing is replaced.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from floor_replay_support import resigned
from nemar_process.common import determinism, io, table
from nemar_process.common.errors import RecordingError
from nemar_process.nemar_floor import decisions, outputs, pipeline, process, replay, steps
from nemar_process.nemar_floor.recipe import BIDS_RECIPE
from nemar_process.nemar_ica import pipeline as ica
from recipe_support import TEST_LOAD_BOUND, correlated_channels, make_context, step_of, write_set

RATE = 250.0
SECONDS = 70
CHANNELS = 16
SET = "sub-01/eeg/sub-01_task-dropout_eeg.set"
LIVE = 7  # the one channel that never drops out
PRODUCT = "sub-01/eeg/sub-01_task-dropout_desc-nemarfloor_"


def at(seconds):
    return round(seconds * RATE)


def normal(seed=21, seconds=SECONDS, channels=CHANNELS):
    return 10.0 * correlated_channels(np.random.default_rng(seed), channels, at(seconds))


def hold(data, channel, start, stop):
    """The channel constant over the samples ``[start, stop)``."""
    data[channel, start:stop] = data[channel, start]


def staggered(first, last=None, seconds=SECONDS):
    """A dropout in all channels but ``LIVE``, each starting 0.3 s after the one before it from
    ``first`` seconds, to the end of the recording or, staggered likewise, from ``last`` seconds."""
    data = normal(seconds=seconds)
    dropped = [channel for channel in range(CHANNELS) if channel != LIVE]
    for order, channel in enumerate(dropped):
        stop = data.shape[1] if last is None else at(last + 0.3 * order)
        hold(data, channel, at(first + 0.3 * order), stop)
    return data


def loaded_set(root, data):
    write_set(root / SET, data, srate=RATE)
    (recording,) = io.discover(root)
    return recording, io.load(recording, max_channel_samples=TEST_LOAD_BOUND)


def floored(root, data, **options):
    _recording, loaded = loaded_set(root, data)
    with determinism.pinned_threads():
        return process(loaded, **options)


def names(*channels):
    return ["Ch{}".format(channel + 1) for channel in channels]


# ---- the thresholds, on arrays ------------------------------------------------------------------


def found(data, stretches=()):
    dead, shared = pipeline.shared_flat(data, RATE, list(stretches))
    return list(np.flatnonzero(dead)), shared


@pytest.mark.parametrize(("samples", "flagged"), [(249, False), (250, True), (251, True)])
def test_shared_stretch_lasts_at_least_a_second(samples, flagged):
    data = normal(seconds=20)
    for channel in range(12):
        hold(data, channel, 1000, 1000 + samples)
    assert found(data) == ([], [(1000, 1000 + samples, 12)] if flagged else [])


@pytest.mark.parametrize(
    ("channels", "flat", "flagged"),
    [(16, 7, False), (16, 8, True), (16, 9, True), (9, 4, False), (9, 5, True)],
)
def test_shared_stretch_takes_at_least_half_of_the_channels(channels, flat, flagged):
    data = normal(seconds=20, channels=channels)
    for channel in range(flat):
        hold(data, channel, 1000, 2000)
    assert found(data) == ([], [(1000, 2000, flat)] if flagged else [])


@pytest.mark.parametrize(("flat", "flagged"), [(1, False), (2, True)])
def test_one_channel_is_never_most_channels(flat, flagged):
    """Of two channels one is half, and its own flat stretch is still its own."""
    data = normal(seconds=20, channels=2 if flat == 1 else 3)
    for channel in range(flat):
        hold(data, channel, 1000, 2000)
    assert found(data) == ([], [(1000, 2000, 2)] if flagged else [])


@pytest.mark.parametrize(("samples", "dead"), [(2499, False), (2500, False), (2501, True)])
def test_a_channel_flat_for_more_than_half_of_the_recording_is_dead(samples, dead):
    data = normal(seconds=20)  # 5000 samples
    hold(data, 3, 0, samples)
    assert found(data) == ([3] if dead else [], [])


@pytest.mark.parametrize(("run", "dead"), [(249, False), (250, True)])
def test_a_dead_channel_is_constant_for_a_second_at_a_time(run, dead):
    """A slow signal in whole units repeats values between samples; only runs of a second count."""
    data = normal(seconds=20)
    for start in range(0, 5000, 260):
        hold(data, 3, start, start + run)
    assert found(data) == ([3] if dead else [], [])


def test_a_dead_channel_is_measured_outside_the_stretches_every_channel_shares():
    """All channels pause for 12 of 20 s: that is the recording's, and no channel is dead for it."""
    data = normal(seconds=20)
    for channel in range(CHANNELS):
        hold(data, channel, 1000, 4000)
    every = pipeline.flat_stretches(data, RATE)
    assert every == [(1000, 4000)]
    assert found(data, every) == ([], [])
    hold(data, 3, 0, 1000)  # and a channel flat for 1000 of the 2000 samples left is not either
    assert found(data, every) == ([], [])
    hold(data, 3, 4000, 4300)
    assert found(data, every) == ([3], [])


def test_dead_channels_take_no_part_in_a_shared_stretch():
    data = normal(seconds=20)
    for channel in range(8):  # half of the cap: with it, every sample would be a shared stretch
        hold(data, channel, 0, 5000)
    assert found(data) == (list(range(8)), [])
    for channel in range(8, 11):  # 3 of the 8 live channels, 11 of the 16
        hold(data, channel, 1000, 2000)
    assert found(data) == (list(range(8)), [])
    hold(data, 11, 1000, 2000)
    assert found(data) == (list(range(8)), [(1000, 2000, 4)])


# ---- what the floor does of them ----------------------------------------------------------------


def test_a_dropout_at_the_end_in_all_channels_but_one_costs_no_channel(tmp_path):
    result = floored(tmp_path, staggered(52.0))
    quality = step_of(result.plan, "flatline").quality
    assert (quality["nRemoved"], quality["removedChannels"]) == (0, [])
    assert result.kept_after_flatline.all()
    # it starts when the eighth channel drops out, 2.1 s after the first, and reaches the end
    samples = at(SECONDS)
    assert result.shared_stretches == [(at(54.1), samples, 15)]
    assert (quality["nFlatAllChannels"], quality["flatAllChannels"]) == (0, [])
    assert quality["nFlatMostChannels"] == 1
    assert quality["flatMostChannels"] == [[at(54.1), samples, 15]]
    assert quality["flatMostChannelsS"] == pytest.approx(SECONDS - 54.1)
    assert quality["nChannelsNotDead"] == CHANNELS
    assert "deadChannels" not in quality
    # a bad segment of its own reason, and no good sample
    assert outputs.flat_rows(result) == [[at(54.1), samples, "flat_segment", "flat_most_channels"]]
    good = pipeline.good_samples(result.sample_mask, result.flat_spans)
    assert good is not None
    assert not good[at(54.1) :].any()
    assert result.metrics["samples"]["nGood"] == int(good.sum())
    assert result.work["data"].shape == (int(result.kept_final.sum()), samples)
    # the bad-channel step judged every channel
    assert result.bad_channels_branch == "nolocs"
    assert result.judged_share == 1.0
    assert steps.FEW_CHANNELS_JUDGED not in result.plan.rules


def test_a_dropout_in_the_middle_costs_no_channel(tmp_path):
    result = floored(tmp_path, staggered(20.0, 30.0))
    assert result.kept_after_flatline.all()
    # from the eighth channel to drop out to the eighth from the last to come back
    assert result.shared_stretches == [(at(22.1), at(32.1), 15)]
    assert result.judged_share == 1.0


def test_a_floor_before_the_rule_rejects_the_channels_and_says_nothing(tmp_path):
    """What #221 found, and what a floor stored before 1.0.0-b8 is replayed by."""
    result = floored(tmp_path, staggered(52.0), recipe_version="1.0.0-b7")
    quality = step_of(result.plan, "flatline").quality
    assert quality["nRemoved"] == CHANNELS - 1
    assert result.shared_stretches == []
    assert result.plan.skipped[-1]["reason"] == "few_channels"
    assert step_of(result.plan, "flatline").parameters["rules"] == {"flat_all_min_s": 1.0}
    assert "rules" not in step_of(result.plan, "qc").parameters
    assert steps.FEW_CHANNELS_JUDGED not in result.plan.rules


def test_half_the_cap_dead_throughout_loses_that_half_and_no_segment(tmp_path):
    data = normal()
    for channel in range(8):
        hold(data, channel, 0, data.shape[1])
    result = floored(tmp_path, data)
    quality = step_of(result.plan, "flatline").quality
    assert quality["removedChannels"] == quality["deadChannels"] == names(*range(8))
    assert "flatMostChannels" not in quality
    assert (result.flat_stretches, result.shared_stretches) == ([], [])
    # half of the channels were judged: not fewer than half
    assert result.judged_share == 0.5
    assert steps.FEW_CHANNELS_JUDGED not in result.plan.rules


def test_dead_channels_are_rejected_beside_a_shared_stretch(tmp_path):
    data = staggered(52.0)
    for channel in (2, 11):
        hold(data, channel, 0, data.shape[1])
    result = floored(tmp_path, data)
    quality = step_of(result.plan, "flatline").quality
    assert quality["removedChannels"] == quality["deadChannels"] == names(2, 11)
    assert quality["nChannelsNotDead"] == CHANNELS - 2
    assert [row[2] for row in quality["flatMostChannels"]] == [CHANNELS - 3]


def test_a_dead_channel_clean_flatlines_would_keep_is_rejected(tmp_path):
    """Constant for 4 s of every 5 s: never 5 s at once, and most of the recording."""
    data = normal()
    for start in range(0, SECONDS, 5):
        hold(data, 3, at(start), at(start + 4))
    result = floored(tmp_path, data)
    assert step_of(result.plan, "flatline").quality["removedChannels"] == names(3)
    assert not result.kept_after_flatline[3]


def test_a_single_flat_channel_is_rejected_as_before(tmp_path):
    data = normal()
    hold(data, 3, at(20), at(26))
    result = floored(tmp_path, data)
    quality = step_of(result.plan, "flatline").quality
    assert quality == {
        "nRemoved": 1,
        "removedChannels": names(3),
        "nFlatAllChannels": 0,
        "flatAllChannelsS": 0.0,
        "flatAllChannels": [],
    }


def test_a_channel_flat_outside_the_shared_stretch_is_still_rejected(tmp_path):
    data = staggered(52.0)
    hold(data, 3, at(20), at(26))
    result = floored(tmp_path, data)
    assert step_of(result.plan, "flatline").quality["removedChannels"] == names(3)
    assert len(result.shared_stretches) == 1


def test_a_stretch_every_channel_shares_keeps_its_reason(tmp_path):
    data = normal()
    data[:, at(60) :] = data[:, [at(60)]]
    result = floored(tmp_path, data)
    assert result.flat_stretches == [(at(60), at(SECONDS))]
    assert result.shared_stretches == []
    assert "flatMostChannels" not in step_of(result.plan, "flatline").quality


def test_a_stretch_every_channel_shares_inside_a_longer_one_is_named_for_both(tmp_path):
    data = staggered(52.0)
    hold(data, LIVE, at(65), data.shape[1])
    result = floored(tmp_path, data)
    samples = at(SECONDS)
    assert outputs.flat_rows(result) == [
        [at(65), samples, "flat_segment", "flat_all_channels"],
        [at(54.1), samples, "flat_segment", "flat_most_channels"],
    ]
    assert result.metrics["samples"]["nGood"] <= at(54.1)


def test_a_recording_with_no_sample_outside_the_shared_stretches_fails(tmp_path):
    """Each half of the cap is constant for exactly half of the recording: no channel is dead, and the
    two stretches leave nothing to judge the channels on."""
    data = normal()
    half = data.shape[1] // 2
    for channel in range(CHANNELS):
        hold(data, channel, *((0, half) if channel < 8 else (half, 2 * half)))
    assert found(data) == ([], [(0, half, 8), (half, 2 * half, 8)])
    with pytest.raises(RecordingError) as raised:
        floored(tmp_path, data)
    error = raised.value
    assert (error.code, error.step) == ("all_channels_flat", "flatline")
    assert error.detail == "seconds_outside_flat_0"


def test_a_short_recording_flags_the_stretch_and_says_nothing_was_judged(tmp_path):
    result = floored(tmp_path, staggered(20.0, seconds=30))
    assert result.kept_after_flatline.all()
    assert result.shared_stretches == [(at(22.1), at(30), 15)]
    assert result.sample_mask is None
    assert outputs.segment_tables_written(result)
    assert result.judged_share == 0.0
    assert result.plan.rules == ["short-recording", steps.FEW_CHANNELS_JUDGED]


@pytest.mark.parametrize(("flat", "few"), [(7, False), (8, False), (9, True), (13, True)])
def test_the_rule_names_a_recording_with_fewer_than_half_of_its_channels_judged(
    tmp_path, flat, few
):
    data = normal()
    for channel in range(flat):
        hold(data, channel, 0, data.shape[1])
    result = floored(tmp_path, data)
    assert result.judged_share == (0.0 if flat == 13 else (CHANNELS - flat) / CHANNELS)
    assert (steps.FEW_CHANNELS_JUDGED in result.plan.rules) == few
    assert ("few-channels" in result.plan.rules) == (flat == 13)  # 3 channels left: step skipped
    assert step_of(result.plan, "qc").parameters["rules"] == {"min_judged_share": 0.5}
    warned = ica.judged_warning(result)
    if few:
        judged = 0 if flat == 13 else CHANNELS - flat
        assert warned == {
            "warning": "few_channels_judged",
            "n_judged": judged,
            "n_flat": flat,
            "n_signal": CHANNELS,
        }
    else:
        assert warned is None


def test_nemar_ica_leaves_the_shared_stretch_out_of_its_good_samples(tmp_path):
    result = floored(tmp_path, staggered(52.0))
    good = ica.good_sample_mask(result, {"spans": []})
    floor_good = pipeline.good_samples(result.sample_mask, result.flat_spans)
    assert np.array_equal(good, floor_good)
    assert not good[at(54.1) :].any()


# ---- the product, the decisions and the replay ----------------------------------------------------


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """The product of a dropout at the end beside one dead channel: the recording, the result, the
    product and its decisions."""
    root = tmp_path_factory.mktemp("shared-flat")
    data = staggered(52.0)
    hold(data, 2, 0, data.shape[1])
    recording, loaded = loaded_set(root / "dataset", data)
    with determinism.pinned_threads():
        inputs = loaded.inputs
        result = process(loaded)
        directory = root / "product"
        product = outputs.write_product(recording, make_context(), directory, result, inputs)
        document = decisions.from_product(directory, product.record_path, product.row)
    return recording, result, directory, product, decisions.text(document)


def reloaded(recording):
    return io.load(recording, max_channel_samples=TEST_LOAD_BOUND)


def test_the_product_carries_the_segment_with_its_own_reason(stored):
    _recording, result, directory, product, _text = stored
    ((start, stop, _count),) = result.shared_stretches
    mask = (directory / (PRODUCT + "samplemask.tsv")).read_text()
    assert "{}\t{}\tflat_segment\tflat_most_channels\n".format(start, stop) in mask
    seconds = (directory / (PRODUCT + "badsegments.tsv")).read_text()
    assert seconds.count("\tflat_segment\tflat_most_channels\n") == 1
    said = [
        target["description"]
        for step in product.record["processingSteps"]
        for target in step["outputTargets"]
        if target.get("location", "").endswith(("samplemask.tsv", "badsegments.tsv"))
        and target["targetType"] == "file"
    ]
    assert len(said) == 2
    assert all(text.endswith("and the stretches flat in most channels") for text in said)
    (form,) = [
        target["formatDescription"]
        for step in product.record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData" and target["location"].endswith("samplemask.tsv")
    ]
    assert outputs.SAMPLEMASK_SHARED_ROWS in form


def test_a_replay_finds_the_shared_stretch_and_the_dead_channel_again(stored):
    recording, result, _directory, _product, text = stored
    with determinism.pinned_threads():
        again = replay.replay(reloaded(recording), decisions.loads(text.encode()))
    assert again.shared_stretches == result.shared_stretches != []
    assert again.plan.rules == result.plan.rules
    assert again.plan.hash() == result.plan.hash()
    assert outputs.segment_texts(again) == outputs.segment_texts(result)
    assert outputs.channel_rows(again) == outputs.channel_rows(result)
    assert np.array_equal(again.work["data"], result.work["data"])


def flatline_quality(document):
    (step,) = [step for step in document["steps"] if step["step_id"] == "flatline"]
    return step["quality"]


def test_a_document_whose_shared_stretch_was_moved_is_refused(stored):
    recording, _result, _directory, _product, text = stored
    moved = json.loads(text)
    flatline_quality(moved)["flatMostChannels"][0][0] += 1
    with pytest.raises(decisions.DecisionsError, match="content_digest"):
        decisions.verify(moved)
    with pytest.raises(replay.ReplayMismatch) as refused:
        replay.replay(reloaded(recording), resigned(moved))
    assert (refused.value.step, refused.value.detail) == ("flatline", "shared_stretches")


@pytest.mark.parametrize("row", [[5, 9], [9, 5, 3], [5, 9, 3.0], [5, 9, True], "5"])
def test_a_document_whose_shared_stretch_is_not_one_is_refused(stored, row):
    *_rest, text = stored
    changed = json.loads(text)
    flatline_quality(changed)["flatMostChannels"] = [row]
    with pytest.raises(decisions.DecisionsError, match="format"):
        decisions.verify(changed)


def test_a_floor_stored_before_the_rule_is_replayed_as_it_was_decided(tmp_path):
    """The channels it rejected stay rejected, and nemar-ica's record warns of the recording."""
    recording, loaded = loaded_set(tmp_path / "dataset", staggered(52.0))
    info = dataclasses.replace(outputs.INFO, version="1.0.0-b7")
    with determinism.pinned_threads():
        inputs = loaded.inputs
        result = process(loaded, recipe_version="1.0.0-b7")
        product = outputs.write_product(
            recording, make_context(), tmp_path / "product", result, inputs, info=info
        )
        document = decisions.from_product(tmp_path / "product", product.record_path, product.row)
        again = replay.replay(reloaded(recording), document)
    assert int((~again.kept_after_flatline).sum()) == CHANNELS - 1
    assert again.shared_stretches == []
    warned = ica.judged_warning(again)
    assert warned is not None
    assert (warned["n_judged"], warned["n_flat"], warned["n_signal"]) == (0, 15, 16)


def test_the_command_says_which_recording_was_left_with_too_few_channels(cli, tmp_path):
    """The record's rule and metric, the recordings table's column and the dataset's quality file."""
    dataset = tmp_path / "ds"
    write_set(dataset / SET, staggered(52.0), srate=RATE)
    data = normal(seed=22)
    for channel in range(13):
        hold(data, channel, 0, data.shape[1])
    lost = "sub-02/eeg/sub-02_task-dropout_eeg.set"
    write_set(dataset / lost, data, srate=RATE)
    out = tmp_path / "out"
    code, _out, _err = cli("run", "nemar-floor", "--dataset-dir", dataset, "--out", out)
    assert code == 0
    rows = table.read_rows(out / "desc-nemarfloor_recordings.tsv", BIDS_RECIPE.columns)
    assert {row["path"]: row["pct_judged_channels"] for row in rows} == {SET: 100.0, lost: 0.0}
    assert [row["status"] for row in rows] == ["succeeded", "succeeded"]
    records = {
        subject: json.loads(
            (out / PRODUCT.replace("sub-01", subject))
            .with_name("{}_task-dropout_desc-nemarfloor_signalJourney.json".format(subject))
            .read_text()
        )["extensions"]["nemar"]
        for subject in ("sub-01", "sub-02")
    }
    assert "few-channels-judged" not in records["sub-01"]["rules"]
    assert records["sub-02"]["rules"][-1] == "few-channels-judged"
    assert records["sub-02"]["metrics"]["percentJudgedChannels"]["value"] == 0.0
    quality = json.loads((out / "desc-nemarfloor_dataquality.json").read_text())
    entry = quality["recipes"]["nemar-floor"]
    assert entry["counts"]["passed"] == 2
    judged = entry["distributions"]["percentJudgedChannels"]
    assert (judged["n"], judged["min"], judged["max"]) == (2, 0.0, 100.0)
    below = [
        count
        for edge, count in zip(
            judged["histogram"]["edges"][:-1], judged["histogram"]["counts"], strict=True
        )
        if edge < 100 * steps.MIN_JUDGED_SHARE
    ]
    assert sum(below) == 1  # the recordings the rule names are the bins under 50


def test_a_recording_with_no_shared_stretch_says_what_it_always_said(tmp_path):
    """No key of the rule, and the words of the segment tables, in a recording it finds nothing in."""
    recording, loaded = loaded_set(tmp_path / "dataset", normal())
    with determinism.pinned_threads():
        inputs = loaded.inputs
        result = process(loaded)
        product = outputs.write_product(
            recording, make_context(), tmp_path / "product", result, inputs
        )
    text = json.dumps(product.record)
    assert "flatMostChannels" not in text
    assert "deadChannels" not in text
    assert "most channels" not in text
