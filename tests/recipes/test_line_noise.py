"""The line-noise step: one frequency, the dataset's mains, only where a line stands, only in chunks
with a detected peak, a round that does not help undone, and one status word per recording.

The recordings are signals of known content (``tests/line_synthetic.py``: seven cases, three seeds)
handed to the floor's own step function (``pipeline.line_noise``) as the copy the drift filter leaves,
and the fixture recording through the whole floor. No function of the recipe or the engine is replaced:
a round is held to a reference written with eegprep's two public functions alone
(``line_synthetic.one_round``), sample for sample.
"""

from __future__ import annotations

import copy
import json
import logging

import line_synthetic as syn
import numpy as np
import pytest
from nemar_process.common import determinism, qc
from nemar_process.common import plan as plans
from nemar_process.nemar_floor import linenoise, pipeline, process, steps
from nemar_process.nemar_floor.mains import Mains
from recipe_support import loaded_fixture, step_of

CASES = tuple(sorted(syn.MAINS))


def work_of(data, rate=syn.FS):
    """A working copy as the drift filter leaves it, for the step function."""
    return {
        "data": data,
        "srate": float(rate),
        "pnts": int(data.shape[1]),
        "nbchan": int(data.shape[0]),
    }


def stepped(data, mains_hz, basis="line", rate=syn.FS):
    """The floor's line-noise step on a copy: the plan it recorded and what it did."""
    recipe = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    mains = Mains(mains_hz, basis)
    work = work_of(data, rate)
    logging.disable(logging.WARNING)  # the engine notes that 300 s is a short recording
    try:
        with determinism.pinned_threads():
            before = qc.line_noise_excess(work)
            done = pipeline.line_noise(recipe, work, mains, before, data.shape[1] / rate)
    finally:
        logging.disable(logging.NOTSET)
    return recipe, done


@pytest.fixture(scope="module", params=syn.SEEDS)
def synthetic(request):
    """The seven cases of one seed, each with what the step did to it."""
    made = syn.cases(request.param)
    found = {}
    for name in CASES:
        data = np.ascontiguousarray(made[name], dtype=np.float64)
        found[name] = (data, *stepped(data, syn.MAINS[name]))
    return found


def difference(left, right):
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def known(value) -> float:
    """A statistic that has a value, as a number."""
    assert value is not None
    return float(value)


# ---- the round is the reference, sample for sample ---------------------------------------------


@pytest.mark.parametrize("name", syn.CLEANED)
def test_one_round_is_the_reference_round_sample_for_sample(synthetic, name):
    data, _recipe, done = synthetic[name]
    peak = done.line["peakHz"]
    with determinism.pinned_threads():
        reference, stage, found = syn.one_round(data, syn.FS, peak)
        ours, our_stage, our_found = linenoise.one_round(data, syn.FS, peak)
    assert difference(ours, reference) == 0.0
    assert our_found == found
    assert [c["n_removed"] for c in our_stage] == [c["n_removed"] for c in stage]
    # one round was enough on each of these, and the step hands on exactly that round
    assert (done.line["roundsFitted"], done.line["roundsKept"]) == (1, 1)
    assert difference(done.work["data"], reference) == 0.0
    assert difference(done.work["data"], data) > 1.0  # and the round changed the samples


@pytest.mark.parametrize("name", syn.UNTOUCHED)
def test_a_recording_with_nothing_to_clean_comes_back_sample_for_sample(synthetic, name):
    data, recipe, done = synthetic[name]
    assert done.line["status"] == syn.STATUS[name]
    assert done.work["data"] is data  # not a copy that happens to be equal: the same samples
    assert difference(done.work["data"], data) == 0.0
    assert (done.stored, done.removed_hz, done.before) == (None, [], None)
    assert (done.line["roundsFitted"], done.line["roundsKept"]) == (0, 0)
    # it is a step that ran and changed nothing, with the class its spectrum showed
    step = step_of(recipe, "line_noise")
    assert step.quality["status"] == syn.STATUS[name] == done.line["class"]
    assert step.quality["nChunks"] == []


def test_the_classes_read_the_peak_and_the_dip(synthetic):
    for name in ("S1", "S6"):  # no line, no notch
        line = synthetic[name][2].line
        assert line["peakDbBefore"] < steps.LINE_PRESENT_DB
        assert line["dipDbBefore"] > steps.SOURCE_NOTCHED_DB
    for name in ("S2", "S4"):  # the source filtered 50 Hz out
        line = synthetic[name][2].line
        assert line["dipDbBefore"] <= steps.SOURCE_NOTCHED_DB
    for name in syn.CLEANED:
        assert synthetic[name][2].line["peakDbBefore"] >= steps.LINE_PRESENT_DB


@pytest.mark.parametrize("name", syn.CLEANED)
def test_a_line_at_the_mains_ends_cleaned(synthetic, name):
    _data, recipe, done = synthetic[name]
    mains = syn.MAINS[name]
    assert done.line["status"] == "cleaned"
    assert done.line["class"] == "line_present"
    left = known(linenoise.excess_at(done.work["data"], syn.FS, mains))
    assert left <= steps.SECOND_ROUND_DB
    assert done.line["excessDbAfter"] == round(left, 3)
    assert done.line["excessDbBefore"] > steps.SECOND_ROUND_DB
    assert done.line["peakDbAfter"] < done.line["peakDbBefore"] - steps.ROUND_GAIN_DB
    assert abs(done.line["peakHz"] - mains) <= qc.PEAK_SEARCH_HZ
    assert done.removed_hz == [done.line["peakHz"]] == [done.stored["frequencyHz"]]
    assert step_of(recipe, "line_noise").quality["status"] == "cleaned"


def test_no_chunk_without_a_detected_peak_changes_a_sample(synthetic):
    """S7 carries its line in the first half only: the chunks of the second half show no peak."""
    data, _recipe, done = synthetic["S7"]
    (stage,) = done.stored["stages"]
    blind = [chunk for chunk in stage["chunks"] if not chunk["foundNoise"]]
    seen = [chunk for chunk in stage["chunks"] if chunk["foundNoise"]]
    assert blind
    assert seen
    for chunk in blind:
        span = slice(chunk["start"], chunk["stop"])
        assert difference(done.work["data"][:, span], data[:, span]) == 0.0
        assert (chunk["componentsRemoved"], chunk["factorComponents"]) == (0, 0)
        assert (chunk["unmixing"], chunk["mixing"]) == (None, None)
    for chunk in seen:
        span = slice(chunk["start"], chunk["stop"])
        assert difference(done.work["data"][:, span], data[:, span]) > 0.0
        assert chunk["componentsRemoved"] >= 1
    # the engine itself fitted a component in every chunk: the selection is the recipe's
    with determinism.pinned_threads():
        from eegprep import zapline_plus

        view = {"data": data, "srate": syn.FS, "trials": 1, "etc": {}}
        logging.disable(logging.WARNING)
        try:
            _, report = zapline_plus(view, [done.line["peakHz"]], **steps.removal_call())
        finally:
            logging.disable(logging.NOTSET)
    assert all(int(chunk["n_removed"]) >= 1 for chunk in report["filters"][0])


def test_only_the_mains_is_cleaned_beside_a_stronger_peak_five_hertz_away():
    rng = np.random.default_rng(12)
    brain = syn.brain(64, rng)
    data = (
        brain
        + syn.line(64, 50.0, np.random.default_rng(6))
        + 2.0 * syn.line(64, 55.0, np.random.default_rng(8))
    )
    _recipe, done = stepped(data, 50)
    assert done.line["status"] == "cleaned"
    assert [stage["frequencyHz"] for stage in done.stored["stages"]] == [done.line["peakHz"]]
    for stage in done.stored["stages"]:
        assert abs(stage["frequencyHz"] - 50) <= 0.5
        for chunk in stage["chunks"]:
            assert abs(chunk["noisePeakHz"] - 50) <= 0.5
    # the stronger peak stands as it stood
    before = known(qc.line_noise_excess(work_of(data), (55,))[55])
    after = known(qc.line_noise_excess(work_of(done.work["data"]), (55,))[55])
    assert before > 10.0
    assert after > 10.0


# ---- the rule on rounds ------------------------------------------------------------------------


def wandering(channels, frequency, seed, amplitude, step=0.02):
    """Independent narrow-band lines: each channel its own sinusoid whose phase drifts on its own, so
    no one spatial component carries the line."""
    rng = np.random.default_rng(seed)
    t = np.arange(syn.N) / syn.FS
    phase = np.cumsum(step * rng.standard_normal((channels, syn.N)), axis=1)
    phase += rng.uniform(0, 2 * np.pi, (channels, 1))
    return amplitude * np.sin(2 * np.pi * frequency * t + phase)


@pytest.fixture(scope="module")
def brain8():
    return syn.brain(8, np.random.default_rng(11))


def reference_round(data, peak_hz):
    logging.disable(logging.WARNING)
    try:
        with determinism.pinned_threads():
            return syn.one_round(data, syn.FS, peak_hz)[0]
    finally:
        logging.disable(logging.NOTSET)


def test_a_first_round_that_does_not_lower_the_line_is_undone(brain8):
    data = brain8 + wandering(8, 50.0, 5, 3.0)
    recipe, done = stepped(data, 50)
    # a line stands there, and one component of eight does not lower it by 1 dB
    assert done.line["class"] == "line_present"
    first = reference_round(data, done.line["peakHz"])
    lowered = done.line["peakDbBefore"] - known(linenoise.examine(first, syn.FS, 50).peak_db)
    assert lowered < steps.ROUND_GAIN_DB
    assert difference(first, data) > 0.0  # the round did change samples: it was undone, not skipped
    assert done.line["status"] == "not_reduced"
    assert done.work["data"] is data
    assert difference(done.work["data"], data) == 0.0
    assert (done.line["roundsFitted"], done.line["roundsKept"]) == (1, 0)
    assert (done.stored, done.removed_hz, done.line["collateral"]) == (None, [], None)
    assert done.line["peakDbAfter"] == done.line["peakDbBefore"]
    assert step_of(recipe, "line_noise").quality["status"] == "not_reduced"


def test_a_second_round_runs_only_while_the_line_stands_above_three_decibels(synthetic, brain8):
    # one round took the line under 3 dB: no second round
    for name in syn.CLEANED:
        _data, _recipe, done = synthetic[name]
        assert done.line["roundsFitted"] == 1
        assert done.line["excessDbAfter"] <= steps.SECOND_ROUND_DB
    # two sources in quadrature at 8 channels (one component a round): the first round leaves the line
    # above 3 dB, the second takes it out, and both are kept
    t = np.arange(syn.N) / syn.FS
    rng = np.random.default_rng(7)
    two = 3.0 * np.outer(rng.standard_normal(8), np.sin(2 * np.pi * 50 * t))
    two += 3.0 * np.outer(rng.standard_normal(8), np.cos(2 * np.pi * 50 * t))
    data = brain8 + two
    _recipe, done = stepped(data, 50)
    first = reference_round(data, done.line["peakHz"])
    second = reference_round(first, done.line["peakHz"])
    assert known(linenoise.excess_at(first, syn.FS, 50)) > steps.SECOND_ROUND_DB
    assert (done.line["roundsFitted"], done.line["roundsKept"]) == (2, 2)
    assert [stage["round"] for stage in done.stored["stages"]] == [1, 2]
    assert difference(done.work["data"], second) == 0.0
    assert difference(first, second) > 0.0
    assert done.line["status"] == "cleaned"


def test_a_second_round_that_does_not_lower_the_line_is_undone(brain8):
    """A weaker line 0.4 Hz beside the mains line: the first round takes the mains line out, the floor's
    excess stays above 3 dB (the two share its 1 Hz bin), and the second round, at the same frequency,
    finds nothing more to take."""
    data = (
        brain8
        + syn.line(8, 50.0, np.random.default_rng(6))
        + 0.5 * syn.line(8, 50.4, np.random.default_rng(8))
    )
    _recipe, done = stepped(data, 50)
    first = reference_round(data, done.line["peakHz"])
    second = reference_round(first, done.line["peakHz"])
    after_first = known(linenoise.examine(first, syn.FS, 50).peak_db)
    after_second = known(linenoise.examine(second, syn.FS, 50).peak_db)
    assert done.line["peakDbBefore"] - after_first >= steps.ROUND_GAIN_DB  # the first round is kept
    # so a second one runs
    assert known(linenoise.excess_at(first, syn.FS, 50)) > steps.SECOND_ROUND_DB
    assert after_first - after_second < steps.ROUND_GAIN_DB
    assert (done.line["roundsFitted"], done.line["roundsKept"]) == (2, 1)
    assert [stage["round"] for stage in done.stored["stages"]] == [1]
    assert difference(done.work["data"], first) == 0.0  # the recording keeps the first round's copy
    assert done.line["status"] == "reduced"
    assert done.line["excessDbAfter"] > steps.SECOND_ROUND_DB
    assert done.line["peakDbAfter"] == linenoise.statistic(after_first)


def test_the_second_round_is_gated_on_the_floors_excess_above_three_decibels(monkeypatch):
    assert linenoise.second_round_due(3.000001)
    assert not linenoise.second_round_due(3.0)
    assert not linenoise.second_round_due(-1.0)
    assert not linenoise.second_round_due(None)
    monkeypatch.setattr(steps, "MAX_ROUNDS", 1)
    assert not linenoise.second_round_due(30.0)


def test_the_second_round_reads_the_floors_excess_not_the_peak_statistic(brain8):
    """A narrow, weak line 0.3 Hz beside the mains line: after the first round the peak statistic
    still stands far above 3 dB (the narrow peak), while the floor's excess, in bins of 1 Hz, is under
    it. The gate reads the excess, so no second round runs."""
    data = (
        brain8
        + syn.line(8, 50.0, np.random.default_rng(6))
        + 0.1 * syn.line(8, 50.3, np.random.default_rng(8))
    )
    _recipe, done = stepped(data, 50)
    first = reference_round(data, done.line["peakHz"])
    assert known(linenoise.examine(first, syn.FS, 50).peak_db) > steps.SECOND_ROUND_DB + 1.0
    assert known(linenoise.excess_at(first, syn.FS, 50)) < steps.SECOND_ROUND_DB
    assert (done.line["roundsFitted"], done.line["roundsKept"]) == (1, 1)
    assert done.line["status"] == "cleaned"
    assert difference(done.work["data"], first) == 0.0


# ---- every fitted round is recorded, kept or undone ----------------------------------------------


def test_an_undone_round_says_whether_a_chunk_had_a_peak(brain8):
    """The first case fitted chunks with a detected peak and did not help; the second round of the
    other found no chunk with a peak at all. The record tells them apart."""
    _recipe, undone = stepped(brain8 + wandering(8, 50.0, 5, 3.0), 50)
    (only,) = undone.line["rounds"]
    assert (only["round"], only["kept"]) == (1, False)
    assert only["nChunksWithPeak"] >= 1
    assert only["nChunks"] >= only["nChunksWithPeak"]
    assert only["frequencyHz"] == undone.line["peakHz"]
    data = (
        brain8
        + syn.line(8, 50.0, np.random.default_rng(6))
        + 0.5 * syn.line(8, 50.4, np.random.default_rng(8))
    )
    recipe, twice = stepped(data, 50)
    first, second = twice.line["rounds"]
    assert (first["round"], first["kept"], second["round"], second["kept"]) == (1, True, 2, False)
    assert first["nChunksWithPeak"] == first["nChunks"]
    assert second["nChunksWithPeak"] == 0
    assert step_of(recipe, "line_noise").quality["rounds"] == twice.line["rounds"]


def test_the_frequency_given_is_the_located_peak_on_every_synthetic_recording(synthetic):
    """The whole-recording spectrum of 300 s has a grid of 0.015 Hz: half of it is within the engine's
    0.05 Hz, so the frequency given is the peak itself, exactly, as before the short-recording rule."""
    for name in CASES:
        data, _recipe, done = synthetic[name]
        examined = linenoise.examine(data, syn.FS, syn.MAINS[name])
        assert examined.grid_hz / 2.0 <= steps.ENGINE_PEAK_TOLERANCE_HZ
        given, grid = linenoise.given_frequency(data, syn.FS, syn.MAINS[name], examined)
        assert (given, grid) == (examined.peak_hz, examined.grid_hz), name
        assert examined.peak_hz == done.line["peakHz"]
        for entry in done.line["rounds"]:
            assert entry["frequencyHz"] == done.line["peakHz"], name
        assert len(done.line["rounds"]) == done.line["roundsFitted"]


def short_recording(rate, seconds, line_hz, seed=1):
    """Sixteen correlated channels, with a line of its own spatial pattern or none."""
    from recipe_support import correlated_channels

    rng = np.random.default_rng(seed)
    samples = int(rate * seconds)
    base = 10.0 * correlated_channels(rng, 16, samples)
    t = np.arange(samples) / rate
    return base, base + 8.0 * rng.uniform(0.5, 1.5, (16, 1)) * np.sin(2 * np.pi * line_hz * t)


@pytest.mark.parametrize("line_hz", [50, 60])
@pytest.mark.parametrize("seconds", [10, 14, 30, 60])
@pytest.mark.parametrize("rate", [250.0, 500.0, 1000.0])
def test_a_short_recording_is_given_the_lines_frequency_and_ends_cleaned(rate, seconds, line_hz):
    """Under about 66 s at 250 Hz half the grid of the whole-recording spectrum is above the 0.05 Hz
    within which the engine looks for a chunk's peak, and where the mains falls on that grid decided
    whether a line was cleaned (50 Hz was not, 60 Hz was). The frequency given is located on one
    window as long as the copy: within 0.05 Hz of the line, at both mains."""
    quiet, noisy = short_recording(rate, seconds, line_hz)
    _recipe, done = stepped(noisy, line_hz, rate=rate)
    (only,) = done.line["rounds"]
    assert abs(only["frequencyHz"] - line_hz) <= steps.ENGINE_PEAK_TOLERANCE_HZ
    assert only["gridHz"] / 2.0 <= steps.ENGINE_PEAK_TOLERANCE_HZ
    assert (only["nChunksWithPeak"], only["kept"]) == (only["nChunks"], True)
    assert done.line["status"] == "cleaned"
    assert done.stored["frequencyHz"] == only["frequencyHz"] == done.removed_hz[0]
    # the class and the peak statistic stay on the whole-recording spectrum
    examined = linenoise.examine(noisy, rate, line_hz)
    assert done.line["peakHz"] == examined.peak_hz
    assert examined.grid_hz / 2.0 > steps.ENGINE_PEAK_TOLERANCE_HZ
    # the same recording without the line is sample for sample untouched
    _recipe, left = stepped(quiet, line_hz, rate=rate)
    assert left.work["data"] is quiet
    assert (left.line["status"], left.line["rounds"], left.stored) == ("no_line", [], None)


# ---- a bin of no power ---------------------------------------------------------------------------


def test_a_bin_of_no_power_is_not_measurable_and_nothing_is_fitted(synthetic):
    """A channel of exact zeros has no power in any bin, so the mean over channels of the dB is not
    finite where the statistics read it: the recording is not assessed, with the detail that says why."""
    data = synthetic["S5"][0].copy()
    data[3] = 0.0
    recipe, done = stepped(data, 60)
    assert linenoise.examine(data, syn.FS, 60).unmeasurable
    assert (done.line["status"], done.line["detail"]) == (
        "frequency_not_measurable",
        "zero_power_bin",
    )
    assert (done.line["class"], done.line["peakDbBefore"], done.line["rounds"]) == (None, None, [])
    assert done.work["data"] is data
    assert done.stored is None
    assert [s["reason"] for s in recipe.skipped if s["step_id"] == "line_noise"] == [
        "frequency_not_measurable"
    ]
    assert not [s for s in recipe.steps if s.step_id == "line_noise"]
    # every other recording has no detail
    assert synthetic["S5"][2].line["detail"] is None
    assert synthetic["S1"][2].line["detail"] is None


# ---- the collateral is recorded, signed, and discards nothing -----------------------------------


def test_the_collateral_is_stored_signed_for_both_channel_sets(synthetic):
    _data, _recipe, done = synthetic["S5"]
    mains = Mains(60, "line")
    assert set(done.over_all) == {"below", "alpha", "beta"}
    assert all(isinstance(value, float) for value in done.over_all.values())
    # every channel kept: the second set is the first
    everything = np.ones(8, dtype=bool)
    line = pipeline.with_collateral(
        done.line, done.over_all, done.before, done.work, everything, mains
    )
    assert line["collateral"] == {"allChannels": done.over_all, "keptChannels": done.over_all}
    # two channels judged bad: the second set is over the six kept, re-referenced to their own average
    kept = np.array([True, False, True, True, True, False, True, True])
    after = {**done.work, "data": done.work["data"][kept]}
    line = pipeline.with_collateral(done.line, done.over_all, done.before, after, kept, mains)
    expected = qc.collateral(done.before[kept], done.work["data"][kept], syn.FS, 60)
    assert line["collateral"]["keptChannels"] == expected
    assert expected != done.over_all
    assert line["collateral"]["allChannels"] == done.over_all
    # the values are the statistic's: below the mains from 49 to 59 Hz
    spectrum_before, freqs = qc.reference_spectrum(done.before, syn.FS)
    spectrum_after, _ = qc.reference_spectrum(done.work["data"], syn.FS)
    assert done.over_all["below"] == round(
        known(qc.removed_share(freqs, spectrum_before, spectrum_after, 49.0, 59.0)), 6
    )


def test_a_step_that_raises_power_is_stored_with_negative_values_and_not_discarded(synthetic):
    """The collateral judges nothing: a copy after the step that holds more power than the copy before
    (here an alpha rhythm added after it) is recorded as a negative share, and the block is kept."""
    _data, _recipe, done = synthetic["S5"]
    t = np.arange(syn.N) / syn.FS
    pattern = np.arange(1, 9) * np.array([1, -1] * 4)
    louder = done.work["data"] + 20.0 * np.outer(pattern, np.sin(2 * np.pi * 10.0 * t))
    after = {**done.work, "data": louder}
    mains = Mains(60, "line")
    over_all = pipeline.collateral_all(done.before, after, mains)
    assert known(over_all["alpha"]) < -1.0  # power rose severalfold in alpha
    line = pipeline.with_collateral(
        done.line, over_all, done.before, after, np.ones(8, dtype=bool), mains
    )
    assert line["status"] == "cleaned"
    assert line["collateral"]["allChannels"]["alpha"] == over_all["alpha"]
    assert line["collateral"]["keptChannels"]["alpha"] < 0.0
    raised = qc.removed_share(np.array([10.0]), np.array([0.0]), np.array([3.0]), 8.0, 13.0)
    assert known(raised) < 0


def test_the_collateral_reaches_the_filters_file_of_the_fixture(fixture_result):
    line = fixture_result.line
    assert line["status"] in steps.LINE_KEPT
    assert set(line["collateral"]) == {"allChannels", "keptChannels"}
    for values in line["collateral"].values():
        assert set(values) == {"below", "alpha", "beta"}
        assert all(isinstance(value, float) for value in values.values())


# ---- what is stored, and the replay of it -------------------------------------------------------


@pytest.mark.parametrize("name", syn.CLEANED)
def test_a_replay_of_the_stored_block_reproduces_the_samples(synthetic, name):
    data, _recipe, done = synthetic[name]
    stored = json.loads(json.dumps(done.stored))  # as _filters.json holds it
    with determinism.pinned_threads():
        replayed = linenoise.apply(work_of(data.copy()), stored)
    assert difference(replayed["data"], done.work["data"]) == 0.0
    assert difference(replayed["data"], data) > 0.0
    # and they are the round's own samples, not only the floor's: what is stored loses nothing
    assert difference(replayed["data"], reference_round(data, done.line["peakHz"])) == 0.0


def test_every_recording_has_one_status_word_and_a_stage_only_when_a_round_was_kept(
    synthetic, brain8
):
    seen = {}
    for name in CASES:
        _data, recipe, done = synthetic[name]
        seen[name] = (recipe, done)
    s5 = synthetic["S5"][0]
    seen["too_short"] = stepped(np.ascontiguousarray(s5[:, : int(6 * syn.FS)]), 60)
    seen["too_few_channels"] = stepped(np.ascontiguousarray(s5[:2]), 60)
    seen["mains_undetermined"] = stepped(s5, None, "undetermined")
    # every other sample, 125 Hz: no neighborhood for 60 Hz under Nyquist
    seen["frequency_not_measurable"] = stepped(
        np.ascontiguousarray(s5[:, ::2]), 60, rate=syn.FS / 2
    )
    seen["not_reduced"] = stepped(brain8 + wandering(8, 50.0, 5, 3.0), 50)
    words = set()
    for name, (recipe, done) in seen.items():
        status = done.line["status"]
        words.add(status)
        assert status in steps.LINE_STATUSES
        assert (done.stored is not None) == (status in ("cleaned", "reduced")), name
        assert (done.line["roundsKept"] > 0) == (done.stored is not None), name
        skipped = [s["reason"] for s in recipe.skipped if s["step_id"] == "line_noise"]
        ran = [s for s in recipe.steps if s.step_id == "line_noise"]
        # exactly one of a skip and a step, and it says the same word
        assert len(skipped) + len(ran) == 1, name
        assert (skipped or [ran[0].quality["status"]]) == [status], name
        assert (status in steps.LINE_SKIPS) == bool(skipped), name
    for name in ("too_short", "too_few_channels", "mains_undetermined", "frequency_not_measurable"):
        _recipe, done = seen[name]
        assert done.line["status"] == name
        assert (done.line["class"], done.line["peakHz"], done.line["peakDbBefore"]) == (
            None,
            None,
            None,
        )
    assert seen["mains_undetermined"][1].line["excessDbBefore"] is None
    assert words == set(steps.LINE_STATUSES) - {"reduced"}  # `reduced` has a test of its own
    assert len(steps.LINE_STATUSES) == len(set(steps.LINE_STATUSES)) == 9


def test_the_skips_are_decided_in_their_order():
    none, at_60 = Mains(None, "undetermined"), Mains(60, "line")
    unmeasured: dict[int, float | None] = {50: 1.0, 60: None}
    measured: dict[int, float | None] = {50: 1.0, 60: 9.0}
    # no mains wins over everything; then the frequency; then the duration; then the channels
    assert pipeline.line_noise_skip(none, unmeasured, 1.0, 1) == "mains_undetermined"
    assert pipeline.line_noise_skip(at_60, unmeasured, 1.0, 1) == "frequency_not_measurable"
    assert pipeline.line_noise_skip(at_60, measured, 7.99, 1) == "too_short"
    assert pipeline.line_noise_skip(at_60, measured, 8.0, 2) == "too_few_channels"
    assert pipeline.line_noise_skip(at_60, measured, 8.0, 3) is None
    caps = [steps.components_cap(c) for c in (1, 2, 3, 7, 8, 12, 13, 64)]
    assert caps == [0, 0, 1, 1, 2, 2, 3, 13]


def test_a_chunk_over_the_cap_fails_the_recording_at_the_step(synthetic, monkeypatch):
    """The check is the recipe's own: with a cap of no component, every fitted chunk exceeds it."""
    from nemar_process.common.errors import STEP_FAILED, RecordingError

    data = synthetic["S5"][0]
    monkeypatch.setattr(steps, "COMPONENTS_CAP_DIVISOR", 1000)
    logging.disable(logging.WARNING)
    try:
        with pytest.raises(linenoise.StageUnexpected), determinism.pinned_threads():
            linenoise.one_round(data, syn.FS, 60.0)
        with pytest.raises(RecordingError) as raised, determinism.pinned_threads():
            pipeline.examine_and_fit(work_of(data), Mains(60, "line"))
    finally:
        logging.disable(logging.NOTSET)
    assert (raised.value.code, raised.value.step, raised.value.detail) == (
        STEP_FAILED,
        "line_noise",
        "StageUnexpected",
    )


# ---- the fixture through the whole floor --------------------------------------------------------


def test_the_fixture_is_its_own_dataset_and_its_declared_mains_decides(fixture_result):
    """One recording's votes never decide: the fixture declares 60 Hz, and that is its mains."""
    line = fixture_result.line
    assert (line["mainsHz"], line["mainsBasis"]) == (60, "declared")
    assert fixture_result.filters["lineNoise"]["powerLineHzDeclared"] == 60
    assert line["class"] == "line_present"
    assert abs(line["peakHz"] - 60) <= 0.5
    measure = step_of(fixture_result.plan, "line_noise_measure").quality
    assert measure["remeasured"] is True
    assert measure["removedHz"] == [line["peakHz"]]
    assert measure["afterDb"]["60"] < measure["beforeDb"]["60"]
    assert line["excessDbBefore"] == measure["beforeDb"]["60"]
    assert line["excessDbAfter"] == measure["afterDb"]["60"]


def test_a_recording_that_declares_nothing_and_stands_alone_is_left_as_it_is():
    loaded = loaded_fixture()
    loaded.power_line_hz_declared = None
    with determinism.pinned_threads():
        result = process(loaded)
    line = result.line
    assert (line["mainsHz"], line["mainsBasis"], line["status"]) == (
        None,
        "undetermined",
        "mains_undetermined",
    )
    assert result.filters["lineNoise"]["zapline"] is None
    assert [s["reason"] for s in result.plan.skipped if s["step_id"] == "line_noise"] == [
        "mains_undetermined"
    ]
    assert result.line_after == result.line_before


def test_no_band_stop_is_applied(fixture_result):
    """The floor never notches: around the mains the spectrum keeps its level, minus the line."""
    spectra, freqs = qc.spectra_db(fixture_result.work)
    at = int(np.argmin(np.abs(freqs - 60)))
    around = [at - 3, at - 2, at + 2, at + 3]
    assert spectra[:, at].mean() > spectra[:, around].mean() - 3.0


def test_the_step_description_names_the_mains_and_no_notch(fixture_result):
    step = step_of(fixture_result.plan, "line_noise")
    assert step.function == "eegprep.zapline_plus"
    assert "mains" in step.description
    assert "notch" not in step.description.lower()
    assert step.parameters["noisefreqs"] == "peak_near_mains"
    assert (
        step.parameters["fixedNremove"],
        step.parameters["adaptiveSigma"],
        step.parameters["extra_pass_db"],
    ) == (1, False, None)
    assert "minfreq" in step.parameters  # a default the explicit frequency leaves unused
    rules = step.parameters["rules"]
    assert (rules["line_present_db"], rules["source_notched_db"]) == (4.0, -6.0)
    assert (rules["round_gain_db"], rules["second_round_db"], rules["max_rounds"]) == (1.0, 3.0, 2)
    assert rules["chunks"] == "detected_peak_only"


def test_the_floor_applies_the_stored_stages_which_are_the_rounds_own(fixture_result):
    """Gate I1's ground: the floor's samples after the step are ``apply`` of what it stored."""
    stored = fixture_result.filters["lineNoise"]["zapline"]
    assert stored is not None
    loaded = loaded_fixture()
    recipe = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    with determinism.pinned_threads():
        opened = pipeline.open_recording(recipe, loaded)
        work, _kept, _flat = pipeline.flatline(recipe, opened.work, opened.signal_names)
        work, _ = pipeline.drift(recipe, work)
        before = np.array(work["data"], copy=True)
        again = linenoise.apply(work, json.loads(json.dumps(stored)))
        reference = before
        for _stage in stored["stages"]:
            reference, _s, _f = syn.one_round(
                reference, float(work["srate"]), stored["frequencyHz"]
            )
    assert difference(again["data"], reference) == 0.0


def test_two_fits_store_the_same_bytes():
    def stored():
        with determinism.pinned_threads():
            result = process(loaded_fixture())
        return json.dumps(result.filters["lineNoise"], sort_keys=True)

    assert stored() == stored()


# ---- the stored format is held when it is read --------------------------------------------------


@pytest.fixture
def kept(synthetic):
    """A stored object with chunks that kept their removal and one that did not (S7)."""
    return copy.deepcopy(synthetic["S7"][2].stored)


def test_each_chunk_stores_two_factors_of_at_most_its_components(kept):
    channels = kept["nChannels"]
    for chunk in kept["stages"][0]["chunks"]:
        rank = chunk["factorComponents"]
        assert rank <= chunk["componentsRemoved"] <= steps.components_cap(channels)
        if rank:
            assert linenoise.decoded(chunk["unmixing"], rank, channels).shape == (rank, channels)
            assert linenoise.decoded(chunk["mixing"], channels, rank).shape == (channels, rank)
    assert linenoise.filters_of(kept)


def changed(stored, change):
    change(stored)
    return stored


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda s: s["stages"][0]["chunks"][-1].update(componentsRemoved=1), "without a detected"),
        (lambda s: s["stages"][0]["chunks"][0].update(componentsRemoved=3), "more components"),
        (lambda s: s["stages"][0].update(round=2), "kept rounds"),
        (lambda s: s.update(stages=[]), "kept rounds"),
        (lambda s: s.update(stages=s["stages"] * 3), "kept rounds"),
        (lambda s: s["stages"][0].update(frequencyHz=55.0), "stored frequency"),
        (lambda s: s.update(projectorEncoding="full_matrix"), "encoding"),
        (lambda s: s.update(function="eegprep.clean_drifts"), "another step"),
        (lambda s: s.pop("frequencyHz"), "format"),
        (lambda s: s["stages"][0]["chunks"][0].update(stop=10), "cover the samples"),
        (lambda s: s["stages"][0]["chunks"][0].update(unmixing="!!"), "base64"),
        (lambda s: s["stages"][0]["chunks"][0].update(foundNoise="yes"), "peak was detected"),
    ],
)
def test_stored_stages_that_are_not_of_their_format_are_refused(kept, change, match):
    with pytest.raises(ValueError, match=match):
        linenoise.filters_of(changed(kept, change))


def test_stages_for_another_copy_are_refused(kept, synthetic):
    data = synthetic["S7"][0]
    with pytest.raises(ValueError, match="another copy"):
        linenoise.apply(work_of(np.ascontiguousarray(data[:, :-1])), kept)
    with pytest.raises(ValueError, match="another copy"):
        linenoise.apply(work_of(np.ascontiguousarray(data[:-1])), kept)
