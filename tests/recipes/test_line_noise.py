"""Line noise: measured on every recording, removed by Zapline-plus with its harmonics, never notched.

The contamination is applied in memory, with NumPy, to the loaded fixture (and to EEGLAB sets eegprep
writes) and handed to the floor's in-memory entry point: eegprep cannot write what `pop_load_frombids`
returns for channels without an electrode row (docs/upstream.md), and has no EDF writer. A line is
given a spatial pattern (each channel its own gain), as a line picked up through the electrodes is.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from eegprep import pop_resample, zapline_plus, zapline_plus_apply
from nemar_process.common import determinism, io, qc
from nemar_process.common import plan as plans
from nemar_process.nemar_floor import linenoise, pipeline, process, steps
from recipe_support import correlated_channels, loaded_fixture, step_of, write_set

HARMONIC_RATE = 500.0


def gains(channels, seed=3):
    return np.random.default_rng(seed).uniform(0.2, 1.5, (channels, 1))


def contaminated(frequencies, amplitude=20.0):
    loaded = loaded_fixture()
    eeg = loaded.eeg
    t = np.arange(eeg["pnts"]) / eeg["srate"]
    for number, frequency in enumerate(frequencies):
        pattern = gains(eeg["data"].shape[0], seed=3 + number)
        eeg["data"] = eeg["data"] + amplitude * pattern * np.sin(2 * np.pi * frequency * t)
    return loaded


def floored(loaded):
    with determinism.pinned_threads():
        return process(loaded)


def after_drift(loaded):
    """The working copy the line-noise step receives, made by the floor's own first four steps."""
    recipe = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    opened = pipeline.open_recording(recipe, loaded)
    work, _ = pipeline.flatline(recipe, opened.work, opened.signal_names)
    work, _ = pipeline.drift(recipe, work)
    return recipe, work, opened.duration


def harmonic_set(tmp_path, with_line=True):
    """Sixteen correlated channels at 500 Hz for 70 s: a 60 Hz line with its second and third
    harmonics, each with its own spatial pattern, or none."""
    samples = int(HARMONIC_RATE * 70)
    t = np.arange(samples) / HARMONIC_RATE
    data = 10.0 * correlated_channels(np.random.default_rng(60), 16, samples)
    if with_line:
        for number, (frequency, amplitude) in enumerate(((60, 20.0), (120, 16.0), (180, 12.0))):
            line = amplitude * np.sin(2 * np.pi * frequency * t + 0.7 * number)
            data = data + gains(16, seed=10 + number) * line
    write_set(tmp_path / "sub-01" / "eeg" / "sub-01_task-x_eeg.set", data, srate=HARMONIC_RATE)
    (recording,) = io.discover(tmp_path)
    return io.load(recording)


@pytest.fixture(scope="module")
def noisy():
    return floored(contaminated((50.0,)))


# ---- the step and what it removes -----------------------------------------------------------------


def test_a_50_hz_line_is_detected_and_removed(noisy):
    step = step_of(noisy.plan, "line_noise")
    assert step.function == "eegprep.zapline_plus"
    assert step.parameters == steps.removal_parameters()
    assert (step.parameters["minfreq"], step.parameters["maxfreq"]) == (47.0, 63.0)
    assert step.parameters["noisefreqs"] is None
    # the added 50 Hz line, and the fixture's own 60 Hz line, each detected and cleaned in that order
    found = step.quality["noiseFrequenciesHz"]
    assert len(found) == 2
    assert abs(found[0] - 50.0) < 0.05
    assert abs(found[1] - 60.0) < 0.05
    assert noisy.line_before[50] > 20.0
    assert noisy.line_after[50] < 1.0
    assert noisy.line_after[60] < noisy.line_before[60]
    assert noisy.metrics["lineNoise"]["removedHz"] == sorted(found)
    assert noisy.plan.rules == ["signal-channels-typed", "locations-usable"]


def test_the_measurement_step_carries_before_after_and_whether_it_was_remeasured(noisy):
    quality = step_of(noisy.plan, "line_noise_measure").quality
    assert quality["remeasured"] is True
    assert quality["removedHz"] == step_of(noisy.plan, "line_noise").quality["noiseFrequenciesHz"]
    assert quality["afterDb"]["50"] < quality["beforeDb"]["50"] - 20.0
    line = noisy.filters["lineNoise"]
    assert line["remeasured"] is True
    assert set(line) == {
        "candidatesHz",
        "powerLineHzDeclared",
        "beforeDb",
        "afterDb",
        "remeasured",
        "zapline",
    }
    assert line["zapline"]["noiseFrequenciesHz"] == quality["removedHz"]


@pytest.mark.parametrize(
    "frequencies",
    [
        pytest.param((60.0,), id="60 Hz"),
        pytest.param((50.0, 60.0), id="50 and 60 Hz"),
    ],
)
def test_each_line_on_the_fixture_drops_by_at_least_ten_decibels(frequencies):
    """Each added line falls by at least 10 dB. What is left of a 60 Hz line at the fixture's 200 Hz is
    the boxcar's: a 60 Hz period is 3.33 samples, and the boxcar's fractional last tap passes about
    -23.4 dB of the line into the smoothed part, which no component touches; a 50 Hz period is 4
    samples and leaves nothing there (``test_the_residual_at_200_hz_is_the_fractional_boxcars``)."""
    result = floored(contaminated(frequencies))
    for frequency in frequencies:
        assert result.line_before[int(frequency)] > 20.0
        assert result.line_after[int(frequency)] < result.line_before[int(frequency)] - 10.0
    found = step_of(result.plan, "line_noise").quality["noiseFrequenciesHz"]
    for frequency in frequencies:
        assert any(abs(f - frequency) < 0.05 for f in found)


def test_the_harmonics_go_with_the_fundamental_without_being_searched(tmp_path):
    """Zapline-plus searches 47 to 63 Hz only, yet the 120 and 180 Hz harmonics fall with 60 Hz:
    its boxcar and its spatial filters span every harmonic below Nyquist."""
    harmonics = (60, 120, 180)
    with determinism.pinned_threads():
        recipe, work, duration = after_drift(harmonic_set(tmp_path))
        before = qc.line_noise_excess(work, harmonics)
        assert pipeline.line_noise_skip(qc.line_noise_excess(work), duration) is None
        work, removed, stored = pipeline.fit_and_apply(recipe, work)
        after = qc.line_noise_excess(work, harmonics)
    # 70 s give an 8 s spectrum window (an eighth of the recording): a bin of about 0.12 Hz
    assert stored is not None
    assert stored["noiseFrequenciesHz"] == removed
    assert len(removed) == 1
    assert abs(removed[0] - 60.0) < 1.0 / stored["spectrumWindowS"]
    for frequency in harmonics:
        was, now = before[frequency], after[frequency]
        assert was is not None
        assert now is not None
        assert was > 15.0, frequency
        assert now < 3.0, (frequency, now)


def test_no_line_noise_is_a_step_that_ran_and_changed_nothing(tmp_path):
    """Nothing detected: the step is recorded with no frequency and no chunk, the samples are the
    same bytes, and the measurement is not made again."""
    with determinism.pinned_threads():
        recipe, work, duration = after_drift(harmonic_set(tmp_path, with_line=False))
        data = work["data"].copy()
        skip = pipeline.line_noise_skip(qc.line_noise_excess(work), duration)
        work, removed, stored = pipeline.fit_and_apply(recipe, work)
    assert skip is None
    assert removed == []
    assert stored is not None
    assert stored["noiseFrequenciesHz"] == [] == stored["stages"]
    assert work["data"].tobytes() == data.tobytes()
    assert step_of(recipe, "line_noise").quality["nChunks"] == []
    whole = floored(harmonic_set(tmp_path / "again", with_line=False))
    assert whole.line_after == whole.line_before
    assert step_of(whole.plan, "line_noise_measure").quality["remeasured"] is False
    assert whole.metrics["lineNoise"]["removedHz"] == []


def test_the_uncontaminated_fixture_has_its_60_hz_line_removed(fixture_result):
    """7.5 dB at 60 Hz: under the 10 dB the band-stops needed, so it was never removed before."""
    assert fixture_result.line_before[60] == pytest.approx(7.4801, abs=1e-3)
    assert fixture_result.line_before[50] == pytest.approx(0.0717, abs=1e-3)
    assert fixture_result.metrics["lineNoise"]["removedHz"] == [60.009765625]
    assert fixture_result.line_after[60] < 1.0
    assert step_of(fixture_result.plan, "line_noise_measure").quality["remeasured"] is True


def test_a_recording_too_slow_to_see_60_hz_is_still_cleaned_at_50():
    """At 128 Hz the 60 Hz neighborhood passes Nyquist (not measurable) and 50 Hz is measurable, so
    Zapline-plus runs; it searches up to Nyquist."""
    loaded = contaminated((50.0,))
    loaded.eeg = pop_resample(loaded.eeg, 128)
    loaded.eeg["data"] = np.asarray(loaded.eeg["data"], dtype=np.float64)
    result = floored(loaded)
    assert result.srate_hz == 128.0
    assert result.line_before[60] is None
    assert result.metrics["lineNoise"]["beforeDb"]["60"] is None
    assert result.plan.has_step("line_noise")
    assert result.line_after[50] < result.line_before[50] - 10.0


# ---- no band-stop, anywhere ------------------------------------------------------------------------


def test_no_band_stop_is_applied(noisy):
    """No notch: no ``pop_eegfiltnew`` step or skip, no filter design in the header (it keeps every
    design it applies under ``etc.eegfiltnew``), no band-stop in ``_filters.json``, and no hole carved
    under the neighbors (a notch left the excess at about -20 dB; Zapline-plus leaves the line bin at
    its neighbors' level)."""
    functions = {step.function for step in noisy.plan.steps}
    functions |= {skip["function"] for skip in noisy.plan.skipped}
    assert "eegprep.pop_eegfiltnew" not in functions
    assert [s.step_id for s in noisy.plan.steps if s.step_id.startswith("line_noise")] == [
        "line_noise_measure",
        "line_noise",
    ]
    assert "eegfiltnew" not in noisy.work["etc"]
    assert "filters" not in noisy.filters["lineNoise"]
    assert "band" not in json.dumps(noisy.filters).lower()
    assert noisy.line_after[50] > -3.0
    assert not hasattr(steps, "BAND_STOP_FUNCTION")
    assert "line_noise_50" not in steps.STEP_ORDER
    assert "line_noise_60" not in steps.STEP_ORDER


def test_the_step_description_names_zapline_plus_and_no_notch(noisy):
    description = steps.DESCRIPTIONS["line_noise"]
    assert "Zapline-plus" in description
    assert "harmonics" in description
    assert "notch" not in description
    assert "band-stop" not in description
    assert step_of(noisy.plan, "line_noise").description == description


# ---- what is stored, and what is applied -----------------------------------------------------------


def test_the_floor_applies_the_stored_filters_which_are_zapline_pluss_own(fixture_result):
    """The floor's samples are the stored factors applied by ``zapline_plus_apply``: the factors
    Zapline-plus fitted, bit for bit, applied as the fit applies them, so on this host the samples are
    the ones it returned while fitting."""
    with determinism.pinned_threads():
        _, work, _ = after_drift(loaded_fixture())
        data = work["data"].copy()
        stored = linenoise.fit(work)
        fitted, report = zapline_plus(copy.deepcopy(work), None, **steps.removal_call())
        applied = linenoise.apply(copy.deepcopy(work), stored)["data"]
        again = zapline_plus_apply(data, {"filters": linenoise.filters_of(stored)})
    assert stored == fixture_result.filters["lineNoise"]["zapline"]
    assert applied.tobytes() == again.tobytes() == fitted["data"].tobytes()
    decoded = [chunk for stage in linenoise.filters_of(stored) for chunk in stage]
    fitted_chunks = [chunk for stage in report["filters"] for chunk in stage]
    for mine, theirs in zip(decoded, fitted_chunks, strict=True):
        assert mine["unmixing"].tobytes() == theirs["unmixing"].tobytes()
        assert mine["mixing"].tobytes() == theirs["mixing"].tobytes()
        assert mine["smoothing_period"] == theirs["smoothing_period"]
        assert (mine["start"], mine["stop"]) == (theirs["start"], theirs["stop"])


def test_each_chunk_stores_two_factors_of_at_most_its_components(fixture_result):
    stored = fixture_result.filters["lineNoise"]["zapline"]
    assert stored["projectorEncoding"] == "lowrank_factors_float64le_base64"
    channels = stored["nChannels"]
    for entry in stored["stages"]:
        for chunk in entry["chunks"]:
            removed, rank = chunk["componentsRemoved"], chunk["factorComponents"]
            assert 0 < removed <= round(channels / 5)
            assert 0 < rank <= removed
            assert linenoise.decoded(chunk["unmixing"], rank, channels).shape == (rank, channels)
            assert linenoise.decoded(chunk["mixing"], channels, rank).shape == (channels, rank)
            assert len(chunk["unmixing"]) == 4 * ((8 * rank * channels + 2) // 3)


def stored_by_hand(unmixing, mixing):
    """Filters over 3 channels and 400 samples: a first chunk that removes nothing and a second that
    removes one component with the factors given."""
    return {
        "function": steps.ZAPLINE_FUNCTION,
        "apply": steps.ZAPLINE_APPLY_FUNCTION,
        "projectorEncoding": steps.ZAPLINE_PROJECTOR_ENCODING,
        "nChannels": 3,
        "nSamples": 400,
        "spectrumWindowS": 1.0,
        "noiseFrequenciesHz": [50.0],
        "extraPassDb": 3.0,
        "excessDbBeforeExtraPass": [1.0],
        "excessDbFinal": [1.0],
        "stages": [
            {
                "frequencyHz": 50.0,
                "pass": 1,
                **dict.fromkeys(linenoise.ANALYTICS),
                "chunks": [
                    {
                        "start": 0,
                        "stop": 200,
                        "noisePeakHz": 50.0,
                        "smoothingPeriod": 5.0,
                        "componentsRemoved": 0,
                        "foundNoise": False,
                        "factorComponents": 0,
                        "unmixing": None,
                        "mixing": None,
                    },
                    {
                        "start": 200,
                        "stop": 400,
                        "noisePeakHz": 50.0,
                        "smoothingPeriod": 5.0,
                        "componentsRemoved": 1,
                        "foundNoise": True,
                        "factorComponents": 1,
                        "unmixing": linenoise.encoded(unmixing),
                        "mixing": linenoise.encoded(mixing),
                    },
                ],
            }
        ],
    }


def test_a_chunk_that_removes_nothing_stores_no_factors_and_leaves_its_samples():
    """A stored chunk with no component is read as Zapline-plus reports one: no factors, its samples
    unchanged; a chunk with factors is applied through them."""
    unmixing, mixing = np.array([[0.5, 0.0, 0.0]]), np.array([[1.0], [0.0], [0.0]])
    stored = stored_by_hand(unmixing, mixing)
    (stage,) = linenoise.filters_of(stored)
    # both chunks, the one that removes nothing and the one that removes a component, carry the
    # factors and nothing else: no `projector` key, which #1061's merge dropped from the report
    chunk_keys = {
        "start",
        "stop",
        "noise_peak",
        "smoothing_period",
        "n_removed",
        "unmixing",
        "mixing",
    }
    assert set(stage[0]) == set(stage[1]) == chunk_keys
    assert (stage[0]["unmixing"], stage[0]["mixing"]) == (None, None)
    assert stage[1]["unmixing"].tobytes() == unmixing.tobytes()
    assert stage[1]["mixing"].tobytes() == mixing.tobytes()
    data = np.random.default_rng(5).standard_normal((3, 400))
    applied = linenoise.apply({"data": data.copy()}, stored)["data"]
    assert applied[:, :200].tobytes() == data[:, :200].tobytes()
    assert not np.array_equal(applied[0, 200:], data[0, 200:])
    # a channel the factors do not reach only loses its residual's mean (ZapLine centers the residual)
    shift = applied[1:, 200:] - data[1:, 200:]
    assert np.ptp(shift, axis=1) == pytest.approx([0.0, 0.0], abs=1e-12)


def staged(stages, frequencies=(50.0, 60.0), extra=3.0, before=None, final=None):
    """Filters over 3 channels and 400 samples with the stages given as ``(frequency, pass)``, each one
    chunk that removed nothing, and one excess value per frequency unless given."""
    count = len(frequencies)
    return {
        "function": steps.ZAPLINE_FUNCTION,
        "apply": steps.ZAPLINE_APPLY_FUNCTION,
        "projectorEncoding": steps.ZAPLINE_PROJECTOR_ENCODING,
        "nChannels": 3,
        "nSamples": 400,
        "spectrumWindowS": 1.0,
        "noiseFrequenciesHz": list(frequencies),
        "extraPassDb": extra,
        "excessDbBeforeExtraPass": [4.0] * count if before is None else before,
        "excessDbFinal": [2.0] * count if final is None else final,
        "stages": [
            {
                "frequencyHz": frequency,
                "pass": passed,
                **dict.fromkeys(linenoise.ANALYTICS),
                "chunks": [
                    {
                        "start": 0,
                        "stop": 400,
                        "noisePeakHz": frequency,
                        "smoothingPeriod": 5.0,
                        "componentsRemoved": 0,
                        "foundNoise": True,
                        "factorComponents": 0,
                        "unmixing": None,
                        "mixing": None,
                    }
                ],
            }
            for frequency, passed in stages
        ],
    }


def test_stages_in_their_order_are_read():
    stages = linenoise.filters_of(staged([(50.0, 1), (60.0, 1), (50.0, 2), (60.0, 2)]))
    assert len(stages) == 4
    assert len(linenoise.filters_of(staged([(50.0, 1), (60.0, 1), (60.0, 2)]))) == 3
    assert linenoise.filters_of(staged([], frequencies=())) == []


@pytest.mark.parametrize(
    ("stored", "match"),
    [
        pytest.param(
            staged([(50.0, 1), (60.0, 2), (60.0, 1)]),
            "cleaned ones",
            id="a pass-2 stage before a pass-1 stage",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 1), (60.0, 2), (60.0, 2)]),
            "extra pass",
            id="the same frequency extra-passed twice",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 1), (55.0, 2)]),
            "extra pass",
            id="an extra pass on a frequency never cleaned",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 1), (60.0, 2), (50.0, 2)]),
            "extra pass",
            id="extra passes out of the frequencies' order",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 1), (60.0, 2)], extra=None),
            "threshold",
            id="extraPassDb null with a pass-2 stage",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 1)], final=[2.0]),
            "one value per frequency",
            id="an excess list of the wrong length",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 1)], before=[4.0, float("nan")]),
            "number or null",
            id="an excess that is not a number",
        ),
        pytest.param(
            staged([(50.0, True), (60.0, 1)]),
            "pass is 1 or 2",
            id="pass given as True",
        ),
        pytest.param(
            staged([(50.0, 1), (60.0, 3)]),
            "pass is 1 or 2",
            id="a third pass",
        ),
        pytest.param(
            staged([(50.0, 1), (50.0, 1)], frequencies=(50.0, 50.0)),
            "cleaned ones",
            id="a frequency cleaned twice in its own pass",
        ),
    ],
)
def test_stages_out_of_their_order_or_count_are_refused(stored, match):
    with pytest.raises(ValueError, match=match):
        linenoise.filters_of(stored)


@pytest.mark.parametrize(
    "encoding",
    ["float64le_rowmajor_base64", "rank_factors_float64le_base64", "", None, 7],
)
def test_an_encoding_this_layer_does_not_read_is_refused(encoding):
    stored = stored_by_hand(np.array([[0.5, 0.0, 0.0]]), np.array([[1.0], [0.0], [0.0]]))
    stored["projectorEncoding"] = encoding
    with pytest.raises(ValueError, match="encoding"):
        linenoise.filters_of(stored)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda s: s.update(nSamples=s["nSamples"] + 1), id="other samples"),
        pytest.param(lambda s: s["stages"][0]["chunks"][0].update(stop=1), id="a gap"),
        pytest.param(lambda s: s["stages"][0]["chunks"].pop(), id="a chunk missing"),
        pytest.param(lambda s: s["stages"][0]["chunks"][0].update(unmixing="AAAA"), id="a factor"),
        pytest.param(
            lambda s: s["stages"][0]["chunks"][0].update(componentsRemoved=0),
            id="factors where nothing was removed",
        ),
        pytest.param(
            lambda s: s["stages"][0]["chunks"][0].update(
                factorComponents=s["stages"][0]["chunks"][0]["componentsRemoved"] + 1
            ),
            id="more factor components than removed",
        ),
        pytest.param(
            lambda s: s["stages"][0]["chunks"][0].update(projector=None), id="an extra key"
        ),
        pytest.param(lambda s: s.update(noiseFrequenciesHz=[50.0]), id="the frequencies"),
        pytest.param(lambda s: s.update(apply="eegprep.pop_eegfiltnew"), id="another apply"),
        pytest.param(lambda s: s.update(projectorEncoding="factors"), id="another encoding"),
        pytest.param(lambda s: s["stages"][0].pop("chunks"), id="a missing key"),
    ],
)
def test_stored_filters_that_are_not_of_their_format_are_refused(fixture_result, change):
    stored = copy.deepcopy(fixture_result.filters["lineNoise"]["zapline"])
    change(stored)
    with pytest.raises(ValueError):
        linenoise.filters_of(stored)


def test_filters_for_another_copy_are_refused(fixture_result):
    stored = fixture_result.filters["lineNoise"]["zapline"]
    work = {"data": np.zeros((stored["nChannels"] - 1, stored["nSamples"]))}
    with pytest.raises(ValueError, match="another copy"):
        linenoise.apply(work, stored)


def test_two_fits_store_the_same_bytes():
    with determinism.pinned_threads():
        _, work, _ = after_drift(contaminated((50.0,)))
        first = linenoise.fit(copy.deepcopy(work))
        second = linenoise.fit(copy.deepcopy(work))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# ---- what ZapLine leaves, pinned as it is today -------------------------------------------------------


def boxcar_gain(rate: float, frequency: float, period: float) -> float:
    """The gain at ``frequency`` of ZapLine's boxcar of ``period`` samples: taps ``[1, ..., 1,
    period - floor(period)] / period`` (``zapline_plus_apply``'s docstring). Zero at the line and its
    harmonics only when the period is a whole number of samples."""
    whole = int(np.floor(period))
    taps = np.r_[np.ones(whole), period - whole] / period
    phase = np.exp(-2j * np.pi * frequency / rate * np.arange(taps.size))
    return float(abs(np.sum(taps * phase)))


def line_amplitude(data, rate, frequency):
    """Each channel's amplitude of a sinusoid at ``frequency``, by least squares, averaged."""
    time = np.arange(data.shape[1]) / rate
    basis = np.vstack([np.sin(2 * np.pi * frequency * time), np.cos(2 * np.pi * frequency * time)])
    coefficients, *_ = np.linalg.lstsq(basis.T, np.asarray(data).T, rcond=None)
    return float(np.hypot(*coefficients).mean())


def test_the_residual_at_200_hz_is_the_fractional_boxcars_and_the_extra_pass_takes_most_of_it():
    """The fixture (200 Hz) with a 60 Hz line of the same gain on every channel added (26.4 dB).

    Zapline-plus's own cleaning leaves 8.6 dB, and the line's amplitude falls by exactly the boxcar's
    gain at 60 Hz for a period of 3.33 samples, -23.4 dB: what stays is what the boxcar's fractional
    last tap passed into the smoothed part, which no component touches (a 50 Hz period is 4 samples
    there, and the boxcar passes none of a 50 Hz line). Its excess is still above ``extra_pass_db``
    (14.7 dB by Zapline-plus's measure), so the floor's extra pass fits and cleans 60 Hz once more: the
    amplitude falls by about the boxcar's gain again, -48.2 dB in all, and the excess ends at 1.3 dB
    (2.0 by Zapline-plus's measure). Pinned as it is today."""
    loaded = loaded_fixture()
    eeg = loaded.eeg
    time = np.arange(eeg["pnts"]) / eeg["srate"]
    eeg["data"] = eeg["data"] + 20.0 * np.sin(2 * np.pi * 60.0 * time)
    with determinism.pinned_threads():
        _, work, _ = after_drift(loaded)
        before = work["data"].copy()
        line_before = qc.line_noise_excess(work)[60]
        one, _ = zapline_plus(copy.deepcopy(work), None, minfreq=47.0, maxfreq=63.0)
        stored = linenoise.fit(work)
        after = linenoise.apply(work, stored)["data"]
        line_after = qc.line_noise_excess({**work, "data": after})[60]
    amplitude = line_amplitude(before, 200.0, 60.0)
    assert line_before == pytest.approx(26.39, abs=0.05)
    # Zapline-plus's own cleaning, one stage: the boxcar's share stays
    assert qc.line_noise_excess(one)[60] == pytest.approx(8.59, abs=0.05)
    first, second = stored["stages"]
    assert (first["pass"], second["pass"]) == (1, 2)
    assert first["frequencyHz"] == second["frequencyHz"] == 60.009765625
    gains = [
        20 * np.log10(boxcar_gain(200.0, 60.0, chunk["smoothingPeriod"]))
        for stage in (first, second)
        for chunk in stage["chunks"]
    ]
    assert all(g == pytest.approx(-23.4, abs=0.1) for g in gains)
    kept_once = 20 * np.log10(line_amplitude(one["data"], 200.0, 60.0) / amplitude)
    assert kept_once == pytest.approx(-23.4, abs=0.3)
    # the floor, with its extra pass: about the boxcar's gain twice
    assert stored["extraPassDb"] == 3.0
    assert stored["excessDbBeforeExtraPass"] == [pytest.approx(14.73, abs=0.05)]
    assert stored["excessDbFinal"] == [pytest.approx(1.98, abs=0.05)]
    kept = 20 * np.log10(line_amplitude(after, 200.0, 60.0) / amplitude)
    assert kept == pytest.approx(-48.2, abs=0.3)
    assert line_after == pytest.approx(1.30, abs=0.05)
    assert boxcar_gain(200.0, 50.0, 4.0) < 1e-12


def test_a_line_left_after_the_extra_pass_is_a_recorded_value(tmp_path):
    """60 Hz at 128 Hz (a period of 2.13 samples, the boxcar passing the line at -20.4 dB), one gain on
    every channel: after the extra pass 4.0 dB are left, above ``extra_pass_db``. The floor cannot
    measure 60 Hz there (its neighborhood passes Nyquist), so the line would be silent but for
    Zapline-plus's own measure, which the floor records: in ``_qc.json`` (``lineNoise.zapline``), in the
    step's measurements and as the recipe metric ``lineNoiseResidualDb``."""
    from floor_replay_support import _line_at_128_hz

    (recording,) = io.discover(_line_at_128_hz(tmp_path / "dataset"))
    result = floored(io.load(recording))
    assert result.line_before[60] is None
    line = result.metrics["lineNoise"]["zapline"]
    assert line["extraPassDb"] == 3.0
    assert line["frequenciesHz"] == [60.0]
    assert line["excessDbBeforeExtraPass"] == [pytest.approx(22.06, abs=0.05)]
    assert line["excessDbFinal"] == [pytest.approx(4.0, abs=0.05)]
    quality = step_of(result.plan, "line_noise").quality
    assert quality["stagePasses"] == [1, 2]
    assert quality["excessDbFinal"] == line["excessDbFinal"]
    from nemar_process.nemar_floor import outputs

    assert outputs.metric_values(result)["lineNoiseResidualDb"] == pytest.approx(4.0, abs=0.05)


def test_no_line_left_after_cleaning_is_a_residual_of_its_own_and_none_cleaned_is_null(
    fixture_result,
):
    """The fixture's line ends at 2.5 dB by Zapline-plus's measure, under the threshold, so no extra
    pass ran; a recording with nothing cleaned has no residual (null), never zero."""
    from nemar_process.nemar_floor import outputs

    line = fixture_result.metrics["lineNoise"]["zapline"]
    assert line["excessDbBeforeExtraPass"] == line["excessDbFinal"]
    assert line["excessDbFinal"][0] < 3.0
    assert [s["pass"] for s in fixture_result.filters["lineNoise"]["zapline"]["stages"]] == [1]
    assert outputs.metric_values(fixture_result)["lineNoiseResidualDb"] == round(
        line["excessDbFinal"][0], 3
    )


def test_harmonics_with_their_own_topographies_at_eight_channels(tmp_path):
    """Eight channels at 500 Hz with a 60 Hz line and its 120 and 180 Hz harmonics. When the three
    share one spatial pattern, one component per chunk takes all three out. When each has its own,
    Zapline-plus may remove at most round(8 / 5) = 2 components a chunk: its own cleaning gives both to
    the harmonics and leaves the fundamental (24.4 dB before, 25.3 after); the floor's extra pass, run
    because 60 Hz is still above 3 dB, removes one more component at 60 Hz and the fundamental falls
    to 1.0 dB. Pinned as it is today."""
    rate, samples = 500.0, 500 * 70
    time = np.arange(samples) / rate

    def cleaned(directory, shared):
        data = 10.0 * correlated_channels(np.random.default_rng(90), 8, samples)
        for number, (frequency, amplitude) in enumerate(((60, 20.0), (120, 16.0), (180, 12.0))):
            seed = 100 if shared else 100 + number
            pattern = np.random.default_rng(seed).uniform(0.2, 1.5, (8, 1))
            data = data + pattern * amplitude * np.sin(2 * np.pi * frequency * time + 0.7 * number)
        write_set(directory / "sub-01" / "eeg" / "sub-01_task-x_eeg.set", data, srate=rate)
        (recording,) = io.discover(directory)
        with determinism.pinned_threads():
            recipe, work, _ = after_drift(io.load(recording))
            before = qc.line_noise_excess(work, (60, 120, 180))
            alone, _ = zapline_plus(copy.deepcopy(work), None, minfreq=47.0, maxfreq=63.0)
            work, found, stored = pipeline.fit_and_apply(recipe, work)
            after = qc.line_noise_excess(work, (60, 120, 180))
        removed = [[c["componentsRemoved"] for c in e["chunks"]] for e in stored["stages"]]
        return before, qc.line_noise_excess(alone, (60, 120, 180)), after, found, removed

    before, _, after, found, removed = cleaned(tmp_path / "shared", True)
    assert len(found) == 1
    assert removed == [[1]]
    for frequency in (60, 120, 180):
        was, now = before[frequency], after[frequency]
        assert was is not None
        assert now is not None
        assert was > 19.0
        assert now < 1.5

    before, alone, after, found, removed = cleaned(tmp_path / "distinct", False)
    assert len(found) == 1
    assert removed == [[2], [1]]
    assert before[60] == pytest.approx(24.4, abs=0.1)
    assert alone[60] == pytest.approx(25.3, abs=0.1)
    assert after[60] == pytest.approx(1.0, abs=0.1)
    for frequency in (120, 180):
        now = after[frequency]
        assert now is not None
        assert now < 1.5
