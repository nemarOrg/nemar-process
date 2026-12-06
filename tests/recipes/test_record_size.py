"""The floor's record carries its decisions inline, so it grows with the channels and the bad windows.

Every record here is written by the floor's own writer from the fixture's real result, widened: its
channels all judged bad on the noise criterion (the longest description a row can have), the bad-channel
step naming all of them twice, the QC's per-channel amplitudes for all of them, and a sample mask on a
longer grid. Nothing in the writer is replaced: the files and the record are what ``write_product`` writes
for such a result.

* The bound (owner, 2026-12-01): at 256 channels and 1,000 bad windows on a four-hour grid at 1,000 Hz
  (eight-digit sample indices) the channel table, the windows and the rest of the record are at most
  256 KB. It is measured with the fixture's own Zapline-plus filters (21 channels, 4 chunks); a real
  four-hour 256-channel recording adds its filters (about 2.7 MB at 4 components a chunk), so the
  record as a whole is held to the 4 MiB limit below and not to 256 KB.
* Zapline-plus's filters (``_filters.json``, carried inline since 1.0.0-b3, nemarOrg/nemar-process#142)
  grow with the chunks, the channels and the components each chunk removes: each chunk's two factors
  are ``2 * C * k`` float64 as base64 (``nemar_floor/linenoise.py``), 21,848 bytes at 256 channels and 4
  components. The tests below write such filters through the writer beside a long recording's windows
  and state the envelope at 19, 32, 64, 128 and 256 channels, at 4 components and at Zapline-plus's
  cap of a fifth of the channels. A recording past it fails ``too_large`` at ``record`` like any other,
  with no file left and no new path.
* The envelope: the writer refuses a record over ``records.RECORDING_RECORD_BYTES_LIMIT`` (4 MiB,
  nemar-cli's ``QUALITY_RECORD_MAX_BYTES``) as ``too_large`` at ``record`` with ``record_too_large``,
  and leaves none of the recording's files. The most bad windows ``clean_windows`` can give is a removed
  window every third offset: its windows are ``window_len`` long and start every
  ``window_len * (1 - window_overlap)`` (1 s and 0.34 s), removed windows two offsets apart overlap and
  merge, and three apart leave a gap, so a maximal run starts every 1.02 s. The longest recording the Zarr
  input reads is ``DEFAULT_MAX_BYTES / PEAK_BYTES_PER_SAMPLE`` channel-samples (2 GiB at 24 bytes,
  89,478,485). At that length and that pattern the run count is the samples over three steps, so the
  record grows as the channels times the rate shrink: at 250 Hz it fits with four channels and is
  refused with three.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import itertools

import numpy as np
import pytest
from eegprep import clean_windows
from eegprep_lean.recording import PEAK_BYTES_PER_SAMPLE
from nemar_process.common import files, records, zarr_input
from nemar_process.common.errors import TOO_LARGE, RecordingError
from nemar_process.nemar_floor import outputs, steps


def widened(result, n_channels: int, mask: np.ndarray, rate_hz: float):
    """The fixture's result with ``n_channels`` channels judged bad and ``mask`` at ``rate_hz``."""
    names = ["EEG{:03d}-REF".format(index) for index in range(n_channels)]
    plan = copy.deepcopy(result.plan)
    for step in plan.steps:
        if step.step_id == "bad_channels":
            step.quality = {
                **step.quality,
                "removedChannels": list(names),
                "noiseOnlyChannels": list(names),
            }
    metrics = copy.deepcopy(result.metrics)
    metrics["robustAmplitude"]["names"] = list(names)
    metrics["robustAmplitude"]["values"] = [123.4567] * n_channels
    return dataclasses.replace(
        result,
        plan=plan,
        work={**result.work, "pnts": int(mask.size)},
        all_names=names,
        all_types=["EEG"] * n_channels,
        signal_indices=list(range(n_channels)),
        signal_names=names,
        kept_after_flatline=np.ones(n_channels, dtype=bool),
        kept_final=np.zeros(n_channels, dtype=bool),
        noise_only=np.ones(n_channels, dtype=bool),
        not_assessed=np.zeros(n_channels, dtype=bool),
        sample_mask=mask,
        metrics=metrics,
        srate_hz=rate_hz,
    )


def write(result, directory):
    from nemar_process.common import io
    from recipe_support import DATASET, loaded_fixture, make_context

    (recording,) = io.discover(DATASET)
    return outputs.write_product(
        recording, make_context(), directory, result, loaded_fixture().inputs
    )


def carried(record):
    by_role = {
        entry["role"]: entry["location"] for entry in record["extensions"]["nemar"]["outputs"]
    }
    blocks = {
        target["location"]: target["data"]
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData"
    }
    return {role: blocks[location] for role, location in by_role.items() if location in blocks}


def test_the_record_at_256_channels_and_1000_bad_windows_is_within_256_kb(fixture_result, tmp_path):
    rate, n_samples, n_windows = 1_000.0, 4 * 3600 * 1_000, 1_000
    mask = np.ones(n_samples, dtype=bool)
    stride = n_samples // n_windows
    for index in range(n_windows):
        start = index * stride + 1
        mask[start : start + stride // 2] = False
    product = write(widened(fixture_result, 256, mask, rate), tmp_path)
    size = records.size_of(product.record)
    assert size == (tmp_path / product.record_path).stat().st_size
    blocks = carried(product.record)
    # the widened decisions are the ones carried: every channel, every window
    assert blocks["channels.tsv"].count("\n") == 1 + 256
    assert blocks["samplemask.tsv"].count("\n") == 1 + n_windows
    assert size <= 256 * 1024, size


# ---- the envelope ---------------------------------------------------------------------------------------


def window_geometry(rate_hz: float) -> tuple[int, int]:
    """The window length and the step between window starts, in samples, that ``clean_windows`` uses with
    the floor's parameters (its defaults, which the floor does not override)."""
    assert "window_len" not in steps.WINDOWS_CALL
    assert "window_overlap" not in steps.WINDOWS_CALL
    defaults = inspect.signature(clean_windows).parameters
    length = defaults["window_len"].default * rate_hz
    step = length * (1.0 - defaults["window_overlap"].default)
    assert (length, round(step, 9)) == (rate_hz, round(0.34 * rate_hz, 9))
    return int(length), int(step)


def worst_mask(n_samples: int, rate_hz: float) -> np.ndarray:
    """The most maximal runs ``clean_windows`` can leave: a removed window every third offset (two apart
    they overlap and merge into one run)."""
    length, step = window_geometry(rate_hz)
    assert 2 * step < length < 3 * step
    mask = np.ones(n_samples, dtype=bool)
    for start in range(0, n_samples - length + 1, 3 * step):
        mask[start : start + length] = False
    return mask


LONGEST = zarr_input.DEFAULT_MAX_BYTES // PEAK_BYTES_PER_SAMPLE


def test_the_longest_zarr_read_is_the_read_limit_over_the_peak_bytes():
    assert LONGEST == 89_478_485


@pytest.mark.parametrize(("n_channels", "rate_hz"), [(4, 250.0), (8, 128.0)])
def test_the_worst_windows_at_the_longest_read_fit_within_the_limit(
    fixture_result, tmp_path, n_channels, rate_hz
):
    mask = worst_mask(LONGEST // n_channels, rate_hz)
    product = write(widened(fixture_result, n_channels, mask, rate_hz), tmp_path)
    size = records.size_of(product.record)
    assert size <= records.RECORDING_RECORD_BYTES_LIMIT, size
    runs = carried(product.record)["samplemask.tsv"].count("\n") - 1
    assert runs == len(range(0, mask.size - int(rate_hz) + 1, 3 * window_geometry(rate_hz)[1]))


@pytest.mark.parametrize(("n_channels", "rate_hz"), [(3, 250.0), (1, 100.0)])
def test_a_record_over_the_limit_fails_the_recording_and_leaves_nothing(
    fixture_result, tmp_path, n_channels, rate_hz
):
    mask = worst_mask(LONGEST // n_channels, rate_hz)
    with pytest.raises(RecordingError) as caught:
        write(widened(fixture_result, n_channels, mask, rate_hz), tmp_path)
    assert (caught.value.code, caught.value.step, caught.value.detail) == (
        TOO_LARGE,
        "record",
        records.RECORD_TOO_LARGE,
    )
    assert caught.value.status == "failed"
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_the_limit_is_four_mebibytes_and_the_writer_measures_what_it_writes(
    fixture_result, tmp_path
):
    assert records.RECORDING_RECORD_BYTES_LIMIT == 4 * 1024 * 1024
    product = write(fixture_result, tmp_path)
    assert records.size_of(product.record) == (tmp_path / product.record_path).stat().st_size
    assert records.size_of(product.record) == len(files.json_text(product.record).encode("utf-8"))


# ---- Zapline-plus's filters -------------------------------------------------------------------------


def with_filters(
    result, n_channels: int, n_chunks: int, removed: int = 4, extra_pass: bool = False
):
    """``result`` with Zapline-plus filters of ``n_chunks`` chunks over ``n_channels`` channels, each
    removing ``removed`` components, in the stored form (``linenoise.fit``), with random factors (which
    base64 cannot shorten) and the line-noise step's measurements read from them. With ``extra_pass``
    the chunks are split between the first round's stage and the second's, as when the floor keeps
    two rounds."""
    from nemar_process.nemar_floor import linenoise

    rng = np.random.default_rng(142)
    stop = int(result.work["pnts"])

    def chunks_of(count):
        bounds = np.linspace(0, stop, count + 1).astype(int)
        return [
            {
                "start": int(start),
                "stop": int(end),
                "noisePeakHz": 60.009765625,
                "smoothingPeriod": 16.661096542663,
                "componentsRemoved": removed,
                "foundNoise": True,
                "factorComponents": removed,
                "unmixing": linenoise.encoded(rng.standard_normal((removed, n_channels))),
                "mixing": linenoise.encoded(rng.standard_normal((n_channels, removed))),
            }
            for start, end in itertools.pairwise(bounds)
        ]

    stored = copy.deepcopy(result.filters["lineNoise"]["zapline"])
    stored.update(nChannels=n_channels, nSamples=stop)
    (own,) = stored["stages"]
    if extra_pass:
        second = n_chunks // 2
        stored["stages"] = [
            {**own, "chunks": chunks_of(n_chunks - second)},
            {**own, "round": 2, "chunks": chunks_of(second)},
        ]
    else:
        stored["stages"] = [{**own, "chunks": chunks_of(n_chunks)}]
    linenoise.filters_of(stored)  # of its format: what replay would apply
    plan = copy.deepcopy(result.plan)
    for step in plan.steps:
        if step.step_id == "line_noise":
            step.quality = {
                **step.quality,
                **linenoise.chunk_counts(stored),
                "roundsFitted": len(stored["stages"]),
                "roundsKept": len(stored["stages"]),
            }
    filters = copy.deepcopy(result.filters)
    filters["lineNoise"].update(
        zapline=stored, roundsFitted=len(stored["stages"]), roundsKept=len(stored["stages"])
    )
    return dataclasses.replace(result, plan=plan, filters=filters)


def four_hours(fixture_result, n_channels: int):
    rate, n_samples, n_windows = 1_000.0, 4 * 3600 * 1_000, 1_000
    mask = np.ones(n_samples, dtype=bool)
    stride = n_samples // n_windows
    for index in range(n_windows):
        start = index * stride + 1
        mask[start : start + stride // 2] = False
    return widened(fixture_result, n_channels, mask, rate)


def factor_bytes(n_channels: int, removed: int) -> int:
    """What one chunk's two factors are as base64 text."""
    raw = 8 * n_channels * removed
    return 2 * (4 * ((raw + 2) // 3))


@pytest.mark.parametrize(
    ("n_channels", "removed", "fits", "refused"),
    [
        # where the record at the next chunk is within a few hundred bytes of the limit (since
        # 1.0.0-b5: 216 bytes under it at 2,032 chunks of 19 channels on macOS arm64 and over it on
        # Linux x86-64, whose record is a little longer; and the 557 bytes the list of rounds, its
        # detail and the engine's tolerance added put 914 chunks of 32 channels 70 bytes under it and
        # 226 of 64 channels 90 under it), the envelope held on every host skips that chunk
        pytest.param(19, 4, 2031, 2033, id="19 channels, 4 components: 2,031 chunks"),
        pytest.param(32, 4, 1310, 1311, id="32 channels, 4 components: 1,310 chunks"),
        pytest.param(32, 6, 913, 915, id="32 channels, the cap of 6: 913 chunks"),
        pytest.param(64, 4, 699, 700, id="64 channels, 4 components: 699 chunks"),
        pytest.param(64, 13, 225, 227, id="64 channels, the cap of 13: 225 chunks"),
        pytest.param(128, 4, 361, 362, id="128 channels, 4 components: 361 chunks"),
        pytest.param(128, 26, 57, 58, id="128 channels, the cap of 26: 57 chunks"),
        pytest.param(256, 4, 182, 183, id="256 channels, 4 components: 182 chunks"),
        pytest.param(256, 51, 14, 15, id="256 channels, the cap of 51: 14 chunks"),
    ],
)
def test_the_chunks_of_filters_that_fit_beside_a_long_recordings_windows(
    fixture_result, tmp_path, n_channels, removed, fits, refused
):
    """Zapline-plus makes about one chunk a minute or two and removed 2 to 5 components a chunk on the
    synthetic recordings measured (at most a fifth of the channels): at 4 components the record holds
    about 3 to 6 hours of filters at 256 channels and 6 to 12 at 128; a recording whose every chunk
    removes the cap holds about 14 to 28 minutes at 256 channels."""
    base = four_hours(fixture_result, n_channels)
    product = write(with_filters(base, n_channels, fits, removed), tmp_path / "fits")
    size = records.size_of(product.record)
    assert size <= records.RECORDING_RECORD_BYTES_LIMIT, size
    assert carried(product.record)["filters.json"].count('"unmixing"') == fits
    with pytest.raises(RecordingError) as caught:
        write(with_filters(base, n_channels, refused, removed), tmp_path / "refused")
    assert (caught.value.code, caught.value.step, caught.value.detail) == (
        TOO_LARGE,
        "record",
        records.RECORD_TOO_LARGE,
    )
    assert [path for path in (tmp_path / "refused").rglob("*") if path.is_file()] == []


def test_each_chunk_adds_its_two_factors_and_a_few_hundred_bytes(fixture_result, tmp_path):
    base = four_hours(fixture_result, 128)
    one = records.size_of(write(with_filters(base, 128, 1), tmp_path / "one").record)
    eleven = records.size_of(write(with_filters(base, 128, 11), tmp_path / "eleven").record)
    per_chunk = (eleven - one) / 10
    assert factor_bytes(128, 4) < per_chunk < factor_bytes(128, 4) + 600, per_chunk


def test_an_hours_filters_fit_six_times_over_and_four_hours_fit_the_limit_only(
    fixture_result, tmp_path
):
    """About 30 chunks an hour at 256 channels and 4 components: an hour's filters add about 0.66 MB
    to the record, under a sixth of the limit; four hours' (120 chunks) about 2.7 MB, past the 256 KB
    the rest of the record is held to and within the 4 MiB limit."""
    base = four_hours(fixture_result, 256)
    bare = records.size_of(write(base, tmp_path / "bare").record)
    hour = records.size_of(write(with_filters(base, 256, 30), tmp_path / "hour").record)
    four = records.size_of(write(with_filters(base, 256, 120), tmp_path / "four").record)
    assert bare <= 256 * 1024, bare
    assert (hour - bare) * 6 <= records.RECORDING_RECORD_BYTES_LIMIT, hour - bare
    assert 256 * 1024 < four <= records.RECORDING_RECORD_BYTES_LIMIT, four


def test_an_extra_pass_counts_its_chunks_like_the_first(fixture_result, tmp_path):
    """Two kept rounds store two stages: the envelope above is in chunk filters, whichever stage
    holds them, so 182 at 256 channels and 4 components fit split between the two as well."""
    base = four_hours(fixture_result, 256)
    product = write(with_filters(base, 256, 182, extra_pass=True), tmp_path / "fits")
    assert records.size_of(product.record) <= records.RECORDING_RECORD_BYTES_LIMIT
    assert carried(product.record)["filters.json"].count('"round": 2') == 1
    with pytest.raises(RecordingError):
        write(with_filters(base, 256, 183, extra_pass=True), tmp_path / "refused")
