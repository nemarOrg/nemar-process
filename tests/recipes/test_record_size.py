"""The floor's record carries its decisions inline, so it grows with the channels and the bad windows.

Every record here is written by the floor's own writer from the fixture's real result, widened: its
channels all judged bad on the noise criterion (the longest description a row can have), the bad-channel
step naming all of them twice, the QC's per-channel amplitudes for all of them, and a sample mask on a
longer grid. Nothing in the writer is replaced: the files and the record are what ``write_product`` writes
for such a result.

* The bound (owner, 2026-12-01): at 256 channels and 1,000 bad windows on a four-hour grid at 1,000 Hz
  (eight-digit sample indices) the record is at most 256 KB.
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
