"""The floor's record carries its decisions inline, so it grows with the channels and the bad windows.

The bound (owner, 2026-12-01): at 256 channels and 1,000 bad windows the record is at most 256 KB
(``records.RECORD_BYTES_LIMIT``). The record is written by the floor's own writer from the fixture's
real result, widened to that size: 256 signal channels, every one judged bad on the noise criterion
(the longest description a row can have), the bad-channel step naming all of them twice, the QC's
per-channel amplitudes for all of them, and 1,000 bad windows on a four-hour grid at 1,000 Hz, so the
sample indices have eight digits. Nothing in the writer is replaced: the files and the record are
what ``write_product`` writes for such a result.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
from nemar_process.common import files, records
from nemar_process.nemar_floor import outputs

N_CHANNELS = 256
N_WINDOWS = 1_000
RATE_HZ = 1_000.0
N_SAMPLES = int(4 * 3600 * RATE_HZ)


def widened(result):
    """The fixture's result with 256 channels judged bad and 1,000 bad windows on a long grid."""
    names = ["EEG{:03d}-REF".format(index) for index in range(N_CHANNELS)]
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
    metrics["robustAmplitude"]["values"] = [123.4567] * N_CHANNELS
    mask = np.ones(N_SAMPLES, dtype=bool)
    stride = N_SAMPLES // N_WINDOWS
    for index in range(N_WINDOWS):
        start = index * stride + 1
        mask[start : start + stride // 2] = False
    return dataclasses.replace(
        result,
        plan=plan,
        work={**result.work, "pnts": N_SAMPLES},
        all_names=names,
        all_types=["EEG"] * N_CHANNELS,
        signal_indices=list(range(N_CHANNELS)),
        signal_names=names,
        kept_after_flatline=np.ones(N_CHANNELS, dtype=bool),
        kept_final=np.zeros(N_CHANNELS, dtype=bool),
        noise_only=np.ones(N_CHANNELS, dtype=bool),
        not_assessed=np.zeros(N_CHANNELS, dtype=bool),
        sample_mask=mask,
        metrics=metrics,
        srate_hz=RATE_HZ,
    )


def test_the_record_at_256_channels_and_1000_bad_windows_is_within_256_kb(fixture_result, tmp_path):
    from nemar_process.common import io
    from recipe_support import DATASET, loaded_fixture, make_context

    (recording,) = io.discover(DATASET)
    result = widened(fixture_result)
    product = outputs.write_product(
        recording, make_context(), tmp_path, result, loaded_fixture().inputs
    )
    record = product.record
    size = len(files.json_text(record).encode("utf-8"))
    assert size == (tmp_path / product.record_path).stat().st_size
    carried = {
        target["location"]: target["data"]
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData"
    }
    by_role = {
        entry["role"]: entry["location"] for entry in record["extensions"]["nemar"]["outputs"]
    }
    # the widened decisions are the ones carried: every channel, every window
    assert carried[by_role["channels.tsv"]].count("\n") == 1 + N_CHANNELS
    assert carried[by_role["samplemask.tsv"]].count("\n") == 1 + N_WINDOWS
    assert size <= records.RECORD_BYTES_LIMIT, size
