"""A serving copy whose dataset record is too large even with no row: the command's own line.

nemarOrg/nemar-process#163: nm000130 (700 stores) processed every store and then exited 1 with
``internal_error: ValueError``, because the Zarr input's per-store lists in the dataset record are
never cut. The command now names it, with the record's bytes and the limit. The stand-in index here
lists 2,000 stores each too large to read (skipped as ``too_large`` before any signal is requested),
so the run reads only the index and the lists alone are past the limit; ``fetch_https`` answers from
a table of documents and everything else is the command's own code.
"""

from __future__ import annotations

import contextlib
import re

import zarr_support as z
from nemar_process.common import records, zarr_hosts, zarr_input

STORES = 2000


def huge_index() -> dict:
    document = z.index_document()
    group = z.group_entry("eeg_250hz", "EEG", z.RATE, z.HUGE_CHANNELS, z.HUGE_SAMPLES)
    paths = [
        "sub-{0:04d}/ses-{1}/eeg/sub-{0:04d}_ses-{1}_task-steadystatevisualevokedpotential_run-0_eeg.edf".format(
            number // 7, number % 7
        )
        for number in range(STORES)
    ]
    document["stores"] = [{"path": p, "zarr": z.zarr_name(p), "groups": [group]} for p in paths]
    document["store_count"] = STORES
    return document


def test_a_record_too_large_with_no_row_is_exit_1_with_its_bytes_and_the_limit(
    cli, monkeypatch, tmp_path
):
    url = "{}/{}/zarr/index.json".format(z.ORIGIN, z.DATASET)
    documents = z.DocumentFetch({url: z.index_bytes(huge_index())})
    monkeypatch.setattr(zarr_input, "fetch_https", documents.fetch)
    monkeypatch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    out = tmp_path / "o"
    code, stdout, stderr = cli(
        "run",
        "nemar-floor",
        "--input",
        "zarr",
        "--out",
        out,
        "--zarr-base",
        z.ORIGIN,
        "--dataset-id",
        z.DATASET,
        "--dataset-version",
        z.VERSION,
        "--source-commit",
        z.SOURCE_COMMIT,
        "--image-digest",
        "sha256:" + "0" * 64,
    )
    assert code == 1
    assert stdout == ""
    last = stderr.strip().splitlines()[-1]
    found = re.fullmatch(r"internal_error: DatasetRecordTooLarge ([0-9]+) ([0-9]+)", last)
    assert found, last
    assert int(found.group(1)) > records.RECORD_BYTES_LIMIT
    assert int(found.group(2)) == records.RECORD_BYTES_LIMIT
    assert documents.urls == [url]  # only the index was read: every store was too large to read
    assert not (out / "desc-nemarfloor_signalJourney.json").exists()
