"""A serving copy of thousands of stores, and a dataset record too large even with no row.

nemarOrg/nemar-process#163: nm000130 (700 stores) processed every store and then exited 1 with
``internal_error: ValueError``, because the Zarr input's per-store lists in the dataset record were
never cut. #165 named that refusal (``internal_error: DatasetRecordTooLarge <bytes> <limit>``) and #164
moved the lists out of the record into ``desc-<label>_inputstores.json``, which the record names by
digest (``stores_file``). The stand-in index here lists 2,000 stores each too large to read (failed as
``out_of_memory`` before any signal is requested), so the run reads only the index; ``fetch_https`` answers
from a table of documents and everything else is the command's own code.

The first test is the run as it now ends: every store failing is exit 4, and the record fits with the
lists in the file. Nothing the Zarr input adds grows with the stores any more, so the second test
reaches the named refusal by lowering the limit and the budget below the record with no row; the
record, the fit and the command's handler are the real ones.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re

import zarr_support as z
from nemar_process.common import records, width, zarr_hosts, zarr_input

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


def run_floor(cli, monkeypatch, out):
    """``nemar-floor --input zarr`` over the stand-in index; the code, the output and the URLs read."""
    monkeypatch.setattr(width, "ROOT", z.job_root(out.parent / "cg", 4096))
    url = "{}/{}/zarr/index.json".format(z.ORIGIN, z.DATASET)
    documents = z.DocumentFetch({url: z.index_bytes(huge_index())})
    monkeypatch.setattr(zarr_input, "fetch_https", documents.fetch)
    monkeypatch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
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
    assert documents.urls == [url]  # only the index was read: every store was too large to read
    return code, stdout, stderr


def test_thousands_of_unread_stores_fit_the_record_with_their_lists_in_the_stores_file(
    cli, monkeypatch, tmp_path
):
    out = tmp_path / "o"
    code, _stdout, stderr = run_floor(cli, monkeypatch, out)
    assert code == 4, stderr[-2000:]  # EXIT_NONE_SUCCEEDED: every store failed
    assert "internal_error" not in stderr
    record = json.loads((out / "desc-nemarfloor_signalJourney.json").read_text())
    assert records.size_of(record) <= records.RECORD_BYTES_BUDGET
    nemar = record["extensions"]["nemar"]
    table = nemar["recordings_table"]
    assert table["rows_in_record"] + table["rows_truncated"] == STORES
    assert table["rows_truncated"] > 0  # the budget keeps some rows; the table has every one
    data = (out / "desc-nemarfloor_inputstores.json").read_bytes()
    assert nemar["input"]["stores_file"] == {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }
    stores = json.loads(data)
    assert len(stores["stores"]) == STORES
    assert stores["stores_content"] == []
    assert len(stores["stores_unread_rows"]) == STORES
    assert {row["code"] for row in stores["stores_unread_rows"]} == {"out_of_memory"}
    for name in ("stores", "stores_content", "stores_unread", "stores_unread_rows"):
        assert name not in nemar["input"]


def test_a_record_too_large_with_no_row_is_exit_1_with_its_bytes_and_the_limit(
    cli, monkeypatch, tmp_path
):
    # The record with no row is tens of kilobytes; a limit of 10,000 bytes is below it.
    monkeypatch.setattr(records, "RECORD_BYTES_LIMIT", 10_000)
    monkeypatch.setattr(records, "RECORD_BYTES_BUDGET", 8_000)
    out = tmp_path / "o"
    code, stdout, stderr = run_floor(cli, monkeypatch, out)
    assert code == 1
    assert stdout == ""
    last = stderr.strip().splitlines()[-1]
    found = re.fullmatch(r"internal_error: DatasetRecordTooLarge ([0-9]+) ([0-9]+)", last)
    assert found, last
    assert int(found.group(1)) > 10_000
    assert int(found.group(2)) == 10_000
    assert not (out / "desc-nemarfloor_signalJourney.json").exists()
