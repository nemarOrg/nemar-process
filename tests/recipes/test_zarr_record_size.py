"""The Zarr dataset record does not grow with the number of stores (nemarOrg/nemar-process#163).

A dataset of a few hundred stores used to overflow the dataset record's 256 KiB cap, because the record
listed every store four times (``stores``, ``stores_content``, ``stores_unread``,
``stores_unread_rows``) and mapped each to the reader's record of its positions. Those lists now live in
``desc-<label>_inputstores.json``, which the record names by digest (``stores_file``). Here a source
over a real index of 700 and of 5000 stores, shaped like nm000130 (long BIDS paths with sessions and
runs, one EEG group each, most read in full with positions, some unread), states its dataset record
through the recipe's own record builder: the input block is the same size whatever the count, and the
whole record fits under the cap with the rows the budget keeps.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest
import zarr_support as z
from nemar_process.common import device, records, zarr_input
from nemar_process.nemar_floor import RECIPE
from nemar_process.nemar_ica import RECIPE as ICA_RECIPE
from nemar_process.nemar_ica import recipe as ica_recipe
from nemar_process.nemar_ica import tally
from recipe_support import make_context
from test_dataset_record import TABLE, succeeded

GROUP = "eeg_250hz"
POSITIONS = {"coordinate_system": "CapTrak", "coordinate_units": "mm", "located": 64}


def path_of(i: int) -> str:
    subject, session, run = i // 8 + 1, (i // 2) % 4 + 1, i % 2 + 1
    return (
        "sub-NDARAA{0:06d}/ses-{1:02d}/eeg/sub-NDARAA{0:06d}_ses-{1:02d}_task-"
        "contrastChangeDetection_run-{2}_eeg.edf".format(subject, session, run)
    )


def hexa(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def product_of(count: int):
    """A source over a real index of ``count`` EEG stores, nine in ten read in full and the rest
    unread, and the rows the run's table would hold."""
    document = z.index_document()
    group = z.group_entry(GROUP, "EEG", 250.0, 129, 250 * 600)
    document["stores"] = [
        {"path": path_of(i), "zarr": z.zarr_name(path_of(i)), "groups": [group]}
        for i in range(count)
    ]
    document["store_count"] = count
    fetch = z.DocumentFetch({z.INDEX_URL: z.index_bytes(document)})
    source = zarr_input.ZarrSource(
        z.ORIGIN,
        z.DATASET,
        z.VERSION,
        zarr_input.attest(z.SOURCE_COMMIT),
        fetch=fetch.fetch,
        max_bytes=z.TEST_MAX_BYTES,
    )
    source.open()
    source.select([])
    rows = []
    for i in range(count):
        path = path_of(i)
        if i % 10 == 9:
            source.failures[path] = "read_failed"
            rows.append(succeeded(i, path=path, status="failed", code="read_failed"))
        else:
            source.contents[path] = zarr_input.StoreContent(GROUP, hexa(path), hexa(path + "l"))
            source.reader_locations[path] = dict(POSITIONS)
            rows.append(succeeded(i, path=path))
    source.transport.bytes_read = 123_456_789_012
    return source, rows


def record_of(count: int):
    source, rows = product_of(count)
    recipe = RECIPE.reading("zarr")
    record = records.build_dataset_record(
        recipe,
        rows=rows,
        table_info=TABLE,
        context=make_context(),
        ignored_datatypes={},
        started_utc="2026-12-04T02:00:00Z",
        finished_utc="2026-12-04T09:00:00Z",
        nemar_extra=source.dataset_extras(),
    )
    return source, record


@pytest.fixture(scope="module")
def records_by_count():
    return {count: record_of(count) for count in (700, 5000, 10000)}


@pytest.mark.parametrize("count", [700, 5000, 10000])
def test_the_dataset_record_fits_under_its_cap_with_headroom(records_by_count, count):
    source, record = records_by_count[count]
    assert records.size_of(record) <= records.RECORD_BYTES_BUDGET < records.RECORD_BYTES_LIMIT
    nemar = record["extensions"]["nemar"]
    for name in ("stores", "stores_content", "stores_unread", "stores_unread_rows"):
        assert name not in nemar["input"]
    assert "reader_locations" not in nemar
    # the lists are whole in the file, which is what grows
    stores = json.loads(source.stores_text())
    assert len(stores["stores"]) == count
    assert len(stores["stores_content"]) + len(stores["stores_unread_rows"]) == count
    assert len(stores["reader_locations"]) == len(stores["stores_content"])


def test_the_input_block_is_the_same_size_whatever_the_count(records_by_count):
    small = dict(records_by_count[700][1]["extensions"]["nemar"]["input"])
    large = dict(records_by_count[5000][1]["extensions"]["nemar"]["input"])
    assert large["stores_file"]["bytes"] > 1_000_000  # it would not fit in a record
    assert small["stores_file"] != large["stores_file"]
    # equal but for the file's digest and size, the one field that names the lists
    for block in (small, large):
        block["stores_file"] = {"sha256": "0" * 64, "bytes": 0}
    assert len(json.dumps(small)) == len(json.dumps(large))


def test_nothing_else_of_the_record_grows_past_the_rows_the_budget_keeps(records_by_count):
    """Without the rows (which the record keeps only while it is under its budget, the rest counted
    in ``rows_truncated``), the record stops growing: the report lists at most
    ``REPORT_RECORDS_CAP`` recordings that did not succeed, so 5000 and 10000 stores (500 and 1000
    unread, both past that cap) give records of one size but for digits."""
    sizes = {}
    for count, (_, record) in records_by_count.items():
        nemar = dict(record["extensions"]["nemar"], recordings=[])
        sizes[count] = records.size_of(dict(record, extensions={"nemar": nemar}))
    assert abs(sizes[10000] - sizes[5000]) < 200
    assert sizes[10000] < records.RECORD_BYTES_BUDGET // 2


# ---- nemar-ica: the device events and the plan variants -----------------------------------------


@pytest.fixture
def fresh_tally():
    tally.reset()
    yield
    tally.reset()


def ica_record(count: int, events: int, plans: int):
    """nemar-ica's dataset record of ``count`` stores where ``events`` recordings ran out of GPU
    memory (each a real move through the job's lane, ``Lane.take``) and the rows carry ``plans`` plan
    variants, through the recipe's own run facts and record builder."""
    source, rows = product_of(count)
    rows = [dict(row, plan_hash="sha256:" + hexa(str(i % plans))) for i, row in enumerate(rows)]
    device.lane().take({}, [{"event": "cuda_oom", "path": path_of(i)} for i in range(events)])
    context = dataclasses.replace(make_context(), options=ICA_RECIPE.option_values({}))
    extras = {**source.dataset_extras(), **ica_recipe.run_facts(context)}
    return records.build_dataset_record(
        ICA_RECIPE.reading("zarr"),
        rows=rows,
        table_info=TABLE,
        context=context,
        ignored_datatypes={},
        started_utc="2026-12-04T02:00:00Z",
        finished_utc="2026-12-04T09:00:00Z",
        nemar_extra=extras,
    )


def test_thousands_of_device_events_are_listed_up_to_the_cap_and_counted(fresh_tally):
    record = ica_record(5000, 4000, 1)
    nemar = record["extensions"]["nemar"]
    assert len(nemar["fallbacks"]) == tally.FALLBACKS_CAP == 200
    assert nemar["fallbacks_truncated"] == 4000 - 200
    # the first events made, as the lane holds them
    assert [entry["path"] for entry in nemar["fallbacks"]] == [path_of(i) for i in range(200)]
    assert records.size_of(record) <= records.RECORD_BYTES_BUDGET


def test_a_run_with_few_device_events_lists_them_all(fresh_tally):
    nemar = ica_record(700, 3, 1)["extensions"]["nemar"]
    assert len(nemar["fallbacks"]) == 3
    assert nemar["fallbacks_truncated"] == 0


def test_thousands_of_plan_variants_are_listed_up_to_the_cap_and_counted(fresh_tally):
    """Every recording of its own plan: the record lists the most frequent 200 (ties by hash) and
    counts the rest, and with thousands of device events too it stays under its budget."""
    record = ica_record(5000, 4000, 5000)
    nemar = record["extensions"]["nemar"]
    assert len(nemar["plan_hashes"]) == records.PLAN_HASHES_CAP == 200
    # only the recordings that succeeded name a plan: nine in ten of 5000
    assert nemar["plan_hashes_truncated"] == 4500 - 200
    assert list(nemar["plan_hashes"]) == sorted(nemar["plan_hashes"])
    assert records.size_of(record) <= records.RECORD_BYTES_BUDGET


def test_the_most_frequent_plans_are_the_ones_listed():
    rows = [
        succeeded(
            i, plan_hash="sha256:" + ("a" if i < 300 else "{:064x}".format(i))[:64].ljust(64, "0")
        )
        for i in range(600)
    ]
    record = records.build_dataset_record(
        RECIPE,
        rows=rows,
        table_info=TABLE,
        context=make_context(),
        ignored_datatypes={},
        started_utc="2026-12-04T02:00:00Z",
        finished_utc="2026-12-04T09:00:00Z",
    )
    nemar = record["extensions"]["nemar"]
    top = "sha256:" + "a" + "0" * 63
    assert nemar["plan_hashes"][top] == 300
    assert len(nemar["plan_hashes"]) == 200
    assert nemar["plan_hashes_truncated"] == 301 - 200
