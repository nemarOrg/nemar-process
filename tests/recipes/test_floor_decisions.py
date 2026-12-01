"""``nemar.floor-decisions.v1``: the floor's decisions on a recording, read from its product.

The document is canonical JSON, so two runs of the floor on the same recording give the same bytes;
every file it is made from is held to the size and SHA-256 its record states, the document's content
to those digests, and a product or a document that fails a check is refused, never read around.
"""

from __future__ import annotations

import hashlib
import json
import shutil

import pytest
from floor_replay_support import CASES, run
from nemar_process.common import records
from nemar_process.nemar_floor import decisions


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    return [run(CASES[0], tmp_path_factory.mktemp("run{}".format(n))) for n in (1, 2)]


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    return run(CASES[-1], tmp_path_factory.mktemp("short"))


def test_two_runs_give_the_same_bytes(two_runs):
    first, second = two_runs
    assert first.document_bytes == second.document_bytes
    assert first.document_bytes.endswith(b"}\n")
    assert first.document["format"] == decisions.FORMAT


def test_the_digests_are_the_records(two_runs):
    one = two_runs[0]
    nemar = one.product.record["extensions"]["nemar"]
    by_location = {entry["location"]: entry for entry in nemar["outputs"]}
    assert {entry["role"] for entry in one.document["files"]} == {
        "channels.tsv",
        "samplemask.tsv",
        "filters.json",
        "qc.json",
    }
    for entry in one.document["files"]:
        assert entry == by_location[entry["location"]]
        data = (one.directory / entry["location"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert len(data) == entry["size"]
    assert one.document["record"] == {
        "location": one.product.record_path,
        "content_sha256": records.content_sha256(one.product.record),
    }
    assert one.document["plan_hash"] == nemar["plan_hash"]
    row = one.product.row
    assert one.document["row"] == {
        "status": "succeeded",
        "code": None,
        "step": None,
        "detail": None,
        "line_hz": row["line_hz"],
    }
    assert one.document["inputs"] == nemar["inputs"]


def test_the_decisions_are_the_products(two_runs):
    one = two_runs[0]
    assert one.document["bad_windows"] is not None
    assert len(one.document["bad_windows"]) == one.reference.metrics["samples"]["nBadSegments"]
    assert [row["name"] for row in one.document["channels"]] == one.reference.all_names
    assert one.document["metrics"] == one.reference.metrics
    assert one.document["filters"] == one.reference.filters
    assert decisions.plan_of(one.document)["steps"] == [
        {"step_id": s.step_id, "function": s.function, "parameters": s.parameters}
        for s in one.reference.plan.steps
    ]


def test_a_skipped_window_step_has_no_bad_windows(short_run):
    assert short_run.document["bad_windows"] is None
    assert "samplemask.tsv" not in {entry["role"] for entry in short_run.document["files"]}


def _product_copy(one, tmp_path):
    copy = tmp_path / "product"
    shutil.copytree(one.directory, copy)
    return copy


def test_a_changed_file_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "channels.tsv")
    path = copy / location
    path.write_text(path.read_text(encoding="utf-8").replace("good", "bad", 1), encoding="utf-8")
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(copy, one.product.record_path, one.product.row)
    assert caught.value.reason == "file_digest"


def test_a_missing_file_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "samplemask.tsv")
    (copy / location).unlink()
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(copy, one.product.record_path, one.product.row)
    assert caught.value.reason == "file_missing"


def test_a_record_whose_plan_hash_is_not_its_steps_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    record = json.loads((copy / one.product.record_path).read_text(encoding="utf-8"))
    record["extensions"]["nemar"]["plan_hash"] = "sha256:" + "0" * 64
    (copy / one.product.record_path).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(copy, one.product.record_path, one.product.row)
    assert caught.value.reason == "plan_hash"


def test_bytes_that_are_not_the_canonical_form_are_refused(two_runs, tmp_path):
    one = two_runs[0]
    pretty = json.dumps(one.document, indent=2).encode("utf-8")
    with pytest.raises(decisions.DecisionsError):
        decisions.loads(pretty)
    with pytest.raises(decisions.DecisionsError):
        decisions.loads(b"\xff")
    path = tmp_path / "decisions.json"
    decisions.write(path, one.document)
    assert path.read_bytes() == one.document_bytes
    assert decisions.read(path) == one.document


def test_a_document_without_its_keys_is_not_written(two_runs):
    document = dict(two_runs[0].document)
    del document["metrics"]
    with pytest.raises(decisions.DecisionsError):
        decisions.text(document)


def _rewrite(one, copy, role, data: bytes):
    """Replace one file of a product copy and make its record's ``outputs`` entry agree, so the file
    itself, not its digest, is what is refused."""
    location = next(e["location"] for e in one.document["files"] if e["role"] == role)
    (copy / location).write_bytes(data)
    record_path = copy / one.product.record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for entry in record["extensions"]["nemar"]["outputs"]:
        if entry["role"] == role:
            entry.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return {**one.product.row, "record_content_sha256": records.content_sha256(record)}


def _reason(copy, one, row=None):
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(copy, one.product.record_path, row or one.product.row)
    return caught.value.reason


def test_a_missing_record_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    (copy / one.product.record_path).unlink()
    assert _reason(copy, one) == "record_missing"


@pytest.mark.parametrize("text", ["not json", "{}", '{"extensions": {"nemar": {}}}'])
def test_a_record_that_is_not_one_is_refused(two_runs, tmp_path, text):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    (copy / one.product.record_path).write_text(text, encoding="utf-8")
    assert _reason(copy, one) == "record_format"


def test_a_filters_file_that_is_not_json_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    row = _rewrite(one, copy, "filters.json", b"not json\n")
    assert _reason(copy, one, row) == "file_format"


def test_a_sample_cell_that_is_not_a_number_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "samplemask.tsv")
    lines = (one.directory / location).read_text(encoding="utf-8").split("\n")
    lines[1] = "n/a\t" + lines[1].split("\t", 1)[1]
    row = _rewrite(one, copy, "samplemask.tsv", "\n".join(lines).encode("utf-8"))
    assert _reason(copy, one, row) == "bad_windows"


def test_a_row_that_names_another_record_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    row = {**one.product.row, "record_content_sha256": "0" * 64}
    assert _reason(one.directory, one, row) == "row_mismatch"
    failed = {**one.product.row, "status": "failed", "code": "step_failed", "line_hz": None}
    assert _reason(one.directory, one, failed) == "row_status"


@pytest.mark.parametrize("change", ["shifted_window", "changed_metric", "changed_reason"])
def test_bytes_whose_content_disagrees_with_its_digests_are_refused(two_runs, change):
    document = json.loads(two_runs[0].document_bytes)
    if change == "shifted_window":
        document["bad_windows"][-1][1] -= 1
    elif change == "changed_metric":
        document["metrics"]["durationS"] += 1.0
    else:
        document["channels"][-1]["nemar_reason"] = "flatline"
    data = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.loads(data)
    assert caught.value.reason == "content_digest"


def test_a_recording_the_floor_failed_is_its_row_alone():
    row = {
        "path": "sub-01/eeg/sub-01_task-x_eeg.set",
        "datatype": "eeg",
        "status": "failed",
        "code": "all_channels_flat",
        "step": "flatline",
        "detail": None,
    }
    document = decisions.from_row(row)
    assert document["row"] == {
        "status": "failed",
        "code": "all_channels_flat",
        "step": "flatline",
        "detail": None,
        "line_hz": None,
    }
    assert document["recording"] == {"path": row["path"], "datatype": "eeg"}
    assert all(document[key] is None for key in decisions.KEYS if key not in decisions.OUTCOME_KEYS)
    assert decisions.loads(decisions.text(document).encode("utf-8")) == document
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_row({**row, "status": "succeeded", "code": None, "step": None})
    assert caught.value.reason == "row_status"
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.verify({**document, "metrics": {}})
    assert caught.value.reason == "format"


FAILED_ROW = {
    "path": "sub-01/eeg/sub-01_task-x_eeg.set",
    "datatype": "eeg",
    "status": "failed",
    "code": "step_failed",
    "step": "bad_channels",
    "detail": "ValueError",
}


@pytest.mark.parametrize(
    "change",
    [
        {"code": "not_a_code"},
        {"code": None},
        {"step": "Bad Channels"},
        {"detail": "a message with spaces"},
        {"line_hz": 60},
        {"status": "lost"},
    ],
)
def test_a_failed_row_that_the_command_could_not_have_written_is_refused(change):
    assert decisions.from_row(FAILED_ROW)["row"]["code"] == "step_failed"
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_row({**FAILED_ROW, **change})
    assert caught.value.reason == "row_format"


@pytest.mark.parametrize(
    "change",
    [
        {"code": "step_failed"},
        {"step": "flatline"},
        {"detail": "ValueError"},
        {"line_hz": 55},
    ],
)
def test_a_succeeded_row_that_carries_a_failure_is_refused(two_runs, change):
    """A forged failure: a row that says succeeded, and a code, step or detail beside it."""
    one = two_runs[0]
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(
            one.directory, one.product.record_path, {**one.product.row, **change}
        )
    assert caught.value.reason == "row_format"
    document = json.loads(one.document_bytes)
    document["row"].update(change)
    with pytest.raises(decisions.DecisionsError):
        decisions.verify(document)
