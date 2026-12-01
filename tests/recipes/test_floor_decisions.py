"""``nemar.floor-decisions.v1``: the floor's decisions on a recording, read from its product.

The document is canonical JSON, so two runs of the floor on the same recording give the same bytes;
every file it is made from is held to the size and SHA-256 its record states, and a product or a
document that fails a check is refused, never read around.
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
        decisions.from_product(copy, one.product.record_path)
    assert caught.value.reason == "file_digest"


def test_a_missing_file_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "samplemask.tsv")
    (copy / location).unlink()
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(copy, one.product.record_path)
    assert caught.value.reason == "file_missing"


def test_a_record_whose_plan_hash_is_not_its_steps_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    record = json.loads((copy / one.product.record_path).read_text(encoding="utf-8"))
    record["extensions"]["nemar"]["plan_hash"] = "sha256:" + "0" * 64
    (copy / one.product.record_path).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_product(copy, one.product.record_path)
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
