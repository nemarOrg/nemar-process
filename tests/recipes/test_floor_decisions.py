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
from floor_replay_support import CASES, resigned, run
from nemar_process import sj
from nemar_process.common import records
from nemar_process.nemar_floor import decisions


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    return [run(CASES[0], tmp_path_factory.mktemp("run{}".format(n))) for n in (1, 2)]


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    short = next(case for case in CASES if case.name == "too_short_for_zapline")
    return run(short, tmp_path_factory.mktemp("short"))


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


def _inline_block(record, location):
    return next(
        target
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData" and target["location"] == location
    )


def _rewrite(one, copy, role, data: bytes, *, inline: bool = True, file: bool = True):
    """Replace one file's decisions in a product copy: the file (``file``), the record's inline block
    (``inline``) and the ``outputs`` entry, which agrees with the new bytes, so the content itself,
    or the disagreement between the carriers, not a digest, is what is refused."""
    location = next(e["location"] for e in one.document["files"] if e["role"] == role)
    if file:
        (copy / location).write_bytes(data)
    record_path = copy / one.product.record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for entry in record["extensions"]["nemar"]["outputs"]:
        if entry["role"] == role:
            entry.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    if inline:
        _inline_block(record, location)["data"] = data.decode("utf-8")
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


# ---- the record is the canonical carrier: the files are projections of its inline text ------------


def test_the_record_carries_each_decisions_file_inline_on_the_step_that_wrote_it(two_runs):
    one = two_runs[0]
    record = one.product.record
    nemar = record["extensions"]["nemar"]
    by_role = {entry["role"]: entry for entry in nemar["outputs"]}
    producer = {"channels.tsv": "bad_channels", "samplemask.tsv": "bad_windows"}
    producer |= {"filters.json": "line_noise_measure", "qc.json": "qc"}
    carried = {
        (step["stepId"], target["location"]): target
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData"
    }
    assert {(step, by_role[role]["location"]) for role, step in producer.items()} == set(carried)
    for (step_id, location), target in carried.items():
        data = (one.directory / location).read_bytes()
        assert target["data"].encode("utf-8") == data
        assert target["encoding"] == "utf-8"
        assert target["formatDescription"].startswith("The exact UTF-8 text of the file")
        step = next(s for s in record["processingSteps"] if s["stepId"] == step_id)
        assert location in {
            t.get("location") for t in step["outputTargets"] if t["targetType"] == "file"
        }
    # _badsegments.tsv is the sample mask divided by the rate: written, not carried
    assert by_role["badsegments.tsv"]["location"] not in {loc for _, loc in carried}
    # schema-valid against the pinned validator, and every record check passes
    assert records.check(record, sj.validator()) == []


def test_the_document_is_the_records_inline_decisions(two_runs, tmp_path):
    """Each file of the document, rendered from its content, is the block the record carries, byte
    for byte; a file that is not its block's bytes is refused."""
    one = two_runs[0]
    record = one.product.record
    texts = decisions.rendered(one.document)
    for entry in one.document["files"]:
        block = _inline_block(record, entry["location"])
        assert texts[entry["role"]] == block["data"]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "qc.json")
    (copy / location).write_text("{}\n", encoding="utf-8")
    assert _reason(copy, one) == "file_digest"


def test_an_inline_block_that_is_not_its_file_is_refused(two_runs, tmp_path):
    """The file and its outputs entry agree, the record's block says otherwise: refused, and the
    record fails its own checks."""
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "channels.tsv")
    record_path = copy / one.product.record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    block = _inline_block(record, location)
    block["data"] = block["data"].replace("good", "bad", 1)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    row = {**one.product.row, "record_content_sha256": records.content_sha256(record)}
    assert _reason(copy, one, row) == "inline_mismatch"
    found = records.problems_of(record, sj.validator())
    assert [category for category, _ in found] == ["inline"]
    assert "with other bytes than its outputs entry" in found[0][1]


def test_a_changed_file_whose_block_was_changed_with_it_is_refused_on_its_content(
    two_runs, tmp_path
):
    """The file, its block and its entry agree on new bytes: the content is read from the block, so a
    window that is not a window is refused as one."""
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "samplemask.tsv")
    lines = (one.directory / location).read_text(encoding="utf-8").split("\n")
    start, stop, rest = lines[1].split("\t", 2)
    lines[1] = "\t".join([stop, start, rest])
    row = _rewrite(one, copy, "samplemask.tsv", "\n".join(lines).encode("utf-8"))
    assert _reason(copy, one, row) == "bad_windows"


def test_a_record_without_a_block_is_refused(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "filters.json")
    record_path = copy / one.product.record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for step in record["processingSteps"]:
        step["outputTargets"] = [
            t
            for t in step["outputTargets"]
            if not (t["targetType"] == "inlineData" and t["location"] == location)
        ]
    record_path.write_text(json.dumps(record), encoding="utf-8")
    row = {**one.product.row, "record_content_sha256": records.content_sha256(record)}
    assert _reason(copy, one, row) == "inline_missing"


@pytest.mark.parametrize(
    "change",
    [
        {"encoding": "base64"},
        {"data": {"not": "text"}},
        {"location": "sub-01/eeg/elsewhere.tsv"},
    ],
)
def test_a_block_that_is_not_its_files_text_fails_the_record_checks(two_runs, change):
    one = two_runs[0]
    record = json.loads(json.dumps(one.product.record))
    location = next(e["location"] for e in one.document["files"] if e["role"] == "qc.json")
    _inline_block(record, location).update(change)
    assert [c for c, _ in records.problems_of(record, sj.validator())] == ["inline"]


def test_a_block_moved_to_another_step_fails_the_record_checks(two_runs):
    one = two_runs[0]
    record = json.loads(json.dumps(one.product.record))
    location = next(e["location"] for e in one.document["files"] if e["role"] == "qc.json")
    steps = {step["stepId"]: step for step in record["processingSteps"]}
    block = _inline_block(record, location)
    steps["qc"]["outputTargets"].remove(block)
    steps["drift"]["outputTargets"].append(block)
    found = records.inline_problems(record)
    assert found == ["drift carries {}, no file target of its step".format(location)]
    steps["qc"]["outputTargets"].append(dict(block))
    steps["drift"]["outputTargets"].remove(block)
    steps["qc"]["outputTargets"].append(dict(block))
    assert records.inline_problems(record) == ["qc carries {} a second time".format(location)]


def test_a_skipped_window_step_carries_no_mask(short_run):
    record = short_run.product.record
    carried = [
        target["location"]
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData"
    ]
    assert len(carried) == 3
    assert not any(location.endswith("_samplemask.tsv") for location in carried)
    assert records.check(record, sj.validator()) == []


def test_the_channels_block_sits_on_flatline_when_the_bad_channel_step_was_skipped(tmp_path):
    few = next(case for case in CASES if case.name == "few_channels")
    one = run(few, tmp_path)
    record = one.product.record
    assert not any(step["stepId"] == "bad_channels" for step in record["processingSteps"])
    location = next(e["location"] for e in one.document["files"] if e["role"] == "channels.tsv")
    holders = [
        step["stepId"]
        for step in record["processingSteps"]
        for target in step["outputTargets"]
        if target["targetType"] == "inlineData" and target["location"] == location
    ]
    assert holders == ["flatline"]
    assert records.check(record, sj.validator()) == []
    assert (
        decisions.rendered(one.document)["channels.tsv"] == _inline_block(record, location)["data"]
    )


def test_a_recipe_that_embeds_the_floor_carries_no_block(tmp_path):
    """nemar-ica writes the floor's files through the floor's writer under its own name: its record
    carries none of them inline (``outputs.INLINE_RECIPES``), and is otherwise sound."""
    from nemar_process.common import determinism, io
    from nemar_process.nemar_floor import outputs, process
    from nemar_process.nemar_ica import outputs as ica_outputs
    from nemar_process.nemar_ica import steps as ica_steps
    from recipe_support import DATASET, loaded_fixture, make_context

    (recording,) = io.discover(DATASET)
    loaded = loaded_fixture()
    inputs = loaded.inputs
    with determinism.pinned_threads():
        result = process(
            loaded, recipe_id=ica_steps.RECIPE_ID, recipe_version=ica_steps.RECIPE_VERSION
        )
    product = outputs.write_product(
        recording, make_context(), tmp_path, result, inputs, info=ica_outputs.INFO
    )
    record = product.record
    assert record["pipelineInfo"]["name"] == "nemar-ica"
    kinds = {t["targetType"] for s in record["processingSteps"] for t in s["outputTargets"]}
    assert "inlineData" not in kinds
    roles = {entry["role"] for entry in record["extensions"]["nemar"]["outputs"]}
    assert {"channels.tsv", "samplemask.tsv", "filters.json", "qc.json"} <= roles
    assert records.check(record, sj.validator()) == []


# ---- a malformed document is refused with a word, never with another exception ----------------


def _refusal(document) -> str:
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.verify(document)
    return caught.value.reason


@pytest.mark.parametrize(
    "recording",
    [None, {}, {"path": ""}, {"path": 7}, {"path": "a.edf", "datatype": 3}, "a.edf"],
    ids=["null", "empty", "empty_path", "path_not_text", "datatype_not_text", "not_a_mapping"],
)
def test_a_recording_that_is_not_one_is_refused(two_runs, recording):
    succeeded = json.loads(two_runs[0].document_bytes)
    failed = decisions.from_row(FAILED_ROW)
    for document in (succeeded, failed):
        assert _refusal({**document, "recording": recording}) == "recording_format"


@pytest.mark.parametrize(
    "change",
    [
        {"code": ["step_failed"]},
        {"code": {"step_failed": 1}},
        {"code": 7},
        {"status": ["failed"]},
        {"step": ["flatline"]},
        {"detail": {"ValueError": 1}},
    ],
)
def test_a_failed_row_whose_values_are_not_text_is_refused(change):
    document = decisions.from_row(FAILED_ROW)
    document["row"] = {**document["row"], **change}
    assert _refusal(document) == "row_format"
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_row({**FAILED_ROW, **change})
    assert caught.value.reason == "row_format"


@pytest.mark.parametrize("line_hz", [60.0, True, "60", [60]])
def test_a_succeeded_rows_line_frequency_is_a_whole_number(two_runs, line_hz):
    document = json.loads(two_runs[0].document_bytes)
    assert document["row"]["line_hz"] == 60
    document["row"]["line_hz"] = line_hz
    assert _refusal(document) == "row_format"


@pytest.mark.parametrize("key", ["size", "sha256"])
def test_a_files_entry_without_its_digest_is_refused(two_runs, key):
    document = json.loads(two_runs[0].document_bytes)
    del document["files"][0][key]
    assert _refusal(document) == "format"


def test_reversed_or_outside_bad_windows_are_refused_on_the_grid(two_runs):
    """The rules the reader holds ``_samplemask.tsv`` to hold the document too: content changed and
    resigned, so its digests agree, is still refused when its windows are not the floor's."""
    base = json.loads(two_runs[0].document_bytes)
    n_samples = base["mask_grid"]["n_samples"]
    last = base["bad_windows"][-1]

    def changed(edit):
        document = json.loads(two_runs[0].document_bytes)
        edit(document)
        return resigned_or_refused(document)

    def resigned_or_refused(document):
        with pytest.raises(decisions.DecisionsError) as caught:
            resigned(document)
        return caught.value.reason

    assert changed(lambda d: d["bad_windows"][0].reverse()) == "bad_windows"
    assert changed(lambda d: d["bad_windows"][-1].__setitem__(1, n_samples + 1)) == "bad_windows"
    assert changed(lambda d: d["bad_windows"][0].__setitem__(0, -1)) == "bad_windows"
    assert changed(lambda d: d["bad_windows"].reverse()) == "bad_windows"
    assert changed(lambda d: d["bad_windows"].append([last[1], last[1] + 1])) == "bad_windows"
    # the grid is not covered by a digest: a grid shorter than the last window refuses the windows
    document = json.loads(two_runs[0].document_bytes)
    document["mask_grid"]["n_samples"] = last[1] - 1
    assert _refusal(document) == "bad_windows"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d["steps"][0].pop("quality"), id="a step without quality"),
        pytest.param(lambda d: d["steps"].__setitem__(0, "load"), id="a step that is text"),
        pytest.param(lambda d: d["steps"][0].update(parameters=None), id="null parameters"),
        pytest.param(lambda d: d["steps"][0].update(step_id=7), id="a step id not text"),
        pytest.param(lambda d: d.update(steps={}), id="steps not a list"),
        pytest.param(
            lambda d: d["skipped_steps"].append({"step_id": "line_noise"}),
            id="a skip without reason",
        ),
        pytest.param(lambda d: d.update(rules=[{"rule": 1}]), id="a rule not text"),
        pytest.param(lambda d: d.update(inputs=["a.edf"]), id="an input not a mapping"),
        pytest.param(lambda d: d.update(inputs=None), id="inputs null"),
        pytest.param(lambda d: d["mask_grid"].update(profile="other"), id="another profile"),
        pytest.param(lambda d: d["mask_grid"].update(n_samples="1"), id="n_samples text"),
        pytest.param(lambda d: d["mask_grid"].update(rate=None), id="rate null"),
        pytest.param(lambda d: d.update(mask_grid=None), id="grid null"),
    ],
)
def test_a_part_no_digest_covers_in_another_shape_is_refused(two_runs, change):
    document = json.loads(two_runs[0].document_bytes)
    change(document)
    assert _refusal(document) == "format"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda f: f.pop("lineNoise"), id="no lineNoise"),
        pytest.param(lambda f: f.pop("drift"), id="no drift"),
        pytest.param(lambda f: f["lineNoise"]["afterDb"].pop("60"), id="no afterDb at 60 Hz"),
        pytest.param(lambda f: f["lineNoise"].update(beforeDb=[1.0, 2.0]), id="beforeDb a list"),
    ],
)
def test_filters_without_the_blocks_replay_reads_are_refused(two_runs, change):
    """Resigned, so the digests agree: the shape replay reads is held on its own."""
    document = json.loads(two_runs[0].document_bytes)
    change(document["filters"])
    with pytest.raises(decisions.DecisionsError) as caught:
        resigned(document)
    assert caught.value.reason == "format"


def test_a_file_the_record_places_outside_the_product_is_refused(two_runs, tmp_path):
    """A record that names a file outside its product directory, every carrier agreeing, is refused
    before the file is read."""
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "channels.tsv")
    outside = "../outside_channels.tsv"  # beside the product copy, inside this test's directory
    (tmp_path / "outside_channels.tsv").write_bytes((copy / location).read_bytes())
    record_path = copy / one.product.record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for entry in record["extensions"]["nemar"]["outputs"]:
        if entry["location"] == location:
            entry["location"] = outside
    for step in record["processingSteps"]:
        for target in step["outputTargets"]:
            if target.get("location") == location:
                target["location"] = outside
    record_path.write_text(json.dumps(record), encoding="utf-8")
    row = {**one.product.row, "record_content_sha256": records.content_sha256(record)}
    assert _reason(copy, one, row) == "file_location"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda r: r["processingSteps"].__setitem__(0, "load"), id="a step that is text"
        ),
        pytest.param(
            lambda r: r["processingSteps"][0].pop("parameters"), id="a step without parameters"
        ),
        pytest.param(
            lambda r: r["processingSteps"][0].update(outputTargets=None), id="targets null"
        ),
        pytest.param(lambda r: r.pop("pipelineInfo"), id="no pipelineInfo"),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(outputs=[7]), id="an output not a mapping"
        ),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(recording=None), id="recording null"
        ),
        pytest.param(lambda r: r["extensions"]["nemar"].update(rules=None), id="rules null"),
        pytest.param(
            lambda r: r["extensions"]["nemar"]["mask_grid"].update(n_samples="9"),
            id="n_samples text",
        ),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(skipped_steps=[{}]), id="skip empty"
        ),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(skipped_steps=[5]), id="skip a number"
        ),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(skipped_steps=["x"]), id="skip text"
        ),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(
                skipped_steps=[{"function": "f", "reason": "r"}]
            ),
            id="skip without step_id",
        ),
        pytest.param(
            lambda r: r["extensions"]["nemar"].update(
                skipped_steps=[{"step_id": 1, "function": "f", "reason": "r"}]
            ),
            id="skip step_id not text",
        ),
        pytest.param(
            lambda r: r["processingSteps"][0].update(parameters=[1]), id="parameters not a mapping"
        ),
        pytest.param(
            lambda r: r["processingSteps"][0].update(qualityMetrics="x"),
            id="qualityMetrics not a mapping",
        ),
    ],
)
def test_a_record_whose_fields_are_not_in_their_shape_is_refused_as_its_format(
    two_runs, tmp_path, change
):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    record_path = copy / one.product.record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    change(record)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    assert _reason(copy, one) == "record_format"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda row: row.update(nemar_reason=["x"]), id="a cell that is a list"),
        pytest.param(lambda row: row.update(name=7), id="a cell that is a number"),
        pytest.param(lambda row: row.update(extra="x"), id="a column too many"),
    ],
)
def test_a_channel_row_that_is_not_the_tables_is_refused(two_runs, change):
    """Rendered as text, a list or a number would give the same digest as its text: held first."""
    document = json.loads(two_runs[0].document_bytes)
    change(document["channels"][0])
    with pytest.raises(decisions.DecisionsError) as caught:
        resigned(document)
    assert caught.value.reason == "format"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda d: d["filters"]["lineNoise"]["beforeDb"].update({"50": "x"}), id="text"
        ),
        pytest.param(lambda d: d["filters"]["lineNoise"]["afterDb"].update({"60": [1]}), id="list"),
        pytest.param(
            lambda d: d["filters"]["lineNoise"]["beforeDb"].update({"60": True}), id="bool"
        ),
        pytest.param(lambda d: d.update(metrics={"x": 1}), id="metrics without channels"),
        pytest.param(lambda d: d["metrics"]["channels"].update(percentGood="x"), id="percent text"),
        pytest.param(lambda d: d["metrics"]["channels"].pop("percentGood"), id="percent missing"),
        pytest.param(lambda d: d["metrics"].update(samples=[]), id="samples a list"),
        pytest.param(lambda d: d["metrics"].pop("samples"), id="samples missing"),
        pytest.param(lambda d: d["metrics"]["samples"].update(percentGood="1"), id="samples text"),
    ],
)
def test_measurements_replay_reads_that_are_not_numbers_are_refused(two_runs, change):
    document = json.loads(two_runs[0].document_bytes)
    change(document)
    with pytest.raises(decisions.DecisionsError) as caught:
        resigned(document)
    assert caught.value.reason == "format"


def test_a_file_that_is_a_directory_is_missing(two_runs, tmp_path):
    one = two_runs[0]
    copy = _product_copy(one, tmp_path)
    location = next(e["location"] for e in one.document["files"] if e["role"] == "qc.json")
    (copy / location).unlink()
    (copy / location).mkdir()
    assert _reason(copy, one) == "file_missing"


def test_a_failed_row_without_a_path_is_refused_as_its_recording():
    row = {key: value for key, value in FAILED_ROW.items() if key != "path"}
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.from_row(row)
    assert caught.value.reason == "recording_format"
