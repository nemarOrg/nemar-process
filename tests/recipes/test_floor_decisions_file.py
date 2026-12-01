"""``nemar-floor`` writes the dataset's decisions file, ``desc-nemarfloor_decisions.json`` (card P1).

Real runs of the command on a dataset directory with a recording the floor succeeds on (the
fixture), one it succeeds on with the window step skipped (the smoke set), one it fails to load and
one in a format it does not load: the file holds every row of the table, each recording's document
read from the files the run wrote, and the dataset record lists it. The same file on the Zarr input
is in ``test_floor_input_zarr.py``, its byte identity over two runs in ``test_determinism_runs.py``
and the aggregate's rebuild in ``test_aggregate.py``.
"""

from __future__ import annotations

import hashlib
import json
import shutil

import pytest
from nemar_process.common import table
from nemar_process.nemar_floor import decisions
from nemar_process.nemar_floor.recipe import COLUMNS
from recipe_support import PINNED_RECIPE_VERSION, SMOKE_SET, copy_fixture, touch_tree

FILE = "desc-nemarfloor_decisions.json"
TABLE = "desc-nemarfloor_recordings.tsv"
RECORD = "desc-nemarfloor_signalJourney.json"
GARBAGE = "sub-02/eeg/sub-02_task-a_eeg.edf"
SMOKE = "sub-03/eeg/sub-03_task-smoke_eeg.set"
UNSUPPORTED = "sub-04/eeg/sub-04_task-a_eeg.cnt"
FIXTURE = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_eeg.edf"
IDENTITY = ["--dataset-id", "on007823", "--dataset-version", "v1.0.0"]


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """One run over four recordings: two succeed, one fails at load, one is skipped for its format."""
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO

    from nemar_process import cli as command

    base = tmp_path_factory.mktemp("decisions-file")
    dataset = copy_fixture(base / "on007823")
    touch_tree(dataset, [UNSUPPORTED])
    (dataset / GARBAGE).parent.mkdir(parents=True)
    (dataset / GARBAGE).write_bytes(b"this is not an EDF file" * 50)
    (dataset / SMOKE).parent.mkdir(parents=True)
    (dataset / SMOKE).write_bytes(SMOKE_SET.read_bytes())
    out = base / "product"
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        code = command.main(
            ["run", "nemar-floor", "--dataset-dir", str(dataset), "--out", str(out), *IDENTITY]
        )
    assert code == 0
    return out


def test_the_file_holds_every_row_of_the_table_in_its_order(mixed):
    found = decisions.read_dataset(mixed / FILE)
    rows = table.read_rows(mixed / TABLE, COLUMNS)
    assert [d["recording"]["path"] for d in found["recordings"]] == [r["path"] for r in rows]
    assert [d["recording"]["path"] for d in found["recordings"]] == [
        GARBAGE,
        SMOKE,
        UNSUPPORTED,
        FIXTURE,
    ]
    assert [d["row"]["status"] for d in found["recordings"]] == [
        "failed",
        "succeeded",
        "skipped",
        "succeeded",
    ]


def test_the_run_level_facts_are_the_runs(mixed):
    found = decisions.read_dataset(mixed / FILE)
    record = json.loads((mixed / RECORD).read_text(encoding="utf-8"))
    nemar = record["extensions"]["nemar"]
    assert found["format"] == "nemar.floor-decisions-dataset.v1"
    assert found["recipe"] == {"id": "nemar-floor", "version": PINNED_RECIPE_VERSION}
    assert found["dataset"] == nemar["dataset"]
    assert found["engine"] == {
        "package": nemar["engine"]["package"],
        "version": nemar["engine"]["version"],
    }
    assert found["input"] == "bids"
    data = (mixed / TABLE).read_bytes()
    assert found["recordings_table"] == {
        "location": TABLE,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }


def test_a_recording_the_floor_failed_or_skipped_is_its_row_alone(mixed):
    found = decisions.read_dataset(mixed / FILE)
    failed = decisions.recording_of(found, GARBAGE)
    assert failed["recording"] == {"path": GARBAGE, "datatype": "eeg"}
    assert failed["row"] == {
        "status": "failed",
        "code": "load_failed",
        "step": "load",
        "detail": failed["row"]["detail"],
        "line_hz": None,
    }
    skipped = decisions.recording_of(found, UNSUPPORTED)
    assert skipped["row"]["code"] == "unsupported_format"
    for document in (failed, skipped):
        assert all(
            document[key] is None for key in decisions.KEYS if key not in decisions.OUTCOME_KEYS
        )
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.recording_of(found, "sub-99/eeg/sub-99_task-a_eeg.edf")
    assert caught.value.reason == "recording_absent"


def test_a_succeeded_recordings_document_is_the_one_read_from_its_files(mixed):
    found = decisions.read_dataset(mixed / FILE)
    rows = {row["path"]: row for row in table.read_rows(mixed / TABLE, COLUMNS)}
    for path in (FIXTURE, SMOKE):
        record_path = path.rsplit("_", 1)[0] + "_desc-nemarfloor_signalJourney.json"
        assert decisions.recording_of(found, path) == decisions.from_product(
            mixed, record_path, decisions.untexted(rows[path])
        )
    assert decisions.recording_of(found, SMOKE)["bad_windows"] is None  # the window step skipped
    assert decisions.recording_of(found, FIXTURE)["bad_windows"]


def test_the_dataset_record_lists_the_file_by_its_digest(mixed):
    record = json.loads((mixed / RECORD).read_text(encoding="utf-8"))
    data = (mixed / FILE).read_bytes()
    assert record["extensions"]["nemar"]["dataset_files"] == [
        {
            "role": "decisions.json",
            "location": FILE,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
    ]


def test_the_file_is_canonical_json_with_no_clock(mixed):
    data = (mixed / FILE).read_bytes()
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 1
    found = decisions.loads_dataset(data)
    assert decisions.dataset_text(found).encode("utf-8") == data
    for word in ("executionDate", "run_id", "started_utc", "finished_utc"):
        assert word.encode() not in data


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f["recordings"].append(f["recordings"][0]),
        lambda f: f.update(format="nemar.floor-decisions.v1"),
        lambda f: f.update(input="hdf5"),
        lambda f: f.pop("engine"),
        lambda f: f["recordings"][-1]["recipe"].update(version="1.0.0-b1"),
        lambda f: f["recordings"][-1]["bad_windows"][0].__setitem__(0, 1),
    ],
)
def test_a_file_changed_after_it_was_written_is_refused(mixed, change):
    found = json.loads((mixed / FILE).read_bytes())
    change(found)
    with pytest.raises(decisions.DecisionsError):
        decisions.verify_dataset(found)
    with pytest.raises(decisions.DecisionsError):
        decisions.loads_dataset(json.dumps(found).encode("utf-8"))


def test_bytes_that_are_not_the_canonical_form_are_refused(mixed):
    found = json.loads((mixed / FILE).read_bytes())
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.loads_dataset(json.dumps(found, indent=2).encode("utf-8"))
    assert caught.value.reason == "format"


def test_a_product_whose_files_disagree_with_its_rows_is_refused_and_names_no_value(
    mixed, tmp_path
):
    """The file is built from the product: a recording file changed after the record was written is
    refused, and the whole file with it."""
    copy = tmp_path / "product"
    shutil.copytree(mixed, copy)
    channels = copy / FIXTURE.replace("_eeg.edf", "_desc-nemarfloor_channels.tsv")
    channels.write_text(channels.read_text(encoding="utf-8").replace("bad", "good", 1))
    rows = table.read_rows(copy / TABLE, COLUMNS)
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.for_dataset(
            copy,
            "nemarfloor",
            rows,
            recipe={"id": "nemar-floor", "version": PINNED_RECIPE_VERSION},
            dataset={},
            engine={"package": "eegprep", "version": "0"},
            input_kind="bids",
            table={"location": TABLE, "sha256": "0" * 64, "size": 0},
        )
    assert caught.value.reason == "file_digest"
