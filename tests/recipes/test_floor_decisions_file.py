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
    text = channels.read_text(encoding="utf-8")
    changed = text.replace("\tgood\t", "\tbad\t", 1)
    assert changed != text
    channels.write_text(changed)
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


# ---- the file's shapes, and the table beside it -----------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f["recipe"].update(id=7),
        lambda f: f["recipe"].update(extra="x"),
        lambda f: f["engine"].update(version=""),
        lambda f: f["engine"].pop("package"),
        lambda f: f["dataset"].update(version=1),
        lambda f: f["dataset"].pop("source_commit"),
        lambda f: f["dataset"].update(id="on000001"),  # no longer the succeeded recordings' dataset
        lambda f: f["recordings_table"].update(sha256="A" * 64),
        lambda f: f["recordings_table"].update(sha256="0" * 63),
        lambda f: f["recordings_table"].update(size=-1),
        lambda f: f["recordings_table"].update(size=True),
        lambda f: f["recordings_table"].update(location="../" + TABLE),
        lambda f: f["recordings_table"].update(location=""),
        lambda f: f.update(recordings={}),
        lambda f: f.update(image_digest="sha256:" + "A" * 64),
        lambda f: f.update(image_digest="sha256:" + "0" * 63),
        lambda f: f.update(image_digest="0" * 64),
        lambda f: f.update(image_digest=""),
        lambda f: f.update(image_digest=7),
        lambda f: f.pop("image_digest"),
    ],
)
def test_a_file_whose_run_level_shapes_are_wrong_is_refused(mixed, change):
    found = json.loads((mixed / FILE).read_bytes())
    decisions.verify_dataset(found)
    change(found)
    with pytest.raises(decisions.DecisionsError):
        decisions.verify_dataset(found)


def test_a_succeeded_recording_of_another_dataset_is_refused(mixed):
    found = json.loads((mixed / FILE).read_bytes())
    for document in found["recordings"]:
        if document["dataset"] is not None:
            document["dataset"] = {**document["dataset"], "version": "v9.9.9"}
            break
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.verify_dataset(found)
    assert caught.value.reason == "dataset"


def test_read_with_the_product_the_file_is_held_to_the_table_beside_it(mixed, tmp_path):
    assert decisions.read_product(mixed) == decisions.read_dataset(mixed / FILE)
    copy = tmp_path / "product"
    shutil.copytree(mixed, copy)
    with (copy / TABLE).open("a", encoding="utf-8") as table_file:
        table_file.write("\n")
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.read_product(copy)
    assert caught.value.reason == "table_digest"
    (copy / TABLE).unlink()
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.read_product(copy)
    assert caught.value.reason == "table_digest"
    (copy / FILE).unlink()
    with pytest.raises(decisions.DecisionsError) as caught:
        decisions.read_product(copy)
    assert caught.value.reason == "file_missing"


# ---- the command when the file cannot be built ------------------------------------------------


def test_a_product_the_file_cannot_be_read_from_ends_the_run_with_its_word_and_no_record(
    tmp_path, monkeypatch, cli
):
    """The floor as registered, but a recording's channel table changes after its record was written
    and before the dataset's documents are built (a disk that does not keep what it was given): the
    real builder refuses the product, the run exits 1 with the file and the refusal's word on standard
    error, and no dataset record or dataQuality document is written."""
    from dataclasses import replace

    from nemar_process import cli as command
    from nemar_process.common.recipe import DatasetDocument
    from nemar_process.nemar_floor import RECIPE
    from nemar_process.nemar_floor import recipe as floor

    def changed_then_built(recipe, directory, rows, context, table_info):
        channels = directory / FIXTURE.replace("_eeg.edf", "_desc-nemarfloor_channels.tsv")
        channels.write_text(channels.read_text(encoding="utf-8") + "X\tEEG\n", encoding="utf-8")
        return floor.decisions_text(recipe, directory, rows, context, table_info)

    refusing = replace(
        RECIPE, dataset_documents=(DatasetDocument("decisions", "json", changed_then_built),)
    )
    monkeypatch.setitem(command.REGISTRY, "nemar-floor", refusing)
    out = tmp_path / "o"
    dataset = copy_fixture(tmp_path / "on007823")
    code, stdout, err = cli("run", "nemar-floor", "--dataset-dir", dataset, "--out", out, *IDENTITY)
    assert code == 1
    assert err.strip().splitlines()[-1] == (
        "internal_error: DatasetDocumentRefused desc-nemarfloor_decisions.json file_digest"
    )
    assert stdout == ""
    assert not (out / RECORD).exists()
    assert not (out / FILE).exists()
    assert not (out / "desc-nemarfloor_dataquality.json").exists()
    assert (out / TABLE).is_file()  # the rows of the recordings that ran are kept


# ---- rows hold only words a reader accepts ----------------------------------------------------


@pytest.mark.parametrize(
    ("step", "detail", "written"),
    [
        ("load", "ValueError", ("load", "ValueError")),
        ("nemar-quality", "rank_too_low", ("nemar-quality", "rank_too_low")),
        (None, None, (None, None)),
        ("a step with spaces", "ValueError", ("invalid_step", "ValueError")),
        ("load", "a message: /path/to/file", ("load", "invalid_detail")),
        ("", "x" * 65, ("invalid_step", "invalid_detail")),
        (7, 8, ("invalid_step", "invalid_detail")),
    ],
)
def test_a_failed_rows_step_and_detail_are_words_and_its_document_can_be_made(
    step, detail, written
):
    from nemar_process import cli as command

    row = command.row_for("sub-01/eeg/sub-01_task-x_eeg.set", "failed", "step_failed", step, detail)
    assert (row["step"], row["detail"]) == written
    document = decisions.from_row(row)
    assert (document["row"]["step"], document["row"]["detail"]) == written


def test_the_file_names_the_image_the_run_was_told_it_ran_in(tmp_path):
    """``--image-digest`` reaches the decisions file (``image_digest``), which nemar-ica's lineage names
    as the stored floor's image; a run told none writes null (the ``mixed`` run)."""
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO

    from nemar_process import cli as command

    digest = "sha256:" + "c" * 64
    dataset = copy_fixture(tmp_path / "on007823")
    out = tmp_path / "product"
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        code = command.main(
            [
                "run",
                "nemar-floor",
                "--dataset-dir",
                str(dataset),
                "--out",
                str(out),
                *IDENTITY,
                "--image-digest",
                digest,
            ]
        )
    assert code == 0
    assert decisions.read_product(out)["image_digest"] == digest


def test_a_run_told_no_image_writes_null(mixed):
    assert decisions.read_dataset(mixed / FILE)["image_digest"] is None
