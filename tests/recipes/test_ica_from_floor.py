"""``nemar-ica`` starts from the stored floor (card P2 of nemarOrg/nemar-process#137).

The floor runs on the tiny recording (the EEG fixture cut to 8 channels and 60 seconds, as in
``test_nemar_ica.py``), its product is written and its dataset decisions file is built from that
product as the command builds it (``decisions.for_dataset``). nemar-ica then runs on the same recording
twice, its floor run in the job and replayed from that file (``--floor-decisions``):

* gate I2 on the CPU: the two give the same working copy, ASR state, decomposition and files, and their
  records differ only in where the floor came from (``extensions.nemar.ica.floor``) and the clock;
* the lineage the record states, and the dataset record's summary;
* every refusal, each made by editing the real decisions file: the run's (``run_refused: <word>``,
  exit 2, nothing written) through the command, and the recording's (``floor_refused`` at
  ``floor_decisions``), with a recording the floor failed or skipped keeping the floor's own end;
* two runs from the stored floor give the same bytes.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import platform
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import recipe_support
from floor_replay_support import resigned
from nemar_process import cli as command
from nemar_process.common import determinism, device, files, io, records, versions
from nemar_process.common.errors import RecordingError, RecordingSkipped
from nemar_process.common.recipe import Identity, RunRefused
from nemar_process.nemar_floor import decisions
from nemar_process.nemar_floor import outputs as floor_outputs
from nemar_process.nemar_floor import steps as floor_steps
from nemar_process.nemar_floor.pipeline import process as floor_process
from nemar_process.nemar_ica import floor_source, outputs, pipeline, steps
from nemar_process.nemar_ica import recipe as ica_recipe
from nemar_process.nemar_ica.options import Settings
from recipe_support import DATASET, DATASET_ID, DATASET_VERSION, ROOT, SOURCE_COMMIT, make_context
from test_nemar_ica import TINY, cut_fixture, dataset_record_of, record_of, run_context, table_of
from views_support import make_host

FLOOR_IMAGE = "sha256:" + "f" * 64
RELEASED_B5_ENGINE = {
    "package": "eegprep",
    "version": "0.5.0+172b4d483ba64782a42a27fcc928162a39708db7",
}
TABLE = {"location": "desc-nemarfloor_recordings.tsv", "sha256": "0" * 64, "size": 0}
LINEAGE = (
    "source",
    "recipe",
    "file_sha256",
    "record_content_sha256",
    "plan_hash",
    "input_digest",
    "image_digest",
)


def floor_file(found: dict, path: Path) -> Path:
    """A dataset decisions file with the content ``found``, in its canonical bytes."""
    files.write_text(path, decisions.dataset_text(found))
    return path


@pytest.fixture(scope="module")
def stored_floor(tmp_path_factory):
    """The floor's product of the tiny recording and its dataset decisions file."""
    root = tmp_path_factory.mktemp("floor")
    (recording,) = io.discover(DATASET)
    context = make_context()
    directory = root / "product"
    with determinism.pinned_threads():
        loaded = cut_fixture()
        inputs = loaded.inputs
        result = floor_process(loaded)
        product = floor_outputs.write_product(recording, context, directory, result, inputs)
    found = decisions.for_dataset(
        directory,
        "nemarfloor",
        [product.row],
        recipe={"id": floor_steps.RECIPE_ID, "version": floor_steps.RECIPE_VERSION},
        dataset={"id": DATASET_ID, "version": DATASET_VERSION, "source_commit": SOURCE_COMMIT},
        engine=context.engine,
        input_kind="bids",
        table=TABLE,
        image_digest=FLOOR_IMAGE,
    )
    path = floor_file(found, root / "desc-nemarfloor_decisions.json")
    return path, found, product, recording


@dataclasses.dataclass
class Written:
    """A recording's product with the directory it was written into."""

    product: Any
    directory: Path

    def __getattr__(self, name: str) -> Any:
        return getattr(self.product, name)


def ica_run(directory: Path, stored: floor_source.StoredFloor | None, **given):
    """nemar-ica on the tiny recording, its floor run here (``stored`` None) or replayed from the
    stored file, as ``outputs.produce`` runs it: (the decomposition, the product)."""
    context = run_context(**{**TINY, **given})
    recording = io.discover(DATASET)[0]
    settings = Settings.from_options(context.options)
    with determinism.pinned_threads(settings.threads), command.quiet():
        document = None if stored is None else floor_source.document_for(stored, recording.path)
        loaded = cut_fixture()
        inputs = loaded.inputs
        fit = pipeline.process(loaded, settings, device.resolve("cpu"), floor_document=document)
        product = outputs.write_product(
            recording,
            context,
            directory,
            fit,
            inputs,
            profile="archive",
            lineage=floor_source.lineage(
                stored, document, fit.floor_plan_hash, inputs, context.identity.image_digest
            ),
        )
    return fit, Written(product, directory)


@pytest.fixture(scope="module")
def both(stored_floor, tmp_path_factory):
    path = stored_floor[0]
    stored = floor_source.read(str(path))
    in_job = ica_run(tmp_path_factory.mktemp("in-job"), None)
    replayed = ica_run(tmp_path_factory.mktemp("stored"), stored)
    again = ica_run(tmp_path_factory.mktemp("stored-again"), stored)
    return in_job, replayed, again, stored


# ---- gate I2: the decomposition from the stored floor is the decomposition on the floor run here ----


def test_i2_the_working_copy_asr_and_decomposition_are_the_same_bytes(both):
    (job, _), (stored, _), _, _ = both
    assert job.floor_result.work.keys() == stored.floor_result.work.keys()
    for name in ("data", "icaweights", "icasphere", "icawinv", "icachansind"):
        left, right = np.asarray(job.eeg[name]), np.asarray(stored.eeg[name])
        assert left.dtype == right.dtype, name
        assert left.shape == right.shape, name
        assert left.tobytes() == right.tobytes(), name
    assert job.asr_text == stored.asr_text
    assert job.bursts == stored.bursts
    assert job.good_channels == stored.good_channels
    assert job.variance_pct == stored.variance_pct
    assert np.array_equal(job.probabilities, stored.probabilities)
    assert job.window == stored.window
    assert job.decomposition_input == stored.decomposition_input


def test_i2_the_plan_and_the_floor_plan_hash_are_the_stored_floors(both, stored_floor):
    (job, _), (stored, _), _, _ = both
    _, found, floor_product, _ = stored_floor
    assert job.floor_result.plan.hash() == stored.floor_result.plan.hash()
    # the floor's part of nemar-ica's plan is the floor's own plan: its hash is the stored floor's
    assert job.floor_plan_hash == stored.floor_plan_hash
    assert stored.floor_plan_hash == found["recordings"][0]["plan_hash"]
    assert stored.floor_plan_hash == floor_product.record["extensions"]["nemar"]["plan_hash"]


def test_i2_every_file_but_the_record_is_the_same_bytes(both):
    (_, job), (_, stored), _, _ = both
    assert sorted(job.files) == sorted(stored.files)
    differ = [
        name
        for name in job.files
        if not name.endswith("_signalJourney.json")
        and (job.directory / name).read_bytes() != (stored.directory / name).read_bytes()
    ]
    assert differ == []


def without_lineage_and_clock(record: dict) -> dict:
    """The record less where the floor came from and the clock (the run's and each step's). The
    engine stamp holds no thread pool (a runner fact), so it is compared whole."""
    found = copy.deepcopy(record)
    found["extensions"]["nemar"]["ica"].pop("floor")
    found["pipelineInfo"].pop("executionDate")
    for step in found["processingSteps"]:
        step.pop("executionDateTime")
    return found


def test_i2_the_records_differ_only_in_the_floors_lineage_and_the_clock(both):
    (_, job), (_, stored), _, _ = both
    assert without_lineage_and_clock(job.record) == without_lineage_and_clock(stored.record)
    assert job.record != stored.record  # the lineage says which floor it was
    row_job, row_stored = dict(job.row), dict(stored.row)
    assert row_job.pop("record_content_sha256") != row_stored.pop("record_content_sha256")
    assert row_job == row_stored


# ---- the lineage -------------------------------------------------------------------------------


def test_the_record_says_the_floor_was_replayed_from_the_stored_file(both, stored_floor):
    _, (fit, product), _, stored = both
    path, found, floor_product, _ = stored_floor
    lineage = product.record["extensions"]["nemar"]["ica"]["floor"]
    document = found["recordings"][0]
    assert tuple(lineage) == (*LINEAGE, "engine")
    assert lineage == {
        "source": "stored",
        "recipe": {"id": "nemar-floor", "version": floor_steps.RECIPE_VERSION},
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "record_content_sha256": records.content_sha256(floor_product.record),
        "plan_hash": fit.floor_plan_hash,
        "input_digest": floor_source.input_digest(document["inputs"]),
        "image_digest": FLOOR_IMAGE,
        "engine": found["engine"],
    }
    assert lineage["record_content_sha256"] == floor_product.row["record_content_sha256"]
    assert stored.sha256 == lineage["file_sha256"]


def test_the_record_says_the_floor_ran_in_the_job(both):
    (fit, product), (_, replayed), _, _ = both
    lineage = product.record["extensions"]["nemar"]["ica"]["floor"]
    assert tuple(lineage) == LINEAGE
    assert lineage == {
        "source": "in_job",
        "recipe": {"id": "nemar-floor", "version": floor_steps.RECIPE_VERSION},
        "file_sha256": None,
        "record_content_sha256": None,
        "plan_hash": fit.floor_plan_hash,
        "input_digest": replayed.record["extensions"]["nemar"]["ica"]["floor"]["input_digest"],
        "image_digest": make_context().identity.image_digest,
    }


def test_the_lineage_is_in_the_record_and_never_in_ica_json(both):
    _, (_, product), _, _ = both
    (name,) = [n for n in product.files if n.endswith("_ica.json")]
    written = json.loads((product.directory / name).read_text(encoding="utf-8"))
    assert "floor" not in written
    assert outputs.LINEAGE_FACTS == ("floor",)


def test_the_dataset_record_summarizes_the_floor_the_run_was_given(both, stored_floor):
    path, found, _, _ = stored_floor
    stored = both[3]
    context = dataclasses.replace(
        run_context(**TINY), options={**run_context(**TINY).options, "floor_decisions": stored}
    )
    facts = ica_recipe.run_facts(context)["floor"]
    assert facts == {
        "source": "stored",
        "recipe": found["recipe"],
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "file_size": path.stat().st_size,
        "dataset": found["dataset"],
        "engine": found["engine"],
        "image_digest": FLOOR_IMAGE,
        "input": "bids",
        "recordings_table": TABLE,
        "n_recordings": 1,
    }
    assert ica_recipe.run_facts(run_context(**TINY))["floor"] == {
        "source": "in_job",
        "recipe": {"id": "nemar-floor", "version": floor_steps.RECIPE_VERSION},
    }


# ---- determinism ---------------------------------------------------------------------------------


def test_two_runs_from_the_stored_floor_write_the_same_bytes(both):
    _, (_, first), (_, second), _ = both
    assert sorted(first.files) == sorted(second.files)
    for name in first.files:
        if name.endswith("_signalJourney.json"):
            continue
        assert (first.directory / name).read_bytes() == (second.directory / name).read_bytes(), name
    assert without_lineage_and_clock(first.record) == without_lineage_and_clock(second.record)
    assert (
        first.record["extensions"]["nemar"]["ica"]["floor"]
        == (second.record["extensions"]["nemar"]["ica"]["floor"])
    )


# ---- the run's refusals: run_refused: <word>, exit 2, nothing written ---------------------------


def refused_run(floor: Path, out: Path, *identity: str) -> tuple[int, str]:
    arguments = [
        "run",
        "nemar-ica",
        "--dataset-dir",
        str(DATASET),
        "--out",
        str(out),
        "--dataset-id",
        DATASET_ID,
        "--dataset-version",
        DATASET_VERSION,
        "--source-commit",
        SOURCE_COMMIT,
        *identity,
        "--floor-decisions",
        str(floor),
        "--ica-device",
        "cpu",
    ]
    err = StringIO()
    with redirect_stdout(StringIO()), redirect_stderr(err):
        code = command.main(arguments)
    return code, err.getvalue()


def edited(found: dict, change) -> dict:
    copied = copy.deepcopy(found)
    change(copied)
    return copied


def other_floor_version(found: dict) -> None:
    found["recipe"]["version"] = "1.0.0-b2"
    for document in found["recordings"]:
        document["recipe"]["version"] = "1.0.0-b2"
        resigned(document)


def unknown_floor_version(found: dict, version: str) -> None:
    """A version outside the accepted set, close to one in it: the set is matched exactly."""
    found["recipe"]["version"] = version
    for document in found["recordings"]:
        document["recipe"]["version"] = version
        resigned(document)


def other_dataset_version(found: dict) -> None:
    found["dataset"]["version"] = "v2.0.0"
    for document in found["recordings"]:
        document["dataset"]["version"] = "v2.0.0"


@pytest.mark.parametrize(
    ("change", "word"),
    [
        (other_floor_version, "floor_version_refused"),
        (lambda f: unknown_floor_version(f, "1.0.0-b8"), "floor_version_refused"),
        (lambda f: unknown_floor_version(f, "1.0.0-b4"), "floor_version_refused"),
        (lambda f: unknown_floor_version(f, "1.0.0-b3"), "floor_version_refused"),
        (lambda f: unknown_floor_version(f, "1.0.0-b5 "), "floor_version_refused"),
        (lambda f: unknown_floor_version(f, "1.0.0-B5"), "floor_version_refused"),
        (lambda f: f["engine"].update(version="0.4.0"), "floor_engine_differs"),
        (other_dataset_version, "floor_dataset_differs"),
        (lambda f: f.update(input="zarr"), "floor_input_differs"),
    ],
    ids=[
        "version",
        "b8",
        "b4, the last floor before b5",
        "b3",
        "b5 and a space",
        "upper-case b5",
        "engine",
        "dataset",
        "input",
    ],
)
def test_a_floor_that_is_not_the_runs_refuses_the_run_and_writes_nothing(
    stored_floor, tmp_path, change, word
):
    found = stored_floor[1]
    path = floor_file(edited(found, change), tmp_path / "decisions.json")
    code, err = refused_run(path, tmp_path / "out")
    assert (code, err.strip()) == (2, "run_refused: {}".format(word))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "spoil",
    [
        lambda data: data.replace(b"}", b"} ", 1),  # not the canonical bytes
        lambda data: data[: len(data) // 2],  # cut short
        lambda data: data.replace(b'"bad"', b'"good"', 1),  # a channel changed after it was read
        None,  # no file there
    ],
    ids=["not_canonical", "truncated", "content_changed", "missing"],
)
def test_a_decisions_file_that_cannot_serve_refuses_the_run_and_writes_nothing(
    stored_floor, tmp_path, spoil
):
    path = tmp_path / "decisions.json"
    if spoil is not None:
        path.write_bytes(spoil(stored_floor[0].read_bytes()))
    code, err = refused_run(path, tmp_path / "out")
    assert (code, err.strip()) == (2, "run_refused: floor_decisions_unusable")
    assert not (tmp_path / "out").exists()


def test_the_run_is_held_to_its_own_dataset(stored_floor, tmp_path):
    code, err = refused_run(stored_floor[0], tmp_path / "out", "--dataset-id", "on000001")
    assert (code, err.strip()) == (2, "run_refused: floor_dataset_differs")


def identity(**given: str | None) -> Identity:
    return Identity(
        dataset_id=given.get("dataset_id", DATASET_ID),
        dataset_version=given.get("dataset_version", DATASET_VERSION),
        source_commit=given.get("source_commit", SOURCE_COMMIT),
        image_digest=None,
        run_id="r",
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d.update(recording=None), id="recording null"),
        pytest.param(lambda d: d.update(recording={}), id="recording empty"),
        pytest.param(lambda d: d["row"].update(code=["step_failed"]), id="code not text"),
        pytest.param(lambda d: d["row"].update(status={"failed": 1}), id="status not text"),
    ],
)
def test_a_malformed_canonical_file_is_unusable_and_never_raises(tmp_path, change):
    """A file in its canonical bytes whose recording or row is malformed is read as unusable (its
    word) and refuses the run ``floor_decisions_unusable``: ``read`` never raises."""
    row = {
        "path": "sub-01/eeg/sub-01_task-x_eeg.set",
        "datatype": "eeg",
        "status": "failed",
        "code": "step_failed",
        "step": "bad_channels",
        "detail": "ValueError",
    }
    found = decisions.for_dataset(
        tmp_path,
        floor_source.FLOOR_LABEL,
        [row],
        recipe={"id": floor_steps.RECIPE_ID, "version": floor_steps.RECIPE_VERSION},
        dataset={"id": DATASET_ID, "version": DATASET_VERSION, "source_commit": SOURCE_COMMIT},
        engine={"package": "eegprep", "version": versions.distribution_version("eegprep")},
        input_kind="bids",
        table=TABLE,
    )
    change(found["recordings"][0])
    path = tmp_path / "decisions.json"
    path.write_text(determinism.canonical_json(found) + "\n", encoding="ascii")
    stored = floor_source.read(str(path))
    assert stored.found is None
    assert stored.word in ("recording_format", "row_format")
    with pytest.raises(RunRefused) as caught:
        floor_source.admit(stored, identity(), "bids")
    assert caught.value.word == floor_source.UNUSABLE


def test_admit_takes_the_floor_of_the_run_and_names_each_refusal(stored_floor):
    stored = floor_source.read(str(stored_floor[0]))
    assert floor_source.admit(stored, identity(), "bids") is stored
    for given, kind, word in (
        ({"source_commit": None}, "bids", "floor_dataset_differs"),
        ({}, "zarr", "floor_input_differs"),
    ):
        with pytest.raises(RunRefused) as caught:
            floor_source.admit(stored, identity(**given), kind)
        assert caught.value.word == word
    assert stored_floor[1]["engine"]["version"] == versions.distribution_version("eegprep")


def test_the_product_directory_serves_as_the_file_with_its_table(stored_floor, tmp_path):
    """Given the floor's product directory, the table beside the file is held to it too."""
    path, found, _, _ = stored_floor
    directory = tmp_path / "floor"
    directory.mkdir()
    (directory / TABLE["location"]).write_bytes(b"")
    table = {
        "location": TABLE["location"],
        "sha256": hashlib.sha256(b"").hexdigest(),
        "size": 0,
    }
    floor_file(edited(found, lambda f: f.update(recordings_table=table)), directory / path.name)
    stored = floor_source.read(str(directory))
    assert stored.word is None
    assert stored.found is not None
    assert stored.found["recordings_table"] == table
    (directory / TABLE["location"]).write_bytes(b"x")
    assert floor_source.read(str(directory)).word == "table_digest"


# ---- the recording's refusals: floor_refused at floor_decisions ----------------------------------


def refusal(stored_floor, tmp_path, change) -> RecordingError:
    found = edited(stored_floor[1], change)
    stored = floor_source.read(str(floor_file(found, tmp_path / "decisions.json")))
    assert stored.word is None  # the file itself is usable
    with pytest.raises(RecordingError) as caught:
        ica_run(tmp_path / "out", stored)
    return caught.value


def outcome(error: RecordingError) -> tuple:
    return (error.status, error.code, error.step, error.detail)


def test_a_recording_the_file_does_not_list_is_refused_absent(stored_floor, tmp_path):
    def absent(found):
        found["recordings"] = []

    assert outcome(refusal(stored_floor, tmp_path, absent)) == (
        "failed",
        "floor_refused",
        "floor_decisions",
        "recording_absent",
    )


def test_a_recording_the_floor_read_otherwise_is_refused_input_mismatch(stored_floor, tmp_path):
    def other_input(found):
        (entry,) = [e for e in found["recordings"][0]["inputs"] if "sha256" in e][:1]
        entry["sha256"] = "0" * 64

    assert outcome(refusal(stored_floor, tmp_path, other_input)) == (
        "failed",
        "floor_refused",
        "floor_decisions",
        "input_mismatch",
    )


@pytest.mark.parametrize(
    "equivalent_engine", [False, True], ids=["same-engine", "equivalent-engine"]
)
def test_decisions_the_recording_contradicts_are_refused_replay_mismatch(
    stored_floor, tmp_path, equivalent_engine
):
    _, found, _, recording = stored_floor
    found = copy.deepcopy(found)
    if equivalent_engine:
        found["engine"] = RELEASED_B5_ENGINE
    document = found["recordings"][0]
    row = next(r for r in document["channels"] if r["status"] == "good")
    row.update(status="bad", nemar_reason="ransac")
    resigned(document)

    path = floor_file(found, tmp_path / "decisions.json")
    stored = floor_source.admit(floor_source.read(str(path)), identity(), "bids")
    context = run_context(**TINY)
    with determinism.pinned_threads(), command.quiet(), pytest.raises(RecordingError) as caught:
        outputs.produce(
            recording, context, tmp_path / "out", cut_fixture(), profile="archive", stored=stored
        )
    assert outcome(caught.value) == (
        "failed",
        "floor_refused",
        "floor_decisions",
        "replay_mismatch",
    )


def test_a_document_that_does_not_hold_to_itself_is_refused_record_mismatch(stored_floor):
    """A file whose document was changed is refused whole (``floor_decisions_unusable``); handed to
    the recording directly, the changed document is refused ``record_mismatch``."""
    document = copy.deepcopy(stored_floor[1]["recordings"][0])
    row = next(r for r in document["channels"] if r["status"] == "good")
    row["status"] = "bad"
    settings = Settings.from_options(run_context(**TINY).options)
    with pytest.raises(RecordingError) as caught:
        pipeline.process(cut_fixture(), settings, device.resolve("cpu"), floor_document=document)
    assert outcome(caught.value) == (
        "failed",
        "floor_refused",
        "floor_decisions",
        "record_mismatch",
    )


@pytest.mark.parametrize(
    "row",
    [
        {"status": "failed", "code": "load_failed", "step": "load", "detail": "ValueError"},
        {"status": "skipped", "code": "no_signal_channels", "step": None, "detail": None},
    ],
    ids=["failed", "skipped"],
)
def test_a_recording_the_floor_did_not_succeed_on_keeps_the_floors_own_end(
    stored_floor, tmp_path, row
):
    recording = stored_floor[3]

    def floor_ended(found):
        found["recordings"] = [
            decisions.from_row({"path": recording.path, "datatype": "eeg", "line_hz": None, **row})
        ]

    error = refusal(stored_floor, tmp_path, floor_ended)
    assert isinstance(error, RecordingSkipped) is (row["status"] == "skipped")
    assert outcome(error) == (row["status"], row["code"], row["step"], row["detail"])


def test_the_command_writes_the_refused_recordings_row(stored_floor, tmp_path):
    """Through the command, a recording the stored floor does not list ends with its row and nothing
    else of it is written."""
    found = edited(stored_floor[1], lambda f: f.update(recordings=[]))
    path = floor_file(found, tmp_path / "decisions.json")
    out = tmp_path / "out"
    code, _ = refused_run(path, out)
    assert code == 4  # no recording succeeded
    (line,) = (out / "desc-nemarica_recordings.tsv").read_text(encoding="utf-8").splitlines()[1:]
    cells = line.split("\t")
    assert cells[2:6] == ["failed", "floor_refused", "floor_decisions", "recording_absent"]
    assert not list(out.glob("sub-*"))
    dataset = json.loads((out / "desc-nemarica_signalJourney.json").read_text(encoding="utf-8"))
    assert dataset["extensions"]["nemar"]["floor"]["source"] == "stored"


# ---- the dataset's mains ----------------------------------------------------------------------------


def test_the_replayed_result_names_the_mains_the_stored_floor_decided_with(both, stored_floor):
    """The mains is read from the stored floor's filters, never decided again: the replayed result,
    the row and what a quality plugin is handed name the same frequency."""
    _, (fit, _), _, _ = both
    row = stored_floor[1]["recordings"][0]["row"]
    line = stored_floor[1]["recordings"][0]["filters"]["lineNoise"]
    assert floor_outputs.line_frequency(fit.floor_result) == row["line_hz"] == line["mainsHz"] == 60
    assert fit.floor_result.line["mainsBasis"] == line["mainsBasis"] == "declared"
    assert outputs.plugin_inputs(fit, make_host())["nemar-floor"] == {"line_hz": 60}
    assert floor_steps.RECIPE_VERSION in steps.FLOOR_VERSIONS_ACCEPTED


def test_only_the_floors_since_its_last_change_of_decision_are_replayed():
    """1.0.0-b5 changed the floor's decisions (the line-noise step, the flat-line rule, the window
    step's call), so nothing of an earlier floor is reused; 1.0.0-b6 changed none (the golden
    decisions moved by their version alone), and what 1.0.0-b8 decides anew is refused recording by
    recording, so the accepted set is every version since b5."""
    assert floor_steps.RECIPE_VERSION in steps.FLOOR_VERSIONS_ACCEPTED
    assert (
        frozenset({"1.0.0-b5", "1.0.0-b6", "1.0.0-b7", "1.0.0-b8"}) == steps.FLOOR_VERSIONS_ACCEPTED
    )


@pytest.fixture(scope="module")
def stored_b5_floor(tmp_path_factory):
    """The floor's product of the tiny recording made by this code under the 1.0.0-b5 label, as a floor
    stored at b5 was made (the same decisions, its plan hashed under b5), and its decisions file."""
    root = tmp_path_factory.mktemp("floor-b5")
    (recording,) = io.discover(DATASET)
    context = make_context()
    directory = root / "product"
    b5 = dataclasses.replace(floor_outputs.INFO, version="1.0.0-b5")
    with determinism.pinned_threads():
        loaded = cut_fixture()
        inputs = loaded.inputs
        result = floor_process(loaded, recipe_version="1.0.0-b5")
        product = floor_outputs.write_product(
            recording, context, directory, result, inputs, info=b5
        )
    found = decisions.for_dataset(
        directory,
        "nemarfloor",
        [product.row],
        recipe={"id": floor_steps.RECIPE_ID, "version": "1.0.0-b5"},
        dataset={"id": DATASET_ID, "version": DATASET_VERSION, "source_commit": SOURCE_COMMIT},
        engine=context.engine,
        input_kind="bids",
        table=TABLE,
        image_digest=FLOOR_IMAGE,
    )
    path = floor_file(found, root / "desc-nemarfloor_decisions.json")
    return path, found, product


def test_a_floor_stored_at_b5_is_replayed_as_the_floor_run_in_the_job(
    both, stored_b5_floor, tmp_path
):
    """nemar-ica 1.0.0-b6 admits and replays a floor stored at 1.0.0-b5: the run takes it (``admit``,
    which a version outside ``FLOOR_VERSIONS_ACCEPTED`` refuses), the working copy and the decomposition
    are the floor run in the job's, and the floor's part of the plan is the stored b5 floor's own hash."""
    (job, _), _, _, _ = both
    path, found, product = stored_b5_floor
    assert found["recipe"] == {"id": "nemar-floor", "version": "1.0.0-b5"}
    stored = floor_source.read(str(path))
    assert floor_source.admit(stored, identity(), "bids") is stored
    fit, written = ica_run(tmp_path / "out", stored)
    for name in ("data", "icaweights", "icasphere", "icawinv", "icachansind"):
        assert np.asarray(job.eeg[name]).tobytes() == np.asarray(fit.eeg[name]).tobytes(), name
    assert fit.floor_plan_hash == product.record["extensions"]["nemar"]["plan_hash"]
    assert fit.floor_plan_hash != job.floor_plan_hash  # hashed under b5, not the job's b6
    floor = written.record["extensions"]["nemar"]["ica"]["floor"]
    assert floor["recipe"] == {"id": "nemar-floor", "version": "1.0.0-b5"}


# ---- the stored floor is shared, never copied per recording -----------------------------------------


def test_the_stored_floor_is_shared_by_every_recordings_options_and_never_copied(stored_floor):
    """The command gives each recording a deep copy of the run's options (``cli.frozen``): the stored
    floor in them is the same object, so a dataset's decisions file is not copied once per recording
    (a run would be quadratic in its recordings). Each recording gets a copy of its own document only,
    found by one lookup."""
    path, found, _, recording = stored_floor
    stored = floor_source.read(str(path))
    options = command.frozen({"floor_decisions": stored, "ica_threads": 1})
    assert options["floor_decisions"] is stored
    assert copy.deepcopy(stored) is stored
    assert copy.copy(stored) is stored
    assert stored.by_path == {recording.path: 0}
    document = floor_source.document_for(stored, recording.path)
    assert document == found["recordings"][0]
    document["row"]["status"] = "changed"
    assert floor_source.document_for(stored, recording.path) == found["recordings"][0]


def test_a_large_file_is_looked_up_once_per_recording(stored_floor, tmp_path):
    """Two thousand recordings (the fixture's document under other paths): copying the options and
    finding one recording's document stays a constant cost, the per-recording cost S1 sizes."""
    found = edited(stored_floor[1], lambda f: None)
    template = found["recordings"][0]
    found["recordings"] = [
        {
            **copy.deepcopy(template),
            "recording": {**template["recording"], "path": "r{}.edf".format(i)},
        }
        for i in range(2000)
    ]
    stored = floor_source.read(str(floor_file(found, tmp_path / "large.json")))
    assert stored.word is None
    assert command.frozen({"floor_decisions": stored})["floor_decisions"] is stored
    assert len(stored.by_path) == 2000
    assert floor_source.document_for(stored, "r1999.edf")["recording"]["path"] == "r1999.edf"


# The decisions file of a floor stored at 1.0.0-b5 by released code: nemar-process tag v0.1.10 (commit 8df99f0e,
# the source of image 0.1.10, the first with nemar-floor 1.0.0-b5), run on the fixture dataset (its README).
RELEASED_B5_DECISIONS = (
    ROOT / "tests" / "fixtures" / "floor-b5-released" / "desc-nemarfloor_decisions.json"
)
# The plan hash of the fixture's floor at 1.0.0-b5, as the released b5 golden files pinned it
# (tests/recipes/golden/nemar-floor-1.0.0-b5/decisions.json before the move to b6).
RELEASED_B5_PLAN_HASH = "sha256:1626deae4b81381531871f67edb9a76a77245e17968cdfe6f8ec988c0011455f"
# The released file is platform-bound (its README): the replay holds the drift kernel's SHA-256 and the
# Zapline-plus factors byte for byte, and released code run on macOS (arm64) writes different ones, so
# the released case replays only on Linux x86-64, where production runs the recipes. In CI
# ``NEMAR_REQUIRE_RELEASED_REPLAY=1`` (the recipe-shards job) turns that skip into a failure.
# Released code made it under eegprep 172b4d48 (sccn/eegprep#1061's merge); this run's eegprep is develop at
# 67ee52f3, which ``floor_source.FLOOR_ENGINE_EQUIVALENTS`` declares equivalent, and the released case is that
# entry's proof.
RELEASED_REPLAY_PLATFORM = sys.platform == "linux" and platform.machine() in ("x86_64", "AMD64")
REQUIRE_RELEASED_REPLAY = os.environ.get("NEMAR_REQUIRE_RELEASED_REPLAY") == "1"
NO_RELEASED_REPLAY_REASON = (
    "the released b5 floor (tests/fixtures/floor-b5-released) was printed on Linux x86-64 and its "
    "replay holds the drift kernel and the Zapline-plus factors byte for byte, which differ on {} {}: "
    "the released case runs on Linux x86-64 and is required in CI".format(
        sys.platform, platform.machine()
    )
)


def synthetic_b5_parent(root: Path) -> tuple[Path, str | None, str, dict]:
    """The floor's product made by this code under the b5 label (as ``stored_b5_floor``, on the whole
    recording), its decisions file, the source commit it names, its recording's plan hash and its engine
    (this run's)."""
    (recording,) = io.discover(DATASET)
    context = make_context()
    b5 = dataclasses.replace(floor_outputs.INFO, version="1.0.0-b5")
    with determinism.pinned_threads():
        loaded = recipe_support.loaded_fixture()
        inputs = loaded.inputs
        result = floor_process(loaded, recipe_version="1.0.0-b5")
        product = floor_outputs.write_product(
            recording, context, root / "floor", result, inputs, info=b5
        )
    found = decisions.for_dataset(
        root / "floor",
        "nemarfloor",
        [product.row],
        recipe={"id": floor_steps.RECIPE_ID, "version": "1.0.0-b5"},
        dataset={"id": DATASET_ID, "version": DATASET_VERSION, "source_commit": SOURCE_COMMIT},
        engine=context.engine,
        input_kind="bids",
        table=TABLE,
        image_digest=FLOOR_IMAGE,
    )
    path = floor_file(found, root / "desc-nemarfloor_decisions.json")
    return path, SOURCE_COMMIT, found["recordings"][0]["plan_hash"], found["engine"]


def released_b5_parent(root: Path) -> tuple[Path, str | None, str, dict]:
    """The released b5 decisions file as it is (it names no source commit: its run was given none)."""
    found = json.loads(RELEASED_B5_DECISIONS.read_text(encoding="utf-8"))
    return (
        RELEASED_B5_DECISIONS,
        found["dataset"]["source_commit"],
        found["recordings"][0]["plan_hash"],
        found["engine"],
    )


@pytest.fixture(scope="module", params=["synthetic", "released"])
def b5_parent_run(request, tmp_path_factory):
    """nemar-ica 1.0.0-b6, the command, on the whole fixture recording, given a floor stored at 1.0.0-b5: one
    made here by this code under the b5 label, and the one released code wrote (``RELEASED_B5_DECISIONS``), so
    a change of the decisions format cannot pass on a synthetic parent alone. (the product, the parent's plan
    hash, the parent's engine, the case)."""
    if request.param == "released" and not RELEASED_REPLAY_PLATFORM:
        if REQUIRE_RELEASED_REPLAY:
            pytest.fail("NEMAR_REQUIRE_RELEASED_REPLAY=1 but " + NO_RELEASED_REPLAY_REASON)
        pytest.skip(NO_RELEASED_REPLAY_REASON)
    root = tmp_path_factory.mktemp("b5-parent-" + request.param)
    make = synthetic_b5_parent if request.param == "synthetic" else released_b5_parent
    path, source_commit, plan_hash, engine = make(root)
    out = root / "product"
    arguments = [
        "run",
        "nemar-ica",
        "--dataset-dir",
        str(DATASET),
        "--out",
        str(out),
        "--dataset-id",
        DATASET_ID,
        "--dataset-version",
        DATASET_VERSION,
        *([] if source_commit is None else ["--source-commit", source_commit]),
        "--floor-decisions",
        str(path),
        "--ica-device",
        "cpu",
        "--ica-max-iter",
        "5",
        "--ica-threads",
        "1",
    ]
    err = StringIO()
    with redirect_stdout(StringIO()), redirect_stderr(err):
        code = command.main(arguments)
    assert code == 0, err.getvalue()[-2000:]
    return out, plan_hash, engine, request.param


def test_both_b5_parents_have_the_released_b5_plan_hash(b5_parent_run):
    """The synthetic parent is the released b5's floor, not a look-alike: its recording's plan hash is the one
    the released b5 golden files pinned, and the released file's is the same."""
    _, plan_hash, _, _ = b5_parent_run
    assert plan_hash == RELEASED_B5_PLAN_HASH


def test_a_b5_floor_parent_replays_every_recording_and_both_engines_are_recorded(b5_parent_run):
    """Every recording of the parent replays (none is ``floor_refused``, ``replay_mismatch`` included), and
    the dataset and recording records state both engines. The released parent's is eegprep
    172b4d48, declared equivalent to this run's, and the synthetic parent's is this run's own."""
    product, _, parent_engine, case = b5_parent_run
    rows = table_of(product)
    assert rows
    assert [(row["status"], row["code"]) for row in rows] == [("succeeded", files.MISSING)] * len(
        rows
    )
    nemar = dataset_record_of(product)
    run_engine = {"package": "eegprep", "version": versions.distribution_version("eegprep")}
    assert {key: nemar["engine"][key] for key in run_engine} == run_engine
    assert nemar["floor"]["engine"] == parent_engine
    if case == "released":
        assert parent_engine == RELEASED_B5_ENGINE
    else:
        assert parent_engine == run_engine
    assert run_engine != RELEASED_B5_ENGINE
    assert floor_source.engine_admitted(parent_engine, run_engine)
    recording = record_of(product)
    assert {key: recording["engine"][key] for key in run_engine} == run_engine
    assert recording["ica"]["floor"]["engine"] == parent_engine


def test_a_b6_run_on_a_b5_floor_parent_keeps_every_runner_fact_in_its_runner_file(b5_parent_run):
    """The lead's condition on accepting b5 floors (card B6): nemar-ica 1.0.0-b6 replaying a floor stored at
    1.0.0-b5 writes its runner facts to its runner file and to no other file, as a run on a b6 floor does; the
    b5 parent's own records, which hold its thread facts, are not part of the product."""
    import test_runner_facts as facts

    product, plan_hash, _, _ = b5_parent_run
    files = facts.product_files(product)
    record = json.loads(
        next(
            data
            for location, data in files.items()
            if location.endswith("_signalJourney.json") and "/" in location
        )
    )
    assert record["extensions"]["nemar"]["ica"]["floor"]["recipe"] == {
        "id": "nemar-floor",
        "version": "1.0.0-b5",
    }
    assert record["extensions"]["nemar"]["ica"]["floor"]["source"] == "stored"
    assert record["extensions"]["nemar"]["ica"]["floor"]["plan_hash"] == plan_hash
    assert [location for location in files if facts.is_private(location)] == [
        "desc-nemarica_runner.json"
    ]
    assert facts.problems(files, "nemarica") == {}
