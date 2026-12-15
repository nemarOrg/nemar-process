"""``nemar-import``: a recording eegprep reads succeeds, one it cannot read fails at ``load``.

Real runs on the real fixture through the command, in this process: no stand-in for the loader.
"""

from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from nemar_process import cli as command
from nemar_process import sj
from nemar_process.common import records
from nemar_process.nemar_import import RECIPE, steps
from nemar_process.nemar_import import recipe as import_recipe
from recipe_support import DATASET, RECORDING, copy_fixture, tree_digest

STEM = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarimport"


def run(dataset, out):
    stdout = StringIO()
    with redirect_stdout(stdout), redirect_stderr(StringIO()):
        code = command.main(
            ["run", "nemar-import", "--dataset-dir", str(dataset), "--out", str(out)]
        )
    return code, json.loads(stdout.getvalue().splitlines()[-1])


def table_rows(out):
    lines = (out / "desc-nemarimport_recordings.tsv").read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    return [dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:]]


def test_a_recording_eegprep_reads_succeeds_with_a_valid_record(tmp_path):
    before = tree_digest(DATASET)
    code, summary = run(DATASET, tmp_path / "product")
    assert code == 0
    assert summary["counts"] == {"discovered": 1, "failed": 0, "skipped": 0, "succeeded": 1}
    assert tree_digest(DATASET) == before  # the source is only read
    (row,) = table_rows(tmp_path / "product")
    assert (row["path"], row["status"], row["code"]) == (RECORDING, "succeeded", "n/a")
    assert (row["n_channels"], row["n_samples"], row["srate_hz"]) == ("22", "56400", "200.000000")
    record = json.loads((tmp_path / "product" / (STEM + "_signalJourney.json")).read_text())
    assert records.check(record, sj.validator()) == []
    assert [step["stepId"] for step in record["processingSteps"]] == list(steps.STEP_ORDER)
    report = json.loads((tmp_path / "product" / (STEM + "_import.json")).read_text())
    assert report["imported"] is True
    assert report["nChannels"] == 22
    assert row["plan_hash"] == record["extensions"]["nemar"]["plan_hash"]


def test_a_recording_eegprep_cannot_read_fails_at_load_and_writes_no_file(tmp_path):
    dataset = copy_fixture(tmp_path / "dataset")
    recording = dataset / RECORDING
    recording.write_bytes(recording.read_bytes()[:100])  # the header is cut short
    _code, summary = run(dataset, tmp_path / "product")
    assert summary["counts"] == {"discovered": 1, "failed": 1, "skipped": 0, "succeeded": 0}
    (row,) = table_rows(tmp_path / "product")
    assert (row["status"], row["code"], row["step"]) == ("failed", "load_failed", "load")
    assert not (tmp_path / "product" / (STEM + "_import.json")).exists()
    assert not (tmp_path / "product" / (STEM + "_signalJourney.json")).exists()


def test_the_recipe_states_one_step_at_the_import_checkpoint():
    assert RECIPE.checkpoints == (("import", ("load",)),)
    assert [step.step_id for step in import_recipe.dataset_steps()] == ["load"]
    assert RECIPE.inputs == ("bids",)
