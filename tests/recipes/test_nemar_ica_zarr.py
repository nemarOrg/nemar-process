"""``nemar-ica --input zarr`` against the local stand-in for NEMAR's Zarr hosts, on stores that declare no
electrode positions.

A store whose dataset has no electrodes file carries no positions, so eegprep-lean's ``to_eeg`` builds
label-only channel locations and ICLabel has no scalp map: eegprep's ``topoplot`` raises on every channel,
and the recording ends ``step_failed`` at ``iclabel`` with the detail ``iclabel_no_locations``, found right
after the floor and before ASR and the fit, with nothing written (the owner decided that eegprep's own
rule stays: at least two distinct located channels pass, none or one fails). The stand-in's stores here carry no root attributes;
the same run on stores that declare positions, where ICLabel's probabilities are written, is in
``test_zarr_locations.py``. The Zarr input itself works: the index is checked, the store is read in full
and named by its content and its locations, and the dataset record states what was read and what was asked
for.
"""

from __future__ import annotations

import contextlib
import hashlib
import io as stdlib_io
import json
from pathlib import Path

import pytest
import zarr_support as z
from nemar_process import cli as command
from nemar_process import sj
from nemar_process.common import records, zarr_hosts, zarr_input
from recipe_support import PINNED_ICA_RECIPE_VERSION
from zarr_support import no_fence, routing, served  # noqa: F401  fixtures

ARGS = [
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
    "--ica-max-iter",
    "5",
    "--recording",
    z.EEG_ONE,
]


@pytest.fixture(scope="module")
def ran(served, tmp_path_factory):  # noqa: F811
    out = tmp_path_factory.mktemp("product")
    stand_in = z.StandIn(served.port)
    served.requested.clear()
    served.policy = z.default_policy
    patch = pytest.MonkeyPatch()
    patch.setattr(zarr_input, "fetch_https", stand_in.fetch)
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    patch.delenv("NEMAR_DEVICE", raising=False)
    patch.delenv("NEMAR_DEVICE_REASON", raising=False)
    try:
        captured = stdlib_io.StringIO()
        with contextlib.redirect_stdout(captured):
            code = command.main(["run", "nemar-ica", "--input", "zarr", "--out", str(out), *ARGS])
    finally:
        patch.undo()
    return code, json.loads(captured.getvalue().strip().splitlines()[-1]), out


def rows_of(out: Path) -> list[dict[str, str]]:
    lines = (out / "desc-nemarica_recordings.tsv").read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    return [dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:]]


def test_a_store_without_electrode_locations_fails_before_the_fit_and_leaves_no_files(ran):
    code, line, out = ran
    assert code == 4  # nothing succeeded
    assert line["recipe"] == "nemar-ica"
    assert line["result"] == "no_recording_succeeded"
    assert line["counts"] == {"discovered": 1, "failed": 1, "skipped": 0, "succeeded": 0}
    (row,) = rows_of(out)
    assert (row["status"], row["code"], row["step"], row["detail"]) == (
        "failed",
        "step_failed",
        "iclabel_locations",
        "iclabel_no_locations",
    )
    assert not [p for p in out.rglob("*") if p.is_file() and p.name.startswith("sub-")]


def test_the_dataset_record_still_says_what_was_read_and_what_was_asked_for(ran):
    _, _, out = ran
    record = json.loads((out / "desc-nemarica_signalJourney.json").read_text(encoding="utf-8"))
    nemar = record["extensions"]["nemar"]
    assert nemar["recipe"] == {"id": "nemar-ica", "version": PINNED_ICA_RECIPE_VERSION}
    assert nemar["input"]["kind"] == "zarr"
    assert nemar["input"]["profile"] == "serving"
    stores = z.input_stores(out, "nemarica")
    assert stores["stores"] == [z.EEG_ONE]
    assert stores["stores_unread"] == []  # the store was read in full: it has a digest
    assert stores["stores_unread_rows"] == []
    assert [row["path"] for row in stores["stores_content"]] == [z.EEG_ONE]
    assert nemar["input"]["input_digest_scheme"] == "nemar.input-digest.v3"
    assert nemar["input"]["input_digest"] == zarr_input.input_digest_v3(
        stores["stores_content"], []
    )
    assert nemar["reader"].startswith("eegprep-lean@")
    # the store wrote no record of its own: the dataset record keeps the reader's (no positions)
    assert stores["reader_locations"] == {z.EEG_ONE: None}
    assert nemar["devices"] == {}
    assert nemar["ica_run"]["engine"] == "pamica-torch"
    assert nemar["ica_run"]["max_iter"] == 5
    assert nemar["engine"]["ica_engine"] == "pamica-torch"
    assert records.check(record, sj.validator()) == []


def test_the_zarr_input_is_a_variant_of_the_same_recipe_with_the_same_steps():
    from nemar_process.nemar_ica import RECIPE

    zarr = RECIPE.reading("zarr")
    assert (zarr.id, zarr.version, zarr.label) == (RECIPE.id, RECIPE.version, RECIPE.label)
    bids_steps = [step.step_id for step in RECIPE.dataset_steps()]
    zarr_steps = [step.step_id for step in zarr.dataset_steps()]
    assert bids_steps == zarr_steps
    assert zarr.dataset_steps()[0].function == "eegprep_lean.load_recording"
    assert RECIPE.dataset_steps()[0].function == "eegprep.pop_load_frombids"


def test_stores_the_time_budget_left_out_are_unread_rows_with_the_code_time_budget(
    served,  # noqa: F811
    tmp_path,
):
    """A budget of a nanosecond starts no recording: no store is loaded, so each takes its code from
    its row of the table (``time_budget``) and its group from the index, and the digest is of those
    two unread lines alone, written out here from the definition."""
    out = tmp_path / "product"
    stand_in = z.StandIn(served.port)
    served.policy = z.default_policy
    patch = pytest.MonkeyPatch()
    patch.setattr(zarr_input, "fetch_https", stand_in.fetch)
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    patch.delenv("NEMAR_DEVICE", raising=False)
    patch.delenv("NEMAR_DEVICE_REASON", raising=False)
    try:
        with contextlib.redirect_stdout(stdlib_io.StringIO()):
            code = command.main(
                [
                    "run",
                    "nemar-ica",
                    "--input",
                    "zarr",
                    "--out",
                    str(out),
                    *ARGS,
                    "--recording",
                    z.EEG_TWO,
                    "--time-budget-s",
                    "1e-9",
                ]
            )
    finally:
        patch.undo()
    assert code == 9  # the budget left recordings out
    assert [(row["status"], row["code"]) for row in rows_of(out)] == [
        ("skipped", "time_budget")
    ] * 2
    record = json.loads((out / "desc-nemarica_signalJourney.json").read_text(encoding="utf-8"))
    nemar = z.dataset_input(out, "nemarica")
    assert nemar["stores_content"] == []
    assert nemar["stores_unread_rows"] == [
        {"path": z.EEG_ONE, "group": "eeg_250hz", "code": "time_budget"},
        {"path": z.EEG_TWO, "group": "eeg_250hz", "code": "time_budget"},
    ]
    text = "nemar.input-digest.v3\n" + "".join(
        "{}\teeg_250hz\tunread\ttime_budget\n".format(path) for path in (z.EEG_ONE, z.EEG_TWO)
    )
    assert nemar["input_digest"] == "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    assert records.check(record, sj.validator()) == []
