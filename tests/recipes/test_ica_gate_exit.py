"""A dataset nemar-ica's data gate rules out whole ends with its own exit and the gate document.

Real runs of the command on dataset directories of real ``.set`` files (``write_set``) short enough
for the gate: 20 channels for 10 s at 250 Hz (rank 19, 2,500 frames, K 6.93: ``insufficient_data``)
and 8 channels for 6 s (rank 7, 1,500 frames, K 30.6, but under 8 s the floor skips Zapline-plus:
``line_noise_not_removed``). The floor runs in the job, or is replayed from the decisions file a real
``nemar-floor`` run wrote (``--floor-decisions``). The owner's ruling of 2026-12-02: such a dataset is
recorded once and never retried (nemar-cli's ``terminalEntryExits``), and the gate document is what the
concatenation agent of nemarOrg/nemar-process#145 reads.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from nemar_process import cli as command
from recipe_support import correlated_channels, touch_tree, write_set

IDENTITY = ["--dataset-id", "xx000001", "--dataset-version", "v1.0.0", "--run-id", "t"]
GATE = "desc-nemarica_datagate.json"
RECORD = "desc-nemarica_signalJourney.json"
SHORT = "sub-01/eeg/sub-01_task-x_eeg.set"  # insufficient_data
SHORTER = "sub-02/eeg/sub-02_task-x_eeg.set"  # insufficient_data
LINE = "sub-03/eeg/sub-03_task-x_eeg.set"  # line_noise_not_removed
GARBAGE = "sub-04/eeg/sub-04_task-x_eeg.edf"  # fails at load
UNSUPPORTED = "sub-05/eeg/sub-05_task-x_eeg.cnt"  # skipped for its format


def dataset(root: Path, *names: str) -> Path:
    shapes = {SHORT: (20, 10), SHORTER: (16, 8), LINE: (8, 6)}
    for index, name in enumerate(names):
        path = root / name
        if name in shapes:
            channels, seconds = shapes[name]
            data = correlated_channels(np.random.default_rng(index), channels, 250 * seconds)
            write_set(path, data, srate=250.0)
        elif name == GARBAGE:
            path.parent.mkdir(parents=True)
            path.write_bytes(b"this is not an EDF file" * 50)
        else:
            touch_tree(root, [name])
    return root


def run(cli, ds: Path, out: Path, *extra) -> tuple[int, dict, dict, str]:
    code, stdout, _ = cli(
        "run",
        "nemar-ica",
        "--dataset-dir",
        ds,
        "--out",
        out,
        *IDENTITY,
        "--ica-max-iter",
        "5",
        *extra,
    )
    gate = json.loads((out / GATE).read_text(encoding="utf-8"))
    record = json.loads((out / RECORD).read_text(encoding="utf-8"))["extensions"]["nemar"]
    return code, gate, record, json.loads(stdout.strip().splitlines()[-1])["result"]


def test_the_exit_numbers_are_past_the_launchers_and_distinct():
    assert command.EXIT_ICA_NEEDS_CONCATENATION == 17
    assert command.EXIT_ICA_LINE_NOISE_NOT_REMOVED == 18
    assert command.GATED_EXITS == {"ica_needs_concatenation": 17, "ica_line_noise_not_removed": 18}


def test_a_dataset_with_too_little_data_per_recording_needs_concatenation(cli, tmp_path):
    ds = dataset(tmp_path / "ds", SHORT, SHORTER, LINE)
    code, gate, record, word = run(cli, ds, tmp_path / "out")
    assert (code, word) == (17, "ica_needs_concatenation")
    assert record["data_gate"] == {
        "outcome": "ica_needs_concatenation",
        "insufficient_data": 2,
        "line_noise_not_removed": 1,
        "document": GATE,
    }
    assert gate["format"] == "nemar.ica-data-gate.v1"
    assert gate["outcome"] == "ica_needs_concatenation"
    assert (gate["min_frames_per_squared_rank"], gate["ideal_frames_per_squared_rank"]) == (20, 30)
    assert gate["floor"] == {
        "source": "in_job",
        "recipe": {"id": "nemar-floor", "version": "1.0.0-b3"},
    }
    by_path = {entry["path"]: entry for entry in gate["recordings"]}
    assert set(by_path) == {SHORT, SHORTER, LINE}
    assert by_path[SHORT] == {
        "path": SHORT,
        "detail": "insufficient_data",
        "n_good_channels": 20,
        "frames": 2500,
        "rank": 19,
        "frames_per_squared_rank": round(2500 / 361, 4),
        "frames_needed": 20 * 361 - 2500,
        "floor": None,
    }
    assert (by_path[SHORTER]["rank"], by_path[SHORTER]["frames"]) == (15, 2000)
    assert by_path[SHORTER]["frames_needed"] == 20 * 225 - 2000
    # its K clears the gate: it lacks no frames, it lacks its line's removal
    assert (by_path[LINE]["detail"], by_path[LINE]["frames_needed"]) == (
        "line_noise_not_removed",
        0,
    )
    # only the insufficient_data recordings are pooled
    assert gate["pooled"] == {
        "recordings": 2,
        "frames": 4500,
        "rank_min": 15,
        "rank_max": 19,
        "frames_per_squared_rank_at_rank_min": 20.0,
        "frames_per_squared_rank_at_rank_max": round(4500 / 361, 4),
        "clears_min_at_rank_min": True,
        "clears_min_at_rank_max": False,
    }


def test_a_dataset_whose_every_line_was_left_in_has_its_own_exit(cli, tmp_path):
    code, gate, record, word = run(cli, dataset(tmp_path / "ds", LINE), tmp_path / "out")
    assert (code, word) == (18, "ica_line_noise_not_removed")
    assert record["data_gate"]["outcome"] == gate["outcome"] == "ica_line_noise_not_removed"
    assert gate["pooled"] is None


def test_recordings_skipped_for_their_format_do_not_change_the_gated_end(cli, tmp_path):
    code, gate, _, _ = run(cli, dataset(tmp_path / "ds", SHORT, UNSUPPORTED), tmp_path / "out")
    assert (code, gate["outcome"]) == (17, "ica_needs_concatenation")
    assert [entry["path"] for entry in gate["recordings"]] == [SHORT]


def test_a_failed_recording_beside_gated_ones_keeps_exit_4(cli, tmp_path):
    """The ruling keeps a mix as it was: one genuine failure makes the dataset a counted failure, and
    the gate document still lists the gated recordings."""
    code, gate, record, word = run(cli, dataset(tmp_path / "ds", SHORT, GARBAGE), tmp_path / "out")
    assert (code, word) == (4, "no_recording_succeeded")
    assert gate["outcome"] is record["data_gate"]["outcome"] is None
    assert [entry["path"] for entry in gate["recordings"]] == [SHORT]


def test_the_stored_floor_names_the_derivative_each_gated_recording_came_from(cli, tmp_path):
    ds = dataset(tmp_path / "ds", SHORT, LINE)
    floor = tmp_path / "floor"
    code, _, _ = cli("run", "nemar-floor", "--dataset-dir", ds, "--out", floor, *IDENTITY)
    assert code == 0
    decisions = floor / "desc-nemarfloor_decisions.json"
    found = json.loads(decisions.read_text(encoding="utf-8"))
    code, gate, record, word = run(cli, ds, tmp_path / "out", "--floor-decisions", decisions)
    outcomes = (word, record["data_gate"]["outcome"], gate["outcome"])
    assert (code, *outcomes) == (17, *["ica_needs_concatenation"] * 3)
    sha = hashlib.sha256(decisions.read_bytes()).hexdigest()
    assert gate["floor"]["source"] == "stored"
    assert gate["floor"]["file_sha256"] == sha
    documents = {d["recording"]["path"]: d for d in found["recordings"]}
    for entry in gate["recordings"]:
        document = documents[entry["path"]]
        assert entry["floor"] == {
            "decisions_file_sha256": sha,
            "path": entry["path"],
            "record_content_sha256": document["record"]["content_sha256"],
            "plan_hash": document["plan_hash"],
        }
    assert {e["path"]: e["detail"] for e in gate["recordings"]} == {
        SHORT: "insufficient_data",
        LINE: "line_noise_not_removed",
    }


@pytest.mark.parametrize("names", [(SHORT,), (LINE,)], ids=["needs concatenation", "line left in"])
def test_aggregate_rebuilds_the_gate_and_ends_the_same(cli, tmp_path, names):
    ds = dataset(tmp_path / "ds", *names)
    code, gate, _, _ = run(cli, ds, tmp_path / "out")
    merged = tmp_path / "merged"
    again, _, _ = cli("aggregate", "nemar-ica", "--in", tmp_path / "out", "--out", merged)
    assert again == code
    rebuilt = json.loads((merged / GATE).read_text(encoding="utf-8"))
    # a merge ran no recording and states no floor; everything else is the run's
    assert rebuilt == {**gate, "floor": None}


def test_the_time_budget_outranks_a_gated_end_and_one_success_ends_it():
    nothing = {"discovered": 2, "succeeded": 0, "failed": 0, "skipped": 2}
    gated = "ica_needs_concatenation"
    assert command.exit_for(nothing, 0, gated=gated) == (17, gated)
    assert command.exit_for(nothing, 0, unfinished=1, gated=gated)[0] == 9
    assert command.exit_for(nothing, 2, gated=gated)[0] == 7
    one = {"discovered": 2, "succeeded": 1, "failed": 0, "skipped": 1}
    assert command.exit_for(one, 0, gated=gated) == (0, "ok")
