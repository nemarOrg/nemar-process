"""A dataset nemar-ica's data gate rules out whole ends with exit 17 and the gate document.

Real runs of the command on dataset directories of real ``.set`` files (``write_set``) short enough
for the gate: 20 channels for 10 s at 250 Hz (rank 19, 2,500 frames, K 6.93) and 16 for 8 s (rank 15,
2,000 frames) are ``insufficient_data``; 2 channels (rank 1) are ``rank_too_low``; 8 channels for 6 s
(rank 7, 1,500 frames, K 30.6) pass the gate though the floor skips Zapline-plus under 8 s, and are
decomposed with the warning ``line_noise_beyond_floor``. The floor runs in the job, or is replayed from
the decisions file a real ``nemar-floor`` run wrote (``--floor-decisions``). The owner's rulings of
2026-12-02: a dataset the gate rules out whole is recorded once and never retried (nemar-cli's
``terminalEntryExits``), the gate document is what the concatenation step of nemarOrg/nemar-process#145
reads, and a line the floor left in is a warning, not a gate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from nemar_process import cli as command
from recipe_support import correlated_channels, sphere_positions, touch_tree, write_set

IDENTITY = ["--dataset-id", "xx000001", "--dataset-version", "v1.0.0", "--run-id", "t"]
GATE = "desc-nemarica_datagate.json"
RECORD = "desc-nemarica_signalJourney.json"
SHORT = "sub-01/eeg/sub-01_task-x_eeg.set"  # insufficient_data
SHORTER = "sub-02/eeg/sub-02_task-x_eeg.set"  # insufficient_data
LINE = "sub-03/eeg/sub-03_task-x_eeg.set"  # decomposed, line_noise_beyond_floor
GARBAGE = "sub-04/eeg/sub-04_task-x_eeg.edf"  # fails at load
UNSUPPORTED = "sub-05/eeg/sub-05_task-x_eeg.cnt"  # skipped for its format
RANK = "sub-06/eeg/sub-06_task-x_eeg.set"  # rank_too_low
NO_WARNINGS = {"line_noise_beyond_floor": 0}


def dataset(root: Path, *names: str) -> Path:
    shapes = {SHORT: (20, 10), SHORTER: (16, 8), LINE: (8, 6), RANK: (2, 30)}
    for index, name in enumerate(names):
        path = root / name
        if name in shapes:
            channels, seconds = shapes[name]
            data = correlated_channels(np.random.default_rng(index), channels, 250 * seconds)
            # positions, so ICLabel can make its scalp maps for the one that is decomposed
            labels = ["Ch{}".format(i + 1) for i in range(channels)]
            write_set(
                path,
                data,
                srate=250.0,
                labels=labels,
                locations=sphere_positions(labels),
                all_coordinates=True,
            )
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


def test_the_one_gated_exit_is_past_the_launchers():
    assert command.EXIT_ICA_DATA_GATED == 17
    assert command.GATED_EXITS == {"ica_data_gated": 17}


def test_a_dataset_the_gate_rules_out_whole_ends_17_and_says_what_concatenation_can_help(
    cli, tmp_path
):
    ds = dataset(tmp_path / "ds", SHORT, SHORTER, RANK)
    code, gate, record, word = run(cli, ds, tmp_path / "out")
    assert (code, word) == (17, "ica_data_gated")
    assert record["data_gate"] == {
        "outcome": "ica_data_gated",
        "concatenation_candidate": True,
        "insufficient_data": 2,
        "rank_too_low": 1,
        "warnings": NO_WARNINGS,
        "document": GATE,
    }
    assert gate["format"] == "nemar.ica-data-gate.v1"
    assert (gate["outcome"], gate["concatenation_candidate"]) == ("ica_data_gated", True)
    assert (gate["min_rank"], gate["min_frames_per_squared_rank"]) == (2, 20)
    assert gate["ideal_frames_per_squared_rank"] == 30
    assert gate["counts"] == {"insufficient_data": 2, "rank_too_low": 1}
    assert gate["floor"] == {
        "source": "in_job",
        "recipe": {"id": "nemar-floor", "version": "1.0.0-b3"},
    }
    by_path = {entry["path"]: entry for entry in gate["recordings"]}
    assert by_path[SHORT] == {
        "path": SHORT,
        "detail": "insufficient_data",
        "concatenation_helps": True,
        "n_good_channels": 20,
        "frames": 2500,
        "rank": 19,
        "frames_per_squared_rank": round(2500 / 361, 4),
        "frames_needed": 20 * 361 - 2500,
        "floor": None,
    }
    assert (by_path[SHORTER]["rank"], by_path[SHORTER]["frames"]) == (15, 2000)
    assert by_path[SHORTER]["frames_needed"] == 20 * 225 - 2000
    # more frames never raise a rank: concatenation cannot help it, and it is not pooled
    assert by_path[RANK]["detail"] == "rank_too_low"
    assert (by_path[RANK]["concatenation_helps"], by_path[RANK]["frames_needed"]) == (False, None)
    assert by_path[RANK]["rank"] == 1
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
    assert (gate["warnings"], gate["warning_counts"]) == ([], NO_WARNINGS)


def test_a_dataset_of_too_low_ranks_ends_17_and_is_no_concatenation_candidate(cli, tmp_path):
    code, gate, record, word = run(cli, dataset(tmp_path / "ds", RANK), tmp_path / "out")
    assert (code, word) == (17, "ica_data_gated")
    assert (
        record["data_gate"]["concatenation_candidate"] is gate["concatenation_candidate"] is False
    )
    assert gate["pooled"] is None


def test_a_line_left_in_is_a_warning_and_the_recording_is_decomposed(cli, tmp_path):
    """One recording the gate let through, its line left in, is a success: the run ends 0, and the gate
    document and the dataset record count its warning beside the gated recording."""
    code, gate, record, word = run(cli, dataset(tmp_path / "ds", SHORT, LINE), tmp_path / "out")
    assert (code, word) == (0, "ok")
    assert gate["outcome"] is record["data_gate"]["outcome"] is None
    assert gate["concatenation_candidate"] is False
    assert [entry["path"] for entry in gate["recordings"]] == [SHORT]
    assert (
        gate["warning_counts"] == record["data_gate"]["warnings"] == {"line_noise_beyond_floor": 1}
    )
    (warning,) = gate["warnings"]
    assert (warning["path"], warning["warning"], warning["floor_skip"]) == (
        LINE,
        "line_noise_beyond_floor",
        "too_short",
    )
    (path,) = (tmp_path / "out").rglob("sub-03_task-x_desc-nemarica_signalJourney.json")
    block = json.loads(path.read_text(encoding="utf-8"))["extensions"]["nemar"]["ica"]
    assert [{"path": LINE, **w} for w in block["warnings"]] == gate["warnings"]


def test_recordings_skipped_for_their_format_do_not_change_the_gated_end(cli, tmp_path):
    code, gate, _, _ = run(cli, dataset(tmp_path / "ds", SHORT, UNSUPPORTED), tmp_path / "out")
    assert (code, gate["outcome"]) == (17, "ica_data_gated")
    assert [entry["path"] for entry in gate["recordings"]] == [SHORT]


def test_a_failed_recording_beside_gated_ones_keeps_exit_4(cli, tmp_path):
    """The ruling keeps a mix as it was: one genuine failure makes the dataset a counted failure, and
    the gate document still lists the gated recordings."""
    code, gate, record, word = run(cli, dataset(tmp_path / "ds", SHORT, GARBAGE), tmp_path / "out")
    assert (code, word) == (4, "no_recording_succeeded")
    assert gate["outcome"] is record["data_gate"]["outcome"] is None
    assert gate["concatenation_candidate"] is False
    assert [entry["path"] for entry in gate["recordings"]] == [SHORT]


def test_the_stored_floor_names_the_derivative_each_gated_recording_came_from(cli, tmp_path):
    ds = dataset(tmp_path / "ds", SHORT, RANK)
    floor = tmp_path / "floor"
    code, _, _ = cli("run", "nemar-floor", "--dataset-dir", ds, "--out", floor, *IDENTITY)
    assert code == 0
    decisions = floor / "desc-nemarfloor_decisions.json"
    found = json.loads(decisions.read_text(encoding="utf-8"))
    code, gate, record, word = run(cli, ds, tmp_path / "out", "--floor-decisions", decisions)
    outcomes = (word, record["data_gate"]["outcome"], gate["outcome"])
    assert (code, *outcomes) == (17, *["ica_data_gated"] * 3)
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
        RANK: "rank_too_low",
    }


@pytest.mark.parametrize("names", [(SHORT,), (SHORT, LINE)], ids=["gated", "line left in"])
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
    gated = "ica_data_gated"
    assert command.exit_for(nothing, 0, gated=gated) == (17, gated)
    assert command.exit_for(nothing, 0, unfinished=1, gated=gated)[0] == 9
    assert command.exit_for(nothing, 2, gated=gated)[0] == 7
    one = {"discovered": 2, "succeeded": 1, "failed": 0, "skipped": 1}
    assert command.exit_for(one, 0, gated=gated) == (0, "ok")
