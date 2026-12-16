"""The dataset's mains: the recordings decide, then the declared value, then nothing.

The rule that turns counts into a mains is held to the 19 canary datasets' votes, written out below.
The survey is run by the command itself on small datasets of real BrainVision recordings
(``tests/mains_support.py``), each with the sidecar that declares, or does not declare, a power-line
frequency: nothing of the recipe is replaced.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import mains_support as ms
import pytest
from nemar_process.common import table
from nemar_process.nemar_floor import mains, steps
from nemar_process.nemar_floor.mains import Mains, Surveyed
from nemar_process.nemar_floor.recipe import BIDS_RECIPE
from recipe_support import ROOT

IDENTITY = ["--dataset-id", "on000001", "--dataset-version", "v1.0.0"]

# Dataset, surveyed, declared, notch votes at (50, 60), line votes at (50, 60), mains, basis: the 19
# canary datasets, counted from the 1.0.0-b4 evidence with the floor's own estimator and the two
# numbers of the rule (3.0 dB and -3.0 dB).
CANARY = [
    ("nm000109", 72, None, (72, 0), (0, 0), 50, "notch"),
    ("nm000112", 122, None, (0, 0), (98, 0), 50, "line"),
    ("nm000114", 179, None, (0, 5), (130, 0), 50, "line"),
    ("nm000115", 24, 50, (24, 0), (0, 0), 50, "notch"),
    ("nm000118", 9, 50, (0, 0), (0, 3), 60, "line"),
    ("nm000119", 47, 50, (0, 0), (44, 0), 50, "line"),
    ("nm000120", 55, 50, (0, 0), (54, 0), 50, "line"),
    ("nm000121", 110, 50, (31, 0), (15, 0), 50, "notch"),
    ("nm000122", 12, 50, (0, 0), (2, 0), 50, "line"),
    ("nm000123", 30, 50, (0, 0), (13, 0), 50, "line"),
    ("nm000124", 48, 50, (48, 0), (0, 0), 50, "notch"),
    ("nm000125", 0, 50, (0, 0), (0, 0), 50, "declared"),
    ("nm000126", 34, 50, (33, 0), (0, 0), 50, "notch"),
    ("nm000127", 240, 50, (0, 233), (1, 0), 60, "notch"),
    ("nm000128", 59, 50, (50, 0), (0, 0), 50, "notch"),
    ("nm000129", 70, 50, (70, 0), (0, 0), 50, "notch"),
    ("nm000130", 700, 50, (700, 0), (0, 0), 50, "notch"),
    ("nm000131", 22, 50, (22, 0), (0, 0), 50, "notch"),
    ("nm000132", 240, 60, (0, 0), (0, 229), 60, "line"),
]


def votes(notch=(0, 0), line=(0, 0), harmonic=(0, 0)):
    return {
        "notch": {50: notch[0], 60: notch[1]},
        "line": {50: line[0], 60: line[1]},
        "line_with_harmonic": {50: harmonic[0], 60: harmonic[1]},
    }


# ---- the rule: counts to a mains ----------------------------------------------------------------


@pytest.mark.parametrize("row", CANARY, ids=[row[0] for row in CANARY])
def test_the_counts_of_each_canary_dataset_give_its_mains(row):
    _name, surveyed, declared, notch, line, hz, basis = row
    assert mains.decide(votes(notch, line), surveyed, declared) == Mains(hz, basis)


@pytest.mark.parametrize("row", CANARY, ids=[row[0] for row in CANARY])
def test_the_same_counts_as_votes_with_harmonic_give_the_same_mains(row):
    _name, surveyed, declared, notch, line, hz, basis = row
    found = mains.decide(votes(notch, harmonic=line), surveyed, declared)
    assert found == Mains(hz, "line_with_harmonic" if basis == "line" else basis)


def test_the_canary_table_has_its_nineteen_rows_and_every_basis_but_two():
    assert len(CANARY) == len({row[0] for row in CANARY}) == 19
    assert {row[6] for row in CANARY} == {"notch", "line", "declared"}


def test_notch_votes_decide_only_from_a_tenth_of_the_surveyed():
    # 5 of 179 is under a tenth: the notch votes do not decide, and with no line vote nothing does
    assert mains.decide(votes(notch=(0, 5)), 179, None) == Mains(None, "undetermined")
    assert mains.decide(votes(notch=(0, 5)), 179, 50) == Mains(50, "declared")
    # 31 of 110 is over a tenth: they decide, before the line votes are read
    assert mains.decide(votes(notch=(31, 0), line=(0, 40)), 110, None) == Mains(50, "notch")
    # the edge: 18 of 180 is a tenth and decides, 17 of 180 does not
    assert mains.decide(votes(notch=(18, 0)), 180, None) == Mains(50, "notch")
    assert mains.decide(votes(notch=(17, 0)), 180, None) == Mains(None, "undetermined")


def test_a_count_decides_from_two_votes_and_twice_the_other():
    assert mains.decide(votes(line=(1, 0)), 1, None) == Mains(None, "undetermined")
    assert mains.decide(votes(line=(2, 0)), 2, None) == Mains(50, "line")
    assert mains.decide(votes(line=(2, 1)), 3, None) == Mains(50, "line")
    assert mains.decide(votes(line=(3, 2)), 5, None) == Mains(None, "undetermined")
    assert mains.decide(votes(line=(2, 4)), 6, None) == Mains(60, "line")
    assert mains.decide(votes(line=(2, 2)), 4, 60) == Mains(60, "declared")


def test_line_votes_with_harmonic_decide_only_added_to_the_plain_ones():
    # only votes with harmonic: the basis says so
    assert mains.decide(votes(harmonic=(4, 0)), 4, None) == Mains(50, "line_with_harmonic")
    # one plain vote cannot decide alone; with the harmonic ones it does
    found = mains.decide(votes(line=(1, 0), harmonic=(3, 0)), 4, 60)
    assert found == Mains(50, "line_with_harmonic")
    # plain votes that decide are read first
    assert mains.decide(votes(line=(0, 2), harmonic=(9, 0)), 11, None) == Mains(60, "line")


def test_a_recordings_votes_read_its_excess_and_its_stimulation():
    assert mains.votes_of({50: 3.0, 60: -3.0}) == {50: "line", 60: "notch"}
    assert mains.votes_of({50: 2.999, 60: -2.999}) == {}
    assert mains.votes_of({50: None, 60: 9.0}) == {60: "line"}
    # 12.5 Hz times 4 sits on 50 Hz; 12 Hz times 5 on 60 Hz; 9.25 Hz has no multiple near either; and
    # 10 Hz has one on both (times 5 and times 6)
    assert mains.votes_of({50: 9.0, 60: 9.0}, (12.5,)) == {50: "line_with_harmonic", 60: "line"}
    both = {50: "line_with_harmonic", 60: "line_with_harmonic"}
    assert mains.votes_of({50: 9.0, 60: 9.0}, (10.0,)) == both
    assert mains.votes_of({50: 9.0, 60: 9.0}, (12.0,)) == {50: "line", 60: "line_with_harmonic"}
    assert mains.votes_of({50: 9.0, 60: 9.0}, (9.25,)) == {50: "line", 60: "line"}
    assert mains.harmonic_at((12.4,), 50.0)  # 49.6 Hz: within 0.5 Hz
    assert mains.harmonic_at((16.5,), 50.0)  # 49.5 Hz: exactly 0.5 Hz away counts
    assert not mains.harmonic_at((16.49,), 50.0)  # 49.47 Hz: not
    assert not mains.harmonic_at((12.37,), 50.0)  # 49.48 Hz: not
    assert mains.measured({50: None, 60: 0.0})
    assert not mains.measured({50: None, 60: None})


def test_stimulation_frequencies_are_the_numeric_keys_between_3_and_45():
    listed = {"10.25": 15, "9.75": 15, "rest": 4, "2.5": 1, "45": 2, "45.5": 2, "nan": 1}
    assert mains.stimulation_frequencies(listed) == (9.75, 10.25, 45.0)
    assert mains.stimulation_frequencies(None) == ()
    assert mains.stimulation_frequencies(["10"]) == ()


def test_a_dataset_whose_only_line_votes_are_with_harmonic_gets_that_basis():
    recordings = [Surveyed({50: 8.0, 60: 0.1}, (10.0, 12.5), None) for _ in range(3)]
    block = mains.block_of(recordings)
    assert (block["mains_hz"], block["basis"]) == (50, "line_with_harmonic")
    assert block["votes"]["line_with_harmonic"] == {"50": 3, "60": 0}
    assert block["votes"]["line"] == {"50": 0, "60": 0}
    assert block["stimulation_harmonic_at_mains"] is True
    # the same recordings declaring no stimulation: plain votes, and no harmonic at the mains
    plain = mains.block_of([Surveyed({50: 8.0, 60: 0.1}, (), None) for _ in range(3)])
    assert (plain["basis"], plain["stimulation_harmonic_at_mains"]) == ("line", False)


def test_the_declared_value_is_one_value_of_50_or_60_that_every_stating_recording_states():
    assert mains.declared_value([50, 50.0, None]) == 50
    assert mains.declared_value([60]) == 60
    assert mains.declared_value([50, 60, 50]) is None  # they disagree
    assert mains.declared_value([None, None]) is None
    assert mains.declared_value([55, 55]) is None  # one value, and not a mains
    assert mains.declared_value([]) is None


def test_recordings_that_disagree_on_the_declared_value_leave_the_dataset_without_one():
    recordings = [
        Surveyed({50: 0.2, 60: 0.1}, (), 50),
        Surveyed({50: 0.2, 60: 0.1}, (), 60),
        Surveyed({50: 0.2, 60: 0.1}, (), 50),
    ]
    block = mains.block_of(recordings)
    assert (block["mains_hz"], block["basis"], block["declared_hz"]) == (
        None,
        "undetermined",
        None,
    )
    assert block["declared_differs"] is False
    agreed = mains.block_of([Surveyed({50: 0.2, 60: 0.1}, (), 50) for _ in range(3)])
    assert (agreed["mains_hz"], agreed["basis"], agreed["declared_hz"]) == (50, "declared", 50)


def test_a_mains_is_50_or_60_with_a_basis_that_agrees_with_it():
    for hz, basis in ((55, "line"), (None, "line"), (50, "undetermined"), (50, "guessed")):
        with pytest.raises(ValueError, match=r"mains|basis"):
            Mains(hz, basis)
    assert steps.MAINS_BASES == ("notch", "line", "line_with_harmonic", "declared", "undetermined")


def test_a_block_that_is_not_one_is_refused_before_it_is_used():
    good = mains.block_of([Surveyed({50: 8.0, 60: 0.1}, (), 50) for _ in range(2)])
    assert mains.held(json.loads(json.dumps(good))) == good
    for change in (
        lambda b: b.pop("votes"),
        lambda b: b.update(mains_hz=55),
        lambda b: b.update(basis="undetermined"),
        lambda b: b.update(surveyed=-1),
        lambda b: b["votes"].pop("notch"),
        lambda b: b.update(declared_differs="no"),
        lambda b: b.pop("unopened"),
        lambda b: b.update(unopened={"load_failed": 0}),
        lambda b: b.update(unopened={"out_of_memory": 1}),
        lambda b: b.update(
            unopened={"platform": {"out_of_memory": {"channel_samples": [True], "granted_mib": 8}}}
        ),
    ):
        block = json.loads(json.dumps(good))
        change(block)
        with pytest.raises(ValueError, match=r"mains|basis|format"):
            mains.held(block)


# ---- the survey, run by the command -------------------------------------------------------------


def product(out):
    """The rows of the recordings table, the dataset record's ``extensions.nemar`` and each
    recording's line-noise block of ``_filters.json``, by subject."""
    rows = table.read_rows(out / "desc-nemarfloor_recordings.tsv", BIDS_RECIPE.columns)
    nemar = json.loads((out / "desc-nemarfloor_signalJourney.json").read_text())["extensions"][
        "nemar"
    ]
    lines = {
        path.name.split("_")[0]: json.loads(path.read_text())["lineNoise"]
        for path in sorted(out.rglob("*_desc-nemarfloor_filters.json"))
    }
    return rows, nemar, lines


def run(cli, dataset, out, *extra):
    code, _out, _err = cli(
        "run", "nemar-floor", "--dataset-dir", dataset, "--out", out, *IDENTITY, *extra
    )
    assert code == 0
    return product(out)


@pytest.fixture(scope="module")
def one_line_in_three(tmp_path_factory):
    """Three recordings, a line at 50 Hz in the first only: one line vote, which decides nothing."""

    def make(declared, name, line_hz=50.0):
        root = tmp_path_factory.mktemp(name) / "ds"
        ms.write_dataset(
            root,
            [
                (ms.signal(1, line_hz), declared),
                (ms.signal(2), declared),
                (ms.signal(3), declared),
            ],
        )
        return root

    return make


def test_the_survey_wins_over_a_wrong_declared_default(cli, tmp_path):
    """Every recording shows a line at 60 Hz and declares 50 Hz, a converter's default."""
    dataset = tmp_path / "ds"
    ms.write_dataset(dataset, [(ms.signal(seed, 60.0), 50) for seed in (1, 2, 3)])
    rows, nemar, lines = run(cli, dataset, tmp_path / "out")
    block = nemar["mains"]
    assert (block["mains_hz"], block["basis"]) == (60, "line")
    assert (block["declared_hz"], block["declared_differs"]) == (50, True)
    assert block["votes"]["line"] == {"50": 0, "60": 3}
    assert block["surveyed"] == 3
    assert [(row["line_hz"], row["line_basis"]) for row in rows] == [(60, "line")] * 3
    assert [row["line_step"] for row in rows] == ["cleaned"] * 3
    assert nemar["line_steps"]["cleaned"] == 3
    assert sum(nemar["line_steps"].values()) == 3
    for line in lines.values():
        assert line["powerLineHzDeclared"] == 50
        assert abs(line["zapline"]["frequencyHz"] - 60) <= 0.5  # it cleans at 60 Hz, not at 50
        assert line["afterDb"]["60"] < 3.0 < line["beforeDb"]["60"]
        assert line["afterDb"]["50"] == pytest.approx(line["beforeDb"]["50"], abs=0.5)
    # a run restricted to one recording surveys the whole dataset, and gets the same mains
    some, nemar_some, _ = run(
        cli, dataset, tmp_path / "some", "--recording", "sub-03/eeg/sub-03_task-rest_eeg.vhdr"
    )
    assert nemar_some["mains"] == block
    assert [(row["line_hz"], row["line_basis"], row["line_step"]) for row in some] == [
        (60, "line", "cleaned")
    ]
    assert some[0]["plan_hash"] == rows[2]["plan_hash"]
    assert some[0]["line_db_after"] == rows[2]["line_db_after"]


def test_the_declared_value_decides_when_the_recordings_cannot(cli, one_line_in_three, tmp_path):
    rows, nemar, lines = run(cli, one_line_in_three(50, "declared"), tmp_path / "out")
    block = nemar["mains"]
    assert (block["mains_hz"], block["basis"]) == (50, "declared")
    assert block["votes"]["line"] == {"50": 1, "60": 0}  # one vote decides nothing
    assert (block["declared_hz"], block["declared_differs"]) == (50, False)
    assert [(row["line_hz"], row["line_basis"]) for row in rows] == [(50, "declared")] * 3
    assert [row["line_step"] for row in rows] == ["cleaned", "no_line", "no_line"]
    assert abs(lines["sub-01"]["zapline"]["frequencyHz"] - 50) <= 0.5  # fitted at 50 Hz
    assert lines["sub-02"]["zapline"] is None
    assert nemar["line_steps"]["cleaned"] == 1
    assert nemar["line_steps"]["no_line"] == 2


def test_with_no_declared_value_either_the_mains_is_undetermined(cli, one_line_in_three, tmp_path):
    rows, nemar, lines = run(cli, one_line_in_three(None, "nothing"), tmp_path / "out")
    block = nemar["mains"]
    assert (block["mains_hz"], block["basis"], block["declared_hz"]) == (
        None,
        "undetermined",
        None,
    )
    assert [(row["line_hz"], row["line_basis"]) for row in rows] == [(None, "undetermined")] * 3
    assert [row["line_step"] for row in rows] == ["mains_undetermined"] * 3
    assert [row["line_db_before"] for row in rows] == [None] * 3
    assert all("line_noise:mains_undetermined" in row["skipped_steps"] for row in rows)
    for line in lines.values():  # no sample changes: nothing was fitted, nothing is stored
        assert (line["zapline"], line["remeasured"], line["roundsFitted"]) == (None, False, 0)
        assert line["afterDb"] == line["beforeDb"]
    assert lines["sub-01"]["beforeDb"]["50"] > 3.0  # the line stands, and is left
    assert nemar["line_steps"]["mains_undetermined"] == 3
    # neither distribution has a value in a dataset with no mains
    summary = json.loads((tmp_path / "out" / "desc-nemarfloor_signalJourney.json").read_text())[
        "summaryMetrics"
    ]
    assert summary["lineNoiseBeforeDb"]["n"] == summary["lineNoiseAfterDb"]["n"] == 0


def test_a_line_that_is_not_at_the_declared_mains_is_not_touched(cli, one_line_in_three, tmp_path):
    """One recording of three shows a line at 60 Hz and all declare 50 Hz: one vote decides nothing,
    the declared value stands, and nothing may clean 60 Hz."""
    dataset = one_line_in_three(50, "elsewhere", line_hz=60.0)
    rows, nemar, lines = run(cli, dataset, tmp_path / "out")
    block = nemar["mains"]
    assert (block["mains_hz"], block["basis"]) == (50, "declared")
    assert block["votes"]["line"] == {"50": 0, "60": 1}
    assert block["declared_differs"] is False  # the recordings decided nothing to differ from
    assert [row["line_step"] for row in rows] == ["no_line"] * 3
    first = lines["sub-01"]
    assert first["zapline"] is None
    assert first["beforeDb"]["60"] > 10.0
    assert first["afterDb"]["60"] == first["beforeDb"]["60"]  # the peak at 60 Hz stands


def test_a_recording_the_survey_cannot_open_gives_no_vote_and_is_counted(cli, tmp_path):
    """One of three recordings is unreadable (its header is not a header): the two others decide, and
    the block says how many gave no vote, by the word they failed with."""
    dataset = tmp_path / "ds"
    paths = ms.write_dataset(dataset, [(ms.signal(seed, 60.0), 50) for seed in (1, 2, 3)])
    (dataset / paths[1]).write_text("this is not a BrainVision header", encoding="utf-8")
    code, _out, err = cli(
        "run", "nemar-floor", "--dataset-dir", dataset, "--out", tmp_path / "out", *IDENTITY
    )
    assert code == 0
    rows, nemar, _lines = product(tmp_path / "out")
    block = nemar["mains"]
    assert block["surveyed"] == 2
    assert block["unopened"] == {"load_failed": 1}
    assert (block["mains_hz"], block["basis"]) == (60, "line")
    assert block["votes"]["line"] == {"50": 0, "60": 2}
    assert [row["status"] for row in rows] == ["succeeded", "failed", "succeeded"]
    assert rows[1]["code"] == "load_failed"
    # the run's log says what the survey read
    (line,) = [text for text in err.splitlines() if text.startswith("survey ")]
    assert line.startswith("survey recordings=3 surveyed=2 unopened=1 mains=60 basis=line seconds=")


def test_the_declared_value_is_read_from_a_recording_whose_signal_cannot_be_surveyed(cli, tmp_path):
    """A recording whose channels are all flat fails the floor's flat-line step, and still declares a
    power-line frequency: it is read, so the three no longer state one value."""
    import numpy as np

    flat = np.tile(np.arange(1.0, ms.CHANNELS + 1)[:, None], (1, int(ms.RATE * ms.SECONDS)))
    dataset = tmp_path / "ds"
    ms.write_dataset(dataset, [(ms.signal(1), 50), (flat, 60), (ms.signal(3), 50)])
    code, _out, _err = cli(
        "run", "nemar-floor", "--dataset-dir", dataset, "--out", tmp_path / "out", *IDENTITY
    )
    assert code == 0
    _rows, nemar, _lines = product(tmp_path / "out")
    block = nemar["mains"]
    assert block["unopened"] == {"all_channels_flat": 1}
    assert block["surveyed"] == 2
    # 50, 60 and 50: they disagree, so there is no declared value, and nothing else decides
    assert (block["declared_hz"], block["basis"]) == (None, "undetermined")


def test_a_transient_failure_stops_the_survey_and_anything_else_is_not_caught():
    """A recording a rerun might read (its read ran out of retries) ends the survey with its code;
    a permanent failure is counted; an error that is not a recording's declared failure is not the
    survey's to swallow."""
    from nemar_process.common.errors import RecordingError
    from nemar_process.common.recipe import PrepareRefused

    def failing(error):
        def read():
            raise error

        return read

    for code in (
        "read_unavailable",
        "out_of_memory",
        "internal_error",
        "disk_error",
        "time_budget",
    ):
        with pytest.raises(PrepareRefused) as refused:
            mains.survey([(failing(RecordingError(code, "load")), ())])
        assert refused.value.word == code
    block = mains.survey(
        [(failing(RecordingError(code, "load")), ()) for code in ("read_failed", "too_large")]
        + [(failing(RecordingError("read_failed", "load")), ())]
    )
    assert block["unopened"] == {"read_failed": 2, "too_large": 1}
    assert (block["surveyed"], block["basis"]) == (0, "undetermined")
    with pytest.raises(ZeroDivisionError):
        mains.survey([(failing(ZeroDivisionError()), ())])


def test_memory_running_out_while_the_survey_measures_refuses_the_run_with_no_table(
    cli, tmp_path, monkeypatch
):
    """The survey measures the line noise as the line-noise step does, under the same guard: the
    process running out of memory in the engine's estimator is ``out_of_memory``, a failure a rerun
    might not meet, so the run is refused before any recording is processed, with no table."""
    from nemar_process.common import qc

    dataset = tmp_path / "ds"
    ms.write_dataset(dataset, [(ms.signal(seed, 60.0), 50) for seed in (1, 2)])

    def compute_spectra(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(qc, "compute_spectra", compute_spectra)
    out = tmp_path / "out"
    code, stdout, err = cli("run", "nemar-floor", "--dataset-dir", dataset, "--out", out, *IDENTITY)
    assert (code, err.strip().splitlines()[-1]) == (6, "prepare_refused: out_of_memory")
    assert stdout == ""
    assert not (out / "desc-nemarfloor_recordings.tsv").exists()
    assert not (out / "desc-nemarfloor_signalJourney.json").exists()


def test_a_run_of_two_recordings_at_once_hands_every_worker_the_same_mains(tmp_path):
    """The survey runs once, in the run's own process, and every worker is handed its mains. The
    command runs in a process of its own, as a run of several recordings at once does (it sets the
    job's width for the process it runs in)."""
    dataset = tmp_path / "ds"
    ms.write_dataset(dataset, [(ms.signal(seed, 60.0), 50) for seed in (1, 2, 3)])
    out = tmp_path / "wide"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "recipes"), str(ROOT / "tests")]),
    }
    argv = [sys.executable, "-m", "nemar_process", "run", "nemar-floor", "--dataset-dir"]
    argv += [str(dataset), "--out", str(out), *IDENTITY, "--floor-parallel", "2"]
    done = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "parallel width=2" in done.stderr
    wide, nemar, _ = product(out)
    assert nemar["mains"]["basis"] == "line"
    assert [(row["line_hz"], row["line_basis"], row["line_step"]) for row in wide] == [
        (60, "line", "cleaned")
    ] * 3
