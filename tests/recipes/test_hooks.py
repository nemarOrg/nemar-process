"""What a recipe can ask of the command besides its steps: threads, seeds, engine fields, options, a
preflight and a time budget.

Each is generic: the command reads it from the ``Recipe`` and the floor sets none of them, so the
floor's runs, records and exit codes are what they were (the golden, determinism and command tests
hold that). A recipe that sets them is the floor's own function wrapped by a few lines of a test,
registered next to it: the command, the writers and the records are the real ones.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from nemar_process import cli as command
from nemar_process.common import determinism
from nemar_process.common.errors import EngineUnavailable
from nemar_process.common.recipe import INPUT_OPTION, TIME_BUDGET_S, Identity, Option
from nemar_process.nemar_floor import RECIPE, outputs
from nemar_process.nemar_floor import parallel as floor_parallel
from nemar_process.nemar_ica.options import ENGINE as ICA_ENGINE
from nemar_process.recipes import REGISTRY
from recipe_support import SMOKE_SET

# the recipe's own option: a flag two recipes declare is one option, and it is refused when they
# declare it differently, so the toy recipes below use the real definition
ENGINE = ICA_ENGINE


class Clock:
    """The one clock the command reads for its time budget, set by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(command, "CLOCK", fake)
    return fake


def dataset_of(root, count=4, unsupported=()):
    """``count`` short real recordings (the smoke set), and some in a format the floor does not load."""
    for number in range(1, count + 1):
        subject = "sub-{:02d}".format(number)
        target = root / subject / "eeg" / "{}_task-smoke_eeg.set".format(subject)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(SMOKE_SET.read_bytes())
    for name in unsupported:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    return root


def register(monkeypatch, name="toy", **changes):
    """The floor with some hooks set, registered under another name: its steps, files and records
    are the floor's own."""
    recipe = replace(RECIPE, **changes)
    monkeypatch.setitem(REGISTRY, name, recipe)
    return recipe


def timed(clock, seconds, seen=None):
    """The floor's ``run_recording`` that takes ``seconds`` of the clock, noting the options it saw."""

    def run(recording, context, directory, *, loaded=None):
        if seen is not None:
            seen.append(dict(context.options))
        product = outputs.run_recording(recording, context, directory, loaded=loaded)
        clock.now += seconds
        return product

    return run


def run_toy(cli, tmp_path, dataset, *extra, name="toy"):
    out = tmp_path / "out"
    code, stdout, stderr = cli(
        "run", name, "--dataset-dir", dataset, "--out", out, "--run-id", "t", *extra
    )
    return code, stdout, stderr, out


def rows_of(out):
    lines = (out / "desc-nemarfloor_recordings.tsv").read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    return [dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:]]


def nemar_of(out):
    path = out / "desc-nemarfloor_signalJourney.json"
    return json.loads(path.read_text(encoding="utf-8"))["extensions"]["nemar"]


def runner_engine_of(out):
    """The thread facts the job's runner file states at the engine stamp's path (no record does)."""
    path = out / "desc-nemarfloor_runner.json"
    (job,) = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    return job["extensions"]["nemar"]["engine"]


# ---- the floor sets none of them -----------------------------------------------------------------------


def test_the_floor_asks_for_nothing_extra():
    # which input it reads, and how many recordings run at once (nemar_floor/parallel.py)
    assert RECIPE.options == (INPUT_OPTION, floor_parallel.PARALLEL)
    assert RECIPE.seeds == ()
    assert isinstance(hash(RECIPE), int)  # a frozen recipe stays hashable: no mutable default
    assert RECIPE.threads_for({}) == 1
    assert RECIPE.engine_extra({}) == {}
    assert RECIPE.preflight({}) is None
    identity = Identity("xx000001", None, "a" * 40, None, "run")
    given = {"input": "bids"}
    assert RECIPE.bind_options(given, identity) == given  # taken as given


def test_a_floor_run_states_the_engine_and_seeds_it_always_did(tmp_path, cli):
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1), name="nemar-floor")
    assert code == 0
    nemar = nemar_of(out)
    assert nemar["seeds"] == determinism.SEEDS
    assert set(nemar["engine"]) == set(determinism.engine_info())
    assert "threads" not in nemar["engine"]  # a runner fact: the runner file states it
    assert runner_engine_of(out)["threads"] == 1


# ---- options ----------------------------------------------------------------------------------------------


def test_an_option_reaches_the_preflight_the_engine_stamp_and_every_recording(
    tmp_path, cli, monkeypatch, clock
):
    seen, preflights = [], []
    register(
        monkeypatch,
        options=(ENGINE,),
        run_recording=timed(clock, 1, seen),
        preflight=lambda options: preflights.append(dict(options)),
        engine_extra=lambda options: {"icaEngine": options["ica_engine"]},
    )
    code, _, _, out = run_toy(
        cli, tmp_path, dataset_of(tmp_path / "d", 2), "--ica-engine", "amica15"
    )
    assert code == 0
    assert preflights == [{"ica_engine": "amica15"}]
    assert seen == [{"ica_engine": "amica15"}] * 2
    assert nemar_of(out)["engine"]["icaEngine"] == "amica15"


def test_an_option_not_given_has_the_recipes_default(tmp_path, cli, monkeypatch, clock):
    seen = []
    register(monkeypatch, options=(ENGINE,), run_recording=timed(clock, 1, seen))
    code, _, _, _ = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1))
    assert code == 0
    assert seen == [{"ica_engine": "pamica"}]


def test_an_option_the_chosen_recipe_does_not_declare_is_a_usage_error(
    tmp_path, cli, monkeypatch, clock
):
    register(monkeypatch, options=(ENGINE,), run_recording=timed(clock, 1))
    with pytest.raises(SystemExit) as caught:
        run_toy(
            cli,
            tmp_path,
            dataset_of(tmp_path / "d", 1),
            "--ica-engine",
            "amica15",
            name="nemar-floor",
        )
    assert caught.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--ica-engine", "gpu"],
        ["--time-budget-s", "0"],
        ["--time-budget-s", "-5"],
        ["--time-budget-s", "nan"],
        ["--time-budget-s", "inf"],
        ["--time-budget-s", "soon"],
    ],
)
def test_an_option_value_that_is_not_allowed_is_a_usage_error(
    arguments, tmp_path, cli, monkeypatch, clock
):
    register(monkeypatch, options=(ENGINE, TIME_BUDGET_S), run_recording=timed(clock, 1))
    with pytest.raises(SystemExit) as caught:
        run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1), *arguments)
    assert caught.value.code == 2


def test_two_recipes_may_share_an_option_but_not_define_it_differently(monkeypatch):
    register(monkeypatch, "one", options=(ENGINE,))
    register(monkeypatch, "two", options=(ENGINE,))
    command.build_parser()  # the same option twice is one flag
    register(monkeypatch, "three", options=(replace(ENGINE, default="amica15"),))
    with pytest.raises(ValueError, match="--ica-engine"):
        command.build_parser()


# ---- options bound to the run's identity -------------------------------------------------------------------

TAG = "a" * 40
AHEAD = "b" * 40


def test_the_bound_options_are_the_ones_every_hook_and_recording_gets(
    tmp_path, cli, monkeypatch, clock
):
    seen, preflights, identities = [], [], []

    def bind(options, identity):
        identities.append(identity.source_commit)
        return {**options, "ica_engine": "amica15"}

    register(
        monkeypatch,
        options=(ENGINE,),
        bind_options=bind,
        preflight=lambda options: preflights.append(dict(options)),
        run_recording=timed(clock, 1, seen),
    )
    code, _, _, _ = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 2), "--source-commit", TAG)
    assert code == 0
    assert identities == [TAG]  # bound once, with the run's identity
    assert preflights == [{"ica_engine": "amica15"}]
    assert seen == [{"ica_engine": "amica15"}] * 2


def test_options_that_contradict_the_run_are_a_usage_error_before_anything_is_made(
    tmp_path, cli, capsys, monkeypatch, clock
):
    def bind(options, identity):
        raise ValueError("the options contradict --source-commit")

    register(monkeypatch, options=(ENGINE,), bind_options=bind, run_recording=timed(clock, 1))
    with pytest.raises(SystemExit) as caught:
        run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1), "--source-commit", TAG)
    assert caught.value.code == 2
    assert "the options contradict --source-commit" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_nemar_icas_attestation_reaches_each_recording_bound_to_the_runs_commit(
    tmp_path, cli, monkeypatch, clock
):
    """nemar-ica's own options and binding (``options.bind``) on the floor's recordings: every
    recording is handed the serving index bound to the attestation, which gives a row for a run of
    the tag's commit, and the options as given stay as they were for the record."""
    from nemar_process.common import serving_index
    from nemar_process.nemar_ica import options as ica_options
    from views_support import serving_index_text

    seen = []
    register(
        monkeypatch,
        options=(*ica_options.SERVING_INDEX_OPTIONS,),
        bind_options=ica_options.bind,
        run_recording=timed(clock, 1, seen),
    )
    dataset = dataset_of(tmp_path / "d", 2)
    path = "sub-01/eeg/sub-01_task-smoke_eeg.set"
    group = ("eeg_250hz", "EEG", 250.0, 32, 1000)
    index = tmp_path / "index.json"
    index.write_text(
        serving_index_text([(path, (group,))], dataset_id="xx000001", source_commit=AHEAD),
        encoding="utf-8",
    )
    code, _, _, out = run_toy(
        cli,
        tmp_path,
        dataset,
        "--dataset-id",
        "xx000001",
        "--source-commit",
        TAG,
        "--serving-index",
        index,
        "--serving-index-commit",
        AHEAD,
        "--serving-index-delta-path",
        ".nemar/metadata.json",
        "--serving-index-delta-path",
        "sub-01/.gitattributes",
    )
    assert code == 0
    assert len(seen) == 2
    for options in seen:
        bound = options["serving_index"]
        assert bound.attestation == serving_index.Attestation(
            TAG, AHEAD, (".nemar/metadata.json", "sub-01/.gitattributes")
        )
        assert bound.resolve(path, "xx000001", TAG).row is not None
        assert options["serving_index_commit"] == AHEAD
    # the run's identity is the tag's commit: the index's is only the provenance of the index
    assert nemar_of(out)["dataset"]["source_commit"] == TAG


# ---- threads, seeds and engine fields ------------------------------------------------------------------------


def test_a_recipe_sets_the_threads_it_runs_with_and_the_runner_file_says_so(
    tmp_path, cli, monkeypatch, clock
):
    register(monkeypatch, threads=3, run_recording=timed(clock, 1))
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1))
    assert code == 0
    stamp = nemar_of(out)["engine"]
    assert "threads" not in stamp
    assert "threadpools" not in stamp
    assert set(stamp["environment"]) == {"PYTHONHASHSEED"}
    engine = runner_engine_of(out)
    assert engine["threads"] == 3
    assert engine["environment"]["OMP_NUM_THREADS"] == "3"
    assert all(pool["num_threads"] <= 3 for pool in engine["threadpools"])


def test_the_threads_may_depend_on_an_option(tmp_path, cli, monkeypatch, clock):
    register(
        monkeypatch,
        options=(ENGINE,),
        threads=lambda options: 1 if options["ica_engine"] == "pamica" else 4,
        run_recording=timed(clock, 1),
    )
    code, _, _, out = run_toy(
        cli, tmp_path, dataset_of(tmp_path / "d", 1), "--ica-engine", "amica15"
    )
    assert code == 0
    assert runner_engine_of(out)["threads"] == 4


def test_the_threads_are_put_back_when_the_run_ends(tmp_path, cli, monkeypatch, clock):
    import os

    before = os.environ.get("OMP_NUM_THREADS")
    register(monkeypatch, threads=3, run_recording=timed(clock, 1))
    run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1))
    assert os.environ.get("OMP_NUM_THREADS") == before


def test_a_recipes_seeds_join_the_engines_in_every_record(tmp_path, cli, monkeypatch, clock):
    register(monkeypatch, seeds=(("toy.seed", 42),), run_recording=timed(clock, 1))
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1))
    assert code == 0
    assert nemar_of(out)["seeds"] == {**determinism.SEEDS, "toy.seed": 42}
    per_recording = json.loads(
        next(out.rglob("*_desc-nemarfloor_signalJourney.json")).read_text(encoding="utf-8")
    )
    assert per_recording["extensions"]["nemar"]["seeds"] == {**determinism.SEEDS, "toy.seed": 42}


def test_a_seed_may_not_replace_one_the_engine_fixes():
    with pytest.raises(ValueError, match=r"clean_channels\.ransac"):
        determinism.run_seeds((("clean_channels.ransac", 1),))
    assert determinism.run_seeds(()) == determinism.SEEDS
    assert (
        determinism.run_seeds(()) is not determinism.SEEDS
    )  # a copy: a run never edits the constant


def test_engine_fields_join_the_stamp_and_may_not_replace_one_of_its_own():
    with determinism.pinned_threads():
        stamp = determinism.engine_info({"icaEngine": "pamica", "device": "cpu"})
        assert stamp["icaEngine"] == "pamica"
        assert stamp["device"] == "cpu"
        assert stamp["package"] == "eegprep"
        with pytest.raises(ValueError, match="package"):
            determinism.engine_info({"package": "other"})
        # a thread count is a runner fact: never a field of the stamp
        with pytest.raises(ValueError, match="threads holds a runner fact"):
            determinism.engine_info({"threads": 99})


def test_engine_fields_that_are_not_plain_json_are_refused():
    with determinism.pinned_threads(), pytest.raises(ValueError, match="icaEngine"):
        determinism.engine_info({"icaEngine": float("nan")})


# ---- hooks that are refused, and what a recording may change ------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "word"),
    [
        ({"seeds": (("clean_channels.ransac", 1),)}, "seeds refused: ValueError"),
        ({"engine_extra": lambda options: {"threads": 99}}, "engine_extra refused: ValueError"),
        (
            {"engine_extra": lambda options: {"icaEngine": float("nan")}},
            "engine_extra refused: ValueError",
        ),
        ({"engine_extra": lambda options: 1 / 0}, "engine_extra refused: ZeroDivisionError"),
    ],
)
def test_a_hook_that_is_refused_ends_the_run_before_anything_is_created(
    changes, word, tmp_path, cli, monkeypatch, clock
):
    register(monkeypatch, run_recording=timed(clock, 1), **changes)
    code, stdout, stderr, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1))
    assert code == 1
    assert stderr.strip().splitlines()[-1] == word
    assert stdout == ""
    assert not out.exists()


def test_the_options_a_recording_sees_cannot_be_changed_and_one_cannot_leak_to_the_next(
    tmp_path, cli, monkeypatch, clock
):
    listing = Option("names", "--names", lambda text: text.split(","), ["a"], "a list")
    seen, outcomes = [], []

    def meddling(recording, context, directory, *, loaded=None):
        try:
            context.options["names"] = ["changed"]
        except TypeError:
            outcomes.append("top-level refused")
        context.options["names"].append("leaked")  # nested: this recording's own copy
        seen.append(list(context.options["names"]))
        return outputs.run_recording(recording, context, directory, loaded=loaded)

    register(monkeypatch, options=(listing,), run_recording=meddling)
    code, _, _, _ = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 2), "--names", "x,y")
    assert code == 0
    assert outcomes == ["top-level refused"] * 2
    assert seen == [["x", "y", "leaked"]] * 2  # the second recording did not see the first's edit


# ---- the preflight: exit 8 ---------------------------------------------------------------------------------------


def unavailable(options):
    raise EngineUnavailable("cuda_absent")


def test_a_preflight_that_fails_ends_the_run_with_exit_eight_and_writes_nothing(
    tmp_path, cli, monkeypatch, clock
):
    register(monkeypatch, preflight=unavailable, run_recording=timed(clock, 1))
    code, stdout, stderr, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 2))
    assert code == 8
    assert stderr.strip().splitlines()[-1] == "engine_unavailable: cuda_absent"
    assert stdout == ""
    assert not out.exists()  # not even the directory
    assert "recording=" not in stderr  # no recording was started


def test_the_preflight_runs_before_the_output_is_looked_at(tmp_path, cli, monkeypatch, clock):
    """An engine that cannot run is reported as that, whatever else is wrong with the run."""
    register(monkeypatch, preflight=unavailable, run_recording=timed(clock, 1))
    out = tmp_path / "out"
    out.mkdir()
    (out / "x_desc-nemarfloor_channels.tsv").write_text("old", encoding="utf-8")
    code, _, stderr = cli(
        "run", "toy", "--dataset-dir", dataset_of(tmp_path / "d", 1), "--out", out
    )
    assert code == 8
    assert "engine_unavailable" in stderr
    assert [p.name for p in out.iterdir()] == ["x_desc-nemarfloor_channels.tsv"]


def test_a_preflight_that_passes_lets_the_run_go_on(tmp_path, cli, monkeypatch, clock):
    calls = []
    register(
        monkeypatch,
        preflight=lambda options: calls.append(1),
        run_recording=timed(clock, 1),
    )
    code, _, _, _ = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 2))
    assert code == 0
    assert calls == [1]  # once, not once per recording


def test_a_preflight_that_breaks_is_an_internal_error_and_still_writes_nothing(
    tmp_path, cli, monkeypatch, clock
):
    def broken(options):
        raise KeyError("a path /x/y")

    register(monkeypatch, preflight=broken, run_recording=timed(clock, 1))
    code, _, stderr, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 1))
    assert code == 1
    assert stderr.strip() == "internal_error: KeyError"
    assert not out.exists()


def test_the_reason_of_an_unavailable_engine_is_a_word_and_never_text_that_could_hold_a_path():
    assert str(EngineUnavailable("cuda_absent")) == "cuda_absent"
    for bad in ("/path/to/x", "has space", "", "A_Capital", "x" * 41, "line\nbreak"):
        with pytest.raises(ValueError, match="reason"):
            EngineUnavailable(bad)


# ---- the time budget: exit 9 -------------------------------------------------------------------------------------


def budgeted(monkeypatch, clock, seconds=10, **more):
    return register(
        monkeypatch,
        options=(TIME_BUDGET_S,),
        run_recording=timed(clock, seconds),
        **more,
    )


@pytest.mark.parametrize(
    ("budget", "ran"),
    [
        # 0 s elapsed, nothing finished: the first starts. After it 10 s have passed, the slowest
        # took 10, so a second starts if 10 + 1.5 * 10 = 25 is not over the budget; a third, if
        # 20 + 15 = 35 is not.
        ("25", 2),  # the boundary: equal is not over
        ("24.99", 1),
        ("34", 2),  # 1.5 times: with 1.0 times the third would start at 30
        ("35", 3),
        ("1000", 4),
    ],
)
def test_a_recording_is_not_started_when_elapsed_plus_one_and_a_half_times_the_slowest_is_over(
    budget, ran, tmp_path, cli, monkeypatch, clock
):
    budgeted(monkeypatch, clock)
    code, stdout, stderr, out = run_toy(
        cli, tmp_path, dataset_of(tmp_path / "d", 4), "--time-budget-s", budget
    )
    statuses = [(row["status"], row["code"]) for row in rows_of(out)]
    assert statuses == [("succeeded", "n/a")] * ran + [("skipped", "time_budget")] * (4 - ran)
    assert code == (0 if ran == 4 else 9)
    assert json.loads(stdout.strip().splitlines()[-1])["result"] == (
        "ok" if ran == 4 else "time_budget_exhausted"
    )
    assert stderr.count("code=time_budget") == 4 - ran


def test_an_unfinished_dataset_has_its_record_written_and_counts_the_rest_as_skipped(
    tmp_path, cli, monkeypatch, clock
):
    budgeted(monkeypatch, clock)
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 4), "--time-budget-s", "30")
    assert code == 9
    nemar = nemar_of(out)
    assert nemar["counts"] == {"discovered": 4, "succeeded": 2, "failed": 0, "skipped": 2}
    skipped = [r for r in nemar["report"]["records"] if r["code"] == "time_budget"]
    assert [r["status"] for r in skipped] == ["skipped", "skipped"]
    assert nemar["report"]["pending_count"] == 2  # the recordings the budget left unstarted
    # what was finished is whole, and what was not left nothing behind
    done = sorted(p.name for p in out.rglob("*_desc-nemarfloor_signalJourney.json"))
    assert len(done) == 2


def test_a_budget_spent_before_the_first_recording_still_exits_nine_with_the_record(
    tmp_path, cli, monkeypatch, clock
):
    def slow_preflight(options):
        clock.now += 50

    budgeted(monkeypatch, clock, preflight=slow_preflight)
    code, stdout, _, out = run_toy(
        cli, tmp_path, dataset_of(tmp_path / "d", 2), "--time-budget-s", "10"
    )
    assert code == 9  # not 4: nothing was tried, so nothing failed
    assert json.loads(stdout.strip().splitlines()[-1])["result"] == "time_budget_exhausted"
    assert [(r["status"], r["code"]) for r in rows_of(out)] == [("skipped", "time_budget")] * 2
    assert nemar_of(out)["counts"]["succeeded"] == 0


def test_a_recording_that_is_skipped_for_another_reason_keeps_its_reason(
    tmp_path, cli, monkeypatch, clock
):
    """Only a recording that would have been run is held back; one that ends at once says why."""
    budgeted(monkeypatch, clock)
    dataset = dataset_of(tmp_path / "d", 3, unsupported=["sub-09/eeg/sub-09_task-x_eeg.cnt"])
    code, _, _, out = run_toy(cli, tmp_path, dataset, "--time-budget-s", "20")
    assert code == 9
    assert [(r["path"].split("/")[0], r["code"]) for r in rows_of(out)] == [
        ("sub-01", "n/a"),
        ("sub-02", "time_budget"),
        ("sub-03", "time_budget"),
        ("sub-09", "unsupported_format"),
    ]


def test_a_failed_recording_counts_toward_the_slowest_one(tmp_path, cli, monkeypatch, clock):
    def run(recording, context, directory, *, loaded=None):
        clock.now += 10
        raise RuntimeError("it failed")

    register(monkeypatch, options=(TIME_BUDGET_S,), run_recording=run)
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 3), "--time-budget-s", "24")
    assert code == 9
    assert [(r["status"], r["code"]) for r in rows_of(out)] == [
        ("failed", "internal_error"),
        ("skipped", "time_budget"),
        ("skipped", "time_budget"),
    ]


def test_without_a_budget_nothing_is_held_back_however_long_it_takes(
    tmp_path, cli, monkeypatch, clock
):
    budgeted(monkeypatch, clock, seconds=10_000)
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 3))
    assert code == 0
    assert {row["code"] for row in rows_of(out)} == {"n/a"}


def test_a_merge_of_an_unfinished_dataset_is_unfinished_too(tmp_path, cli, monkeypatch, clock):
    budgeted(monkeypatch, clock)
    code, _, _, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 3), "--time-budget-s", "20")
    assert code == 9
    merged = tmp_path / "merged"
    code, stdout, _ = cli("aggregate", "toy", "--in", out, "--out", merged, "--run-id", "m")
    assert code == 9
    assert json.loads(stdout.strip().splitlines()[-1])["result"] == "time_budget_exhausted"
    assert nemar_of(merged)["counts"]["skipped"] == 2


def test_the_exit_code_of_a_run_that_wrote_its_record():
    counts = {"discovered": 3, "succeeded": 2, "failed": 0, "skipped": 1}
    assert command.exit_for(counts, 0) == (0, "ok")
    assert command.exit_for(counts, 0, unfinished=1) == (9, "time_budget_exhausted")
    nothing = {"discovered": 3, "succeeded": 0, "failed": 0, "skipped": 3}
    assert command.exit_for(nothing, 3) == (7, "no_compatible_recording")
    assert command.exit_for(nothing, 0, unfinished=3) == (9, "time_budget_exhausted")
    assert command.exit_for({"discovered": 0, "succeeded": 0, "failed": 0, "skipped": 0}, 0)[0] == 3


@pytest.mark.parametrize("text", ["1", "0.5", "86400", "1e3"])
def test_a_budget_is_a_positive_finite_number_of_seconds(text):
    assert TIME_BUDGET_S.parse(text) == float(text)
    assert TIME_BUDGET_S.flag == "--time-budget-s"
    assert TIME_BUDGET_S.default is None


# ---- prepare and table_extras ---------------------------------------------------------------------------


def test_a_recipe_that_declares_neither_hook_prepares_nothing_and_adds_no_key(
    tmp_path, cli, monkeypatch, clock
):
    """The defaults leave a run as it was: nothing is prepared, every recording sees an empty mapping
    and the dataset record gains no key (the floor's own are its survey's and its status counts)."""
    from nemar_process.common import recipe as recipes

    seen = []

    def run(recording, context, directory, *, loaded=None):
        seen.append(dict(context.prepared))
        return outputs.run_recording(recording, context, directory, loaded=loaded)

    register(
        monkeypatch,
        run_recording=run,
        prepare=recipes._nothing_prepared,
        table_extras=recipes._no_table_extras,
        dataset_extras=recipes._no_record_extras,
    )
    code, _stdout, stderr, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 2))
    assert code == 0
    assert seen == [{}, {}]
    assert "survey" not in stderr
    nemar = nemar_of(out)
    assert "mains" not in nemar
    assert "line_steps" not in nemar
    assert recipes.Recipe.__dataclass_fields__["prepare"].default is recipes._nothing_prepared
    assert recipes.Recipe.__dataclass_fields__["table_extras"].default is recipes._no_table_extras


def test_a_prepare_that_is_refused_ends_the_run_with_no_table_and_no_record(
    tmp_path, cli, monkeypatch, clock
):
    """The progress file exists while the recipe prepares, with the recordings discovered and none
    running, and a refusal (the floor's survey meeting a recording a rerun might read) ends the run as
    a dataset it cannot read, with nothing keyed."""
    from nemar_process.common import progress
    from nemar_process.common.recipe import PrepareRefused

    # the launcher's root: the progress file is under it
    monkeypatch.setenv("NEMAR_OUT", str(tmp_path))
    seen = []

    def prepare(context):
        seen.append(json.loads(progress.location(tmp_path).read_text(encoding="utf-8")))
        raise PrepareRefused("read_unavailable")

    register(monkeypatch, prepare=prepare)
    code, stdout, stderr, out = run_toy(cli, tmp_path, dataset_of(tmp_path / "d", 2))
    assert code == command.EXIT_DATASET_UNREADABLE == 6
    assert stderr.strip().splitlines()[-1] == "prepare_refused: read_unavailable"
    assert stdout == ""
    (begun,) = seen
    assert (begun["discovered"], begun["running"]) == (2, [])
    assert not (out / "desc-nemarfloor_recordings.tsv").exists()
    assert not (out / "desc-nemarfloor_signalJourney.json").exists()
    assert not progress.location(tmp_path).exists()
