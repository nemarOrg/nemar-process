"""nemar-ica decomposes a recording only when it has enough data for its size.

The gate (the owner's ruling of 2026-12-01, after Onton and Makeig): the frames the decomposition is
given over the square of its rank, K, at least ``steps.MIN_FRAMES_PER_SQUARED_RANK`` (20). Below it a
recording is skipped ``ica_ineligible`` at ``ica_eligibility`` with the detail ``insufficient_data``, and
its row holds its good channels, rank, frames and K. A recording that has enough but whose line noise
the floor did not remove (its line-noise step skipped as too short, under 8 s) is decomposed, with the
warning ``line_noise_beyond_floor`` in its record (the owner's ruling of 2026-12-02: a warning, not a
gate).
"""

from __future__ import annotations

import numpy as np
import pytest
from nemar_process import cli as command
from nemar_process.common import determinism, device, io, table
from nemar_process.common import plan as plans
from nemar_process.common.errors import RecordingError
from nemar_process.nemar_ica import RECIPE, outputs, pipeline, steps
from nemar_process.nemar_ica.options import Settings
from recipe_support import correlated_channels, loaded_fixture, write_set
from test_nemar_ica import TINY, run_context


def plan_with(*skips: tuple[str, str]) -> plans.Plan:
    made = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    for step_id, reason in skips:
        made.add_skip(step_id, "eegprep.zapline_plus", reason)
    return made


def refusal(made, n_good, frames):
    with pytest.raises(RecordingError) as caught:
        pipeline.eligibility(made, n_good, frames)
    error = caught.value
    assert (error.status, error.code, error.step) == (
        "skipped",
        "ica_ineligible",
        "ica_eligibility",
    )
    return error.detail, error.facts


def test_the_gate_and_the_refused_skips_are_the_ones_the_tests_are_built_around():
    assert steps.MIN_FRAMES_PER_SQUARED_RANK == 20.0
    assert steps.LINE_NOISE_BEYOND_FLOOR_STATUSES == (
        "reduced",
        "not_reduced",
        "too_short",
        "too_few_channels",
        "mains_undetermined",
    )
    assert steps.LINE_NOISE_BEYOND_FLOOR == "line_noise_beyond_floor"
    assert steps.SOURCE_NOTCHED == "source_notched"
    assert steps.MIN_RANK == 2
    assert steps.RANK_CAP == 64
    assert steps.frames_per_squared_rank(500, 5) == 20.0


@pytest.mark.parametrize(
    ("n_good", "frames", "passes"),
    [
        pytest.param(6, 500, True, id="rank 5, 500 frames: K 20, exactly the gate"),
        pytest.param(6, 499, False, id="rank 5, 499 frames: K 19.96, one frame under"),
        pytest.param(100, 64 * 64 * 20, True, id="rank capped at 64, 81,920 frames: K 20"),
        pytest.param(100, 64 * 64 * 20 - 1, False, id="rank capped at 64, one frame under"),
        pytest.param(3, 80, True, id="rank 2, 80 frames: K 20"),
        pytest.param(3, 79, False, id="rank 2, 79 frames"),
    ],
)
def test_a_recording_needs_twenty_frames_per_squared_rank(n_good, frames, passes):
    rank = steps.rank_of(n_good)
    if passes:
        got, sufficiency = pipeline.eligibility(plan_with(), n_good, frames)
        assert got == rank
        assert sufficiency == {
            "frames": frames,
            "rank": rank,
            "frames_per_squared_rank": round(frames / rank**2, 4),
            "min_frames_per_squared_rank": 20.0,
            "line_noise_skipped": None,
        }
        return
    detail, facts = refusal(plan_with(), n_good, frames)
    assert detail == "insufficient_data"
    assert facts == {
        "n_good_channels": n_good,
        "rank": rank,
        "frames": frames,
        "frames_per_squared_rank": round(frames / rank**2, 4),
    }


def test_a_rank_under_two_is_refused_first_with_its_frames():
    detail, facts = refusal(plan_with(), 2, 10_000)
    assert detail == "rank_too_low"
    assert facts == {"n_good_channels": 2, "rank": 1, "frames": 10_000}


@pytest.mark.parametrize(
    ("skip", "frames", "detail"),
    [
        pytest.param(("line_noise", "too_short"), 1500, None, id="too short, K 30.6"),
        pytest.param(
            ("line_noise", "too_short"), 979, "insufficient_data", id="too short, K 19.98"
        ),
        pytest.param(("line_noise", "frequency_not_measurable"), 1500, None, id="not measurable"),
        pytest.param(("bad_windows", "too_short"), 1500, None, id="another step's skip"),
    ],
)
def test_a_recording_whose_line_the_floor_left_in_passes_the_gate_on_its_rank_and_k(
    skip, frames, detail
):
    """Eight good channels (rank 7) at 250 Hz for 6 s is 1,500 frames, K 30.6: enough data, though the
    floor skipped Zapline-plus under 8 s, so its line is in it; the gate lets it through and says why
    the floor did not remove its line. Under the gate's K it is ``insufficient_data``, as any other."""
    made = plan_with(skip)
    if detail is None:
        rank, sufficiency = pipeline.eligibility(made, 8, frames)
        assert rank == 7
        line = skip[1] if skip[0] == "line_noise" else None
        assert sufficiency["line_noise_skipped"] == line
        return
    got, facts = refusal(made, 8, frames)
    assert got == detail
    assert (facts["rank"], facts["frames"]) == (7, frames)


def test_a_too_short_recording_can_pass_the_gate_only_with_few_channels_or_a_high_rate():
    """Under 8 s the frames are under 8 times the rate, so the gate lets a recording through only when
    its rank squared is under 0.4 times the rate: rank 9 at 250 Hz, 14 at 500, 19 at 1,000, 28 at
    2,048 (decomposed, with the warning); a recording of more channels is ``insufficient_data``."""
    for rate, largest in ((250, 9), (500, 14), (1000, 19), (2048, 28)):
        frames = 8 * rate - 1
        assert steps.frames_per_squared_rank(frames, largest) >= steps.MIN_FRAMES_PER_SQUARED_RANK
        assert (
            steps.frames_per_squared_rank(frames, largest + 1) < steps.MIN_FRAMES_PER_SQUARED_RANK
        )


def short_fixture(seconds: float):
    """The fixture's first 8 channels cut to ``seconds``: under a minute the floor judges no channel,
    so all 8 are good (rank 7)."""
    loaded = loaded_fixture()
    eeg = loaded.eeg
    samples = round(seconds * eeg["srate"])
    eeg["data"] = np.ascontiguousarray(eeg["data"][:8, :samples])
    eeg["nbchan"], eeg["pnts"] = 8, samples
    eeg["xmax"] = (samples - 1) / eeg["srate"]
    eeg["chanlocs"] = eeg["chanlocs"][:8]
    return loaded


def test_the_recipe_refuses_a_real_short_recording_before_asr(tmp_path):
    """4 s at 200 Hz, rank 7: 800 frames, K 16.3."""
    from recipe_support import DATASET

    (recording,) = io.discover(DATASET)
    with pytest.raises(RecordingError) as caught, determinism.pinned_threads():
        outputs.produce(
            recording, run_context(**TINY), tmp_path, short_fixture(4.0), profile="archive"
        )
    error = caught.value
    assert (error.status, error.code, error.step, error.detail) == (
        "skipped",
        "ica_ineligible",
        "ica_eligibility",
        "insufficient_data",
    )
    assert error.facts["frames"] == 800
    assert error.facts["rank"] == 7
    assert not list(tmp_path.rglob("*"))


def beyond_floor_warning(record: dict, frames: int, rank: int) -> dict:
    """The record of a recording whose line the floor left in: decomposed at its rank and frames, with
    a warning read from the same skip the gate was judged on, beside the one every recording under a
    minute has: no channel of it was judged."""
    block = record["extensions"]["nemar"]["ica"]
    assert block["data_sufficiency"]["line_noise_skipped"] == "too_short"
    assert (block["data_sufficiency"]["frames"], block["data_sufficiency"]["rank"]) == (
        frames,
        rank,
    )
    assert block["data_sufficiency"]["frames_per_squared_rank"] >= 20
    warning, judged = block["warnings"]
    assert (judged["warning"], judged["n_judged"]) == ("few_channels_judged", 0)
    assert warning["warning"] == "line_noise_beyond_floor"
    assert warning["floor_status"] == "too_short"
    assert (warning["line_hz"], warning["line_basis"]) == (60, "declared")
    assert set(warning["residual_excess_db"]) == {"50", "60"}
    assert (warning["peak_db"], warning["dip_db"]) == (
        None,
        None,
    )  # a skipped step examined nothing
    return warning


def test_a_real_short_recording_whose_line_was_left_in_is_decomposed_with_a_warning(tmp_path):
    """6 s at 200 Hz, rank 7: 1,200 frames, K 24.5; the floor skipped Zapline-plus (under 8 s), so the
    recording is decomposed on the floor's data as it is (no notch), and its record warns of the line,
    with the excess the floor measured and left. Its quality metrics are the floor's own."""
    from nemar_process.nemar_floor import steps as floor_steps
    from recipe_support import DATASET

    (recording,) = io.discover(DATASET)
    with determinism.pinned_threads(), command.quiet():
        product = outputs.produce(
            recording, run_context(**TINY), tmp_path, short_fixture(6.0), profile="archive"
        )
    warning = beyond_floor_warning(product.record, 1200, 7)
    measured = next(
        step for step in product.record["processingSteps"] if step["stepId"] == "line_noise_measure"
    )
    assert warning["residual_excess_db"] == measured["qualityMetrics"]["afterDb"]
    assert floor_steps.ZAPLINE_MIN_DURATION_S == 8.0
    # no notch: the only line-noise step of the plan is the floor's Zapline-plus, skipped
    functions = [step["software"]["functionCall"] for step in product.record["processingSteps"]]
    assert not [name for name in functions if "notch" in name.lower()]
    assert product.row["status"] == "succeeded"
    assert product.row["rank"] == 7


def test_the_row_of_a_refused_recording_holds_its_frames_rank_and_k(tmp_path):
    """Through the command's failure boundary: the row is the skip's words and the numbers the gate
    measured, in the table's own columns, and the table writes it."""
    root = tmp_path / "dataset"
    # 20 channels for 10 s at 250 Hz: under a minute the floor judges no channel, so 20 are good,
    # rank 19, and 2,500 frames give K 6.93
    data = correlated_channels(np.random.default_rng(7), 20, 250 * 10)
    write_set(root / "sub-01" / "eeg" / "sub-01_task-x_eeg.set", data, srate=250.0)
    (recording,) = io.discover(root)
    with determinism.pinned_threads():
        row, written = command.stage_recording(
            RECIPE, recording, run_context(**TINY), tmp_path / "out", 0
        )
    assert written is None
    assert {key: row[key] for key in ("status", "code", "step", "detail")} == {
        "status": "skipped",
        "code": "ica_ineligible",
        "step": "ica_eligibility",
        "detail": "insufficient_data",
    }
    assert (row["n_good_channels"], row["rank"], row["frames"]) == (20, 19, 2500)
    assert row["frames_per_squared_rank"] == round(2500 / 361, 4)
    table.row_text(RECIPE.columns, row)


def test_facts_that_are_not_columns_or_not_numbers_stay_out_of_the_row():
    error = RecordingError(
        "ica_ineligible",
        "ica_eligibility",
        "insufficient_data",
        {
            "rank": 3,
            "frames": 10,
            "not_a_column": 1,
            "detail": 5,
            "frames_per_squared_rank": float("nan"),
        },
    )
    row = command.with_facts(RECIPE, command.row_for("a.set", "skipped", "ica_ineligible"), error)
    assert row["rank"] == 3
    assert row["frames"] == 10
    assert "not_a_column" not in row
    assert row["detail"] is None
    assert "frames_per_squared_rank" not in row


def test_a_recording_too_slow_for_the_line_is_decomposed_and_says_its_line_was_not_removed(
    tmp_path,
):
    """The owner's ruling of 2026-12-01: a recording under 112 Hz, where the floor skips Zapline-plus as
    ``frequency_not_measurable``, is decomposed (its line is normally taken out by the acquisition's
    anti-aliasing filter), and its record says the floor did not remove line noise, and why."""
    from eegprep import pop_resample
    from recipe_support import DATASET
    from test_nemar_ica import cut_fixture

    loaded = cut_fixture()
    loaded.eeg = pop_resample(loaded.eeg, 100)
    loaded.eeg["data"] = np.asarray(loaded.eeg["data"], dtype=np.float64)
    (recording,) = io.discover(DATASET)
    context = run_context(**TINY)
    with determinism.pinned_threads(), command.quiet():
        fit = pipeline.process(
            loaded, Settings.from_options(context.options), device.resolve("cpu")
        )
    skipped = {s["step_id"]: s["reason"] for s in fit.floor_result.plan.skipped}
    assert skipped["line_noise"] == "frequency_not_measurable"
    assert fit.sufficiency["line_noise_skipped"] == "frequency_not_measurable"
    assert fit.sufficiency["frames_per_squared_rank"] >= steps.MIN_FRAMES_PER_SQUARED_RANK
    assert fit.rank == len(np.atleast_2d(fit.eeg["icaweights"]))
    with determinism.pinned_threads(), command.quiet():
        product = outputs.write_product(
            recording, context, tmp_path, fit, loaded.inputs, profile=steps.INPUT_PROFILES["bids"]
        )
    block = product.record["extensions"]["nemar"]["ica"]
    assert block["data_sufficiency"]["line_noise_skipped"] == "frequency_not_measurable"
    # under 112 Hz is not beyond the floor: no warning
    assert block["warnings"] == []


@pytest.mark.parametrize(
    ("seconds", "detail", "frames"),
    [
        pytest.param(4.0, "insufficient_data", 800, id="stored floor, 4 s at 200 Hz: K 16.3"),
        pytest.param(6.0, None, 1200, id="stored floor, 6 s at 200 Hz: line left in, decomposed"),
    ],
)
def test_the_stored_floor_reaches_the_same_end_as_the_floor_run_here(
    tmp_path, seconds, detail, frames
):
    """``--floor-decisions``: the floor runs on the short recording and writes its product, the
    dataset decisions file is built from that product as the command builds it, and nemar-ica replays
    the floor from that file. The replay carries the floor's skips (``line_noise`` ``too_short``), so
    at 4 s the gate refuses the recording at ``ica_eligibility`` with the same detail and facts as when
    the floor runs in the job, and writes nothing; at 6 s it is decomposed with the same warning, read
    from the replayed skip and the replayed measurement."""
    from nemar_process.common import files
    from nemar_process.nemar_floor import decisions
    from nemar_process.nemar_floor import outputs as floor_outputs
    from nemar_process.nemar_floor import steps as floor_steps
    from nemar_process.nemar_floor.pipeline import process as floor_process
    from nemar_process.nemar_ica import floor_source
    from recipe_support import DATASET, DATASET_ID, DATASET_VERSION, SOURCE_COMMIT, make_context

    (recording,) = io.discover(DATASET)
    context = make_context()
    floor_dir = tmp_path / "floor"
    with determinism.pinned_threads():
        loaded = short_fixture(seconds)
        result = floor_process(loaded)
        product = floor_outputs.write_product(recording, context, floor_dir, result, loaded.inputs)
    # under 8 s the floor skips Zapline-plus as too short, so both carry the skip the replay must keep
    assert {s["step_id"]: s["reason"] for s in result.plan.skipped}["line_noise"] == "too_short"
    found = decisions.for_dataset(
        floor_dir,
        "nemarfloor",
        [product.row],
        recipe={"id": floor_steps.RECIPE_ID, "version": floor_steps.RECIPE_VERSION},
        dataset={"id": DATASET_ID, "version": DATASET_VERSION, "source_commit": SOURCE_COMMIT},
        engine=context.engine,
        input_kind="bids",
        table={"location": "desc-nemarfloor_recordings.tsv", "sha256": "0" * 64, "size": 0},
        image_digest="sha256:" + "f" * 64,
    )
    path = tmp_path / "desc-nemarfloor_decisions.json"
    files.write_text(path, decisions.dataset_text(found))
    stored = floor_source.read(str(path))
    assert stored.word is None

    out = tmp_path / "ica"
    if detail is None:
        with determinism.pinned_threads(), command.quiet():
            replayed = outputs.produce(
                recording,
                run_context(**TINY),
                out,
                short_fixture(seconds),
                profile="archive",
                stored=stored,
            )
            here = outputs.produce(
                recording,
                run_context(**TINY),
                tmp_path / "here",
                short_fixture(seconds),
                profile="archive",
            )
        assert replayed.record["extensions"]["nemar"]["ica"]["floor"]["source"] == "stored"
        warning = beyond_floor_warning(replayed.record, frames, 7)
        assert warning == beyond_floor_warning(here.record, frames, 7)
        return
    with pytest.raises(RecordingError) as caught, determinism.pinned_threads():
        outputs.produce(
            recording,
            run_context(**TINY),
            out,
            short_fixture(seconds),
            profile="archive",
            stored=stored,
        )
    error = caught.value
    assert (error.status, error.code, error.step, error.detail) == (
        "skipped",
        "ica_ineligible",
        "ica_eligibility",
        detail,
    )
    assert (error.facts["frames"], error.facts["rank"]) == (frames, 7)
    assert not out.exists() or not list(out.rglob("*"))
