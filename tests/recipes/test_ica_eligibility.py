"""nemar-ica decomposes a recording only when it has enough data for its size, and its line removed.

The gate (the owner's ruling of 2026-12-01, after Onton and Makeig): the frames the decomposition is
given over the square of its rank, K, at least ``steps.MIN_FRAMES_PER_SQUARED_RANK`` (20). Below it a
recording is skipped ``ica_ineligible`` at ``ica_eligibility`` with the detail ``insufficient_data``, and
its row holds its good channels, rank, frames and K. A recording that has enough but whose line noise
the floor did not remove (its line-noise step skipped as too short, under 8 s) is skipped with the
detail ``line_noise_not_removed``: a few channels at a high rate can pass the gate in under 8 s.
"""

from __future__ import annotations

import numpy as np
import pytest
from nemar_process import cli as command
from nemar_process.common import determinism, io, table
from nemar_process.common import plan as plans
from nemar_process.common.errors import RecordingError
from nemar_process.nemar_ica import RECIPE, outputs, pipeline, steps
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
    assert steps.LINE_NOISE_SKIPS_REFUSED == ("too_short",)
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
        pytest.param(
            ("line_noise", "too_short"), 1500, "line_noise_not_removed", id="too short, K 30.6"
        ),
        pytest.param(
            ("line_noise", "too_short"), 979, "insufficient_data", id="too short, K 19.98"
        ),
        pytest.param(("line_noise", "frequency_not_measurable"), 1500, None, id="not measurable"),
        pytest.param(("bad_windows", "too_short"), 1500, None, id="another step's skip"),
    ],
)
def test_a_recording_whose_line_the_floor_left_in_is_refused_even_with_enough_data(
    skip, frames, detail
):
    """Eight good channels (rank 7) at 250 Hz for 6 s is 1,500 frames, K 30.6: enough data, but the
    floor skipped Zapline-plus under 8 s, so its line is in it. Under the gate it is
    ``insufficient_data`` first. Only the line-noise step's ``too_short`` refuses."""
    made = plan_with(skip)
    if detail is None:
        rank, _ = pipeline.eligibility(made, 8, frames)
        assert rank == 7
        return
    got, facts = refusal(made, 8, frames)
    assert got == detail
    assert (facts["rank"], facts["frames"]) == (7, frames)


def test_a_too_short_recording_can_pass_the_gate_only_with_few_channels_or_a_high_rate():
    """Under 8 s the frames are under 8 times the rate, so the gate lets a recording through only when
    its rank squared is under 0.4 times the rate: rank 9 at 250 Hz, 14 at 500, 19 at 1,000, 28 at
    2,048; a recording of more channels than that is refused as ``insufficient_data`` anyway."""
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


@pytest.mark.parametrize(
    ("seconds", "detail", "frames"),
    [
        pytest.param(4.0, "insufficient_data", 800, id="4 s at 200 Hz: K 16.3"),
        pytest.param(6.0, "line_noise_not_removed", 1200, id="6 s at 200 Hz: K 24.5, line left in"),
    ],
)
def test_the_recipe_refuses_a_real_short_recording_before_asr(tmp_path, seconds, detail, frames):
    from recipe_support import DATASET

    (recording,) = io.discover(DATASET)
    with pytest.raises(RecordingError) as caught, determinism.pinned_threads():
        outputs.produce(
            recording, run_context(**TINY), tmp_path, short_fixture(seconds), profile="archive"
        )
    error = caught.value
    assert (error.status, error.code, error.step, error.detail) == (
        "skipped",
        "ica_ineligible",
        "ica_eligibility",
        detail,
    )
    assert error.facts["frames"] == frames
    assert error.facts["rank"] == 7
    assert not list(tmp_path.rglob("*"))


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
