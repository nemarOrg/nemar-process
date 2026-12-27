"""Gate I1: the floor replayed from its stored decisions is the floor run, field for field.

For every case of ``floor_replay_support.CASES`` the floor runs (``process``), its product is written,
its decisions are read from that product, and ``replay`` rebuilds the result from a fresh load of the
same recording. What a later step reads of the result must be the same: the working copy's samples
byte for byte, every field of its header (ASR, the re-reference, the fit, ICLabel and the writers
read the header), the keep vectors, the sample mask, the filters, the metrics and the plan with its
hash; and the product written from the replay is the product written from the run.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from floor_replay_support import CASES, resigned, run, same_value
from nemar_process.common import files, records
from nemar_process.common.errors import RecordingError, RecordingSkipped
from nemar_process.nemar_floor import decisions, outputs, replay, steps
from nemar_process.nemar_ica import steps as ica_steps
from recipe_support import make_context


@pytest.fixture(scope="module", params=CASES, ids=[case.name for case in CASES])
def case_pair(request, tmp_path_factory):
    return request.param, run(request.param, tmp_path_factory.mktemp(request.param.name))


@pytest.fixture(scope="module")
def case_run(case_pair):
    return case_pair[1]


def test_the_case_takes_the_branch_it_is_named_for(case_pair):
    case, one = case_pair
    ref = one.reference
    assert ref.bad_channels_branch == case.branch
    assert bool((~ref.kept_after_flatline).any()) == case.flat
    assert bool((ref.kept_after_flatline & ~ref.kept_final).any()) == case.removed
    assert tuple(round(f) for f in ref.metrics["lineNoise"]["removedHz"]) == case.lines
    assert ref.line["status"] == case.status
    assert ref.line["detail"] == case.detail
    skip = case.status if case.status in steps.LINE_SKIPS else None
    skipped = [s["reason"] for s in ref.plan.skipped if s["step_id"] == "line_noise"]
    assert skipped == ([] if skip is None else [skip])
    assert ref.plan.has_step("line_noise") is (skip is None)
    removal = ref.filters["lineNoise"]["zapline"]
    assert (
        (0 if removal is None else len(removal["stages"])) == case.rounds == ref.line["roundsKept"]
    )
    assert len(ref.flat_stretches) == case.stretches
    assert bool(ref.bad_channels_branch is not None and ref.not_assessed.any()) == (
        case.not_assessed
    )
    assert (ref.sample_mask is not None) == case.windows


@pytest.mark.parametrize("detail", ["zero_power_bin", "no_bin_in_band"])
def test_a_detail_is_held_only_beside_frequency_not_measurable(case_pair, detail):
    """Each case's own decisions with only the line-noise detail changed: a detail of a recording not
    assessed is a document beside ``frequency_not_measurable``, and refused beside any other status."""
    case, one = case_pair
    document = copy.deepcopy(one.document)
    document["filters"]["lineNoise"]["detail"] = detail
    if case.status == steps.LINE_NOT_MEASURABLE:
        decisions.verify(resigned(document))
    else:
        with pytest.raises(decisions.DecisionsError, match="format"):
            decisions.verify(resigned(document))


def test_the_samples_are_the_same_bytes(case_run):
    left, right = case_run.reference.work["data"], case_run.replayed.work["data"]
    assert left.dtype == right.dtype
    assert left.shape == right.shape
    assert left.tobytes() == right.tobytes()


def test_every_header_field_is_the_same(case_run):
    left = {k: v for k, v in case_run.reference.work.items() if k != "data"}
    right = {k: v for k, v in case_run.replayed.work.items() if k != "data"}
    assert sorted(left) == sorted(right)
    assert same_value(left, right, "work") == []


def test_the_channels_and_keep_vectors_are_the_same(case_run):
    ref, rep = case_run.reference, case_run.replayed
    for name in ("kept_after_flatline", "kept_final", "noise_only", "not_assessed"):
        assert getattr(rep, name).dtype == bool
        assert np.array_equal(getattr(ref, name), getattr(rep, name)), name
    for name in ("all_names", "all_types", "signal_indices", "signal_names"):
        assert getattr(ref, name) == getattr(rep, name), name
    assert ref.bad_channels_branch == rep.bad_channels_branch
    assert (ref.duration_s, ref.srate_hz, ref.n_input) == (
        rep.duration_s,
        rep.srate_hz,
        rep.n_input,
    )


def test_the_flat_stretches_and_the_unit_are_the_same(case_run):
    ref, rep = case_run.reference, case_run.replayed
    assert rep.flat_stretches == ref.flat_stretches
    assert rep.metrics["robustAmplitude"]["unit"] == "uV"
    assert ref.metrics["robustAmplitude"]["unit"] == "uV"
    assert outputs.segment_texts(rep) == outputs.segment_texts(ref)


def test_the_sample_mask_is_the_same(case_run):
    ref, rep = case_run.reference.sample_mask, case_run.replayed.sample_mask
    assert (ref is None) == (rep is None)
    if ref is not None:
        assert rep.dtype == ref.dtype
        assert np.array_equal(ref, rep)


def test_the_filters_and_metrics_are_the_same(case_run):
    ref, rep = case_run.reference, case_run.replayed
    assert rep.filters == ref.filters
    assert rep.metrics == ref.metrics
    assert files.json_text(rep.filters) == files.json_text(ref.filters)
    assert files.json_text(rep.metrics) == files.json_text(ref.metrics)


def test_the_line_noise_the_writers_read_is_the_same(case_run):
    """The excess is stored to three decimals (``_filters.json``), which is what is replayed; what the
    writers make of it (the line frequency, the metrics, the summary) is the same."""
    ref, rep = case_run.reference, case_run.replayed
    assert rep.line_before == {
        f: None if v is None else round(v, 3) for f, v in ref.line_before.items()
    }
    assert rep.line_after == {
        f: None if v is None else round(v, 3) for f, v in ref.line_after.items()
    }
    assert outputs.line_frequency(rep) == outputs.line_frequency(ref)
    assert outputs.metric_values(rep) == outputs.metric_values(ref)
    assert outputs.summary_metrics(rep) == outputs.summary_metrics(ref)


def test_the_plan_and_its_hash_are_the_same(case_run):
    ref, rep = case_run.reference.plan, case_run.replayed.plan
    assert rep.hash() == ref.hash()
    assert rep.hash() == case_run.product.record["extensions"]["nemar"]["plan_hash"]
    assert [(s.step_id, s.function, s.parameters, s.description, s.quality) for s in rep.steps] == [
        (s.step_id, s.function, s.parameters, s.description, s.quality) for s in ref.steps
    ]
    assert rep.skipped == ref.skipped
    assert rep.rules == ref.rules
    assert rep.hash_as(steps.RECIPE_ID, steps.RECIPE_VERSION, "qc") == ref.hash_as(
        steps.RECIPE_ID, steps.RECIPE_VERSION, "qc"
    )


def test_a_recipe_that_starts_from_the_floor_names_the_plan_and_keeps_the_floor_hash(case_run):
    named = replay.replay(
        case_run.load(),
        case_run.document,
        recipe_id=ica_steps.RECIPE_ID,
        recipe_version=ica_steps.RECIPE_VERSION,
    )
    assert named.plan.recipe_id == ica_steps.RECIPE_ID
    ref = case_run.reference.plan
    assert named.plan.hash() == ref.hash_as(ica_steps.RECIPE_ID, ica_steps.RECIPE_VERSION, "qc")
    assert named.plan.hash_as(steps.RECIPE_ID, steps.RECIPE_VERSION, "qc") == ref.hash()


def test_the_product_written_from_the_replay_is_the_product(case_run, tmp_path):
    product = outputs.write_product(
        case_run.recording, make_context(), tmp_path, case_run.replayed, case_run.inputs
    )
    assert product.files == case_run.product.files
    for location in product.files[:-1]:  # the record holds the clock
        assert (tmp_path / location).read_bytes() == (case_run.directory / location).read_bytes()
    assert records.content_sha256(product.record) == records.content_sha256(case_run.product.record)
    assert product.row == case_run.product.row


# ---- a replay that cannot be the floor's is refused ---------------------------------------------


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    return run(CASES[0], tmp_path_factory.mktemp("refusals"))


def _refused(fixture_run, document) -> replay.ReplayMismatch:
    with pytest.raises(replay.ReplayMismatch) as caught:
        replay.replay(fixture_run.load(), document)
    return caught.value


def _changed(fixture_run):
    return copy.deepcopy(fixture_run.document)


def test_a_good_channel_the_decisions_call_bad_is_refused(fixture_run):
    document = _changed(fixture_run)
    row = next(r for r in document["channels"] if r["status"] == "good")
    row.update(status="bad", nemar_reason="ransac_correlation_or_noise")
    refused = _refused(fixture_run, resigned(document))
    # the channel is removed as the table says, and the step's measurements then differ from the
    # stored ones (its removed channels)
    assert (refused.step, refused.detail) == ("bad_channels", "quality")


def test_a_flat_channel_the_recording_does_not_have_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["channels"][0].update(status="bad", nemar_reason="flatline")
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("flatline", "flat_channels")


def test_another_drift_kernel_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["filters"]["drift"]["kernelSha256"] = "0" * 64
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("drift", "kernel")


def _zapline(document):
    return document["filters"]["lineNoise"]["zapline"]


def _line(document):
    return document["filters"]["lineNoise"]


def test_a_skip_the_floors_rule_contradicts_is_refused(fixture_run):
    """The fixture is 282 s with its mains measurable: the step runs, so stored decisions that say it
    was skipped (and stored no stage) are refused, never replayed without it."""
    document = _changed(fixture_run)
    _line(document).update(
        zapline=None, status="too_short", roundsFitted=0, roundsKept=0, rounds=[], collateral=None
    )
    document["steps"] = [s for s in document["steps"] if s["step_id"] != "line_noise"]
    document["skipped_steps"].append(
        {"step_id": "line_noise", "function": "eegprep.zapline_plus", "reason": "too_short"}
    )
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("line_noise", "skip")


def test_stages_where_the_rule_says_skip_are_refused(fixture_run):
    """With the mains not measurable the rule skips the step: stored stages are refused."""
    document = _changed(fixture_run)
    for stated in (
        _line(document)["beforeDb"],
        next(s for s in document["steps"] if s["step_id"] == "line_noise_measure")["quality"][
            "beforeDb"
        ],
    ):
        stated.update({"60": None})
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("line_noise", "skip")


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda z: z.update(nSamples=z["nSamples"] - 1), id="another length"),
        pytest.param(lambda z: z.update(nChannels=z["nChannels"] + 1), id="other channels"),
        pytest.param(
            lambda z: z["stages"][0]["chunks"][1].update(
                mixing=z["stages"][0]["chunks"][1]["mixing"][:-12]
            ),
            id="a factor of another shape",
        ),
        pytest.param(lambda z: z["stages"][0]["chunks"].pop(0), id="a chunk missing"),
        pytest.param(lambda z: z.update(projectorEncoding="full"), id="another encoding"),
        pytest.param(
            lambda z: z["stages"][0]["chunks"][0].update(foundNoise=False),
            id="a removal in a chunk without a detected peak",
        ),
    ],
)
def test_stored_stages_that_cannot_be_applied_to_the_recording_are_refused(fixture_run, change):
    """Refused before anything is applied, as a mismatch and never as a failure of the step."""
    document = _changed(fixture_run)
    change(_zapline(document))
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("line_noise", "filters")


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda line: line.pop("zapline"), id="no zapline key"),
        pytest.param(lambda line: line.update(zapline=None), id="a kept round and no stage"),
        pytest.param(lambda line: line.update(status="no_line"), id="a stage and no kept round"),
        pytest.param(lambda line: line.update(status="tidied"), id="a word that is no status"),
        pytest.param(lambda line: line.update(mainsHz=55), id="a mains that is none"),
        pytest.param(lambda line: line.update(mainsBasis="undetermined"), id="a basis without"),
        pytest.param(lambda line: line.update(roundsKept=3), id="more rounds than fitted"),
        pytest.param(lambda line: line.update(rounds=[]), id="a fitted round not listed"),
        pytest.param(lambda line: line["rounds"][0].update(kept=False), id="a kept round undone"),
        pytest.param(lambda line: line["rounds"][0].update(round=2), id="a round out of order"),
        pytest.param(lambda line: line["rounds"][0].pop("gridHz"), id="a round without its grid"),
        pytest.param(lambda line: line.update(detail="zero_power_bin"), id="a detail elsewhere"),
        pytest.param(lambda line: line.update(detail="faint"), id="a detail that is no word"),
    ],
)
def test_a_line_block_that_contradicts_itself_is_no_document(fixture_run, change):
    """Held when the document is read, before a replay starts (``decisions.verify``)."""
    document = _changed(fixture_run)
    change(_line(document))
    with pytest.raises(decisions.DecisionsError, match="format"):
        replay.replay(fixture_run.load(), resigned(document))


def test_stored_stages_are_applied_and_never_fitted_again(fixture_run):
    """Applied as stored: a chunk's smoothing period moved in the decisions moves the replayed
    samples, so the samples come from the stored stages, not from a new fit."""
    document = _changed(fixture_run)
    chunk = _zapline(document)["stages"][0]["chunks"][0]
    chunk["smoothingPeriod"] = chunk["smoothingPeriod"] * 1.001
    replayed = replay.replay(fixture_run.load(), resigned(document))
    reference = fixture_run.reference.work["data"]
    assert replayed.work["data"].shape == reference.shape
    assert replayed.work["data"].tobytes() != reference.tobytes()


def test_another_frequency_than_the_steps_is_refused(fixture_run):
    """The step's measurements are read from the stored block: stages at another frequency than the
    stored step names are refused."""
    document = _changed(fixture_run)
    stages = _zapline(document)
    stages["frequencyHz"] = 59.5
    stages["stages"][0]["frequencyHz"] = 59.5
    refused = _refused(fixture_run, resigned(document))
    assert refused.step in ("line_noise", "line_noise_measure")
    assert refused.detail == "quality"


def test_a_line_frequency_that_is_not_the_filters_mains_is_no_document(fixture_run):
    """The table names the dataset's mains, which the filters state: a row that names another is
    refused when the document is read."""
    document = _changed(fixture_run)
    document["row"]["line_hz"] = 50
    with pytest.raises(decisions.DecisionsError, match="format"):
        replay.replay(fixture_run.load(), document)


def test_another_mains_than_the_floor_decided_with_is_refused(fixture_run):
    """The mains is read from the filters, never decided again: filters and a row that state 50 Hz
    for stages fitted at 60 Hz contradict what the step recorded."""
    document = _changed(fixture_run)
    _line(document).update(mainsHz=50, mainsBasis="line")
    document["row"]["line_hz"] = 50
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("line_noise", "quality")


def test_another_status_than_the_step_recorded_is_refused(fixture_run):
    document = _changed(fixture_run)
    assert _line(document)["status"] == "cleaned"
    _line(document)["status"] = "reduced"
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("line_noise", "quality")


def test_a_flat_stretch_the_recording_does_not_have_is_refused(fixture_run):
    document = _changed(fixture_run)
    flat = next(s for s in document["steps"] if s["step_id"] == "flatline")
    flat["quality"].update(nFlatAllChannels=1, flatAllChannels=[[100, 900]])
    document["files"] = [dict(entry) for entry in document["files"]]
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("flatline", "flat_stretches")


def test_another_recordings_input_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["inputs"][0]["sha256"] = "0" * 64
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("load", "inputs")


def test_a_plan_hash_that_is_not_the_decisions_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["plan_hash"] = "sha256:" + "0" * 64
    assert _refused(fixture_run, document).detail == "plan_hash"


@pytest.mark.parametrize("change", ["shifted_window", "changed_metric", "changed_reason"])
def test_content_changed_after_it_was_read_is_refused_before_anything_runs(fixture_run, change):
    document = _changed(fixture_run)
    if change == "shifted_window":
        document["bad_windows"][0] = [w + 1 for w in document["bad_windows"][0]]
    elif change == "changed_metric":
        document["metrics"]["channels"]["percentGood"] = 50.0
    else:
        row = next(r for r in document["channels"] if r["nemar_reason"] == "noise_only")
        row["nemar_reason"] = None
    loaded = fixture_run.load()
    with pytest.raises(decisions.DecisionsError) as caught:
        replay.replay(loaded, document)
    assert caught.value.reason == "content_digest"
    assert loaded.eeg  # refused before the recording was taken


def test_a_document_of_another_format_is_refused(fixture_run):
    document = {**fixture_run.document, "format": "nemar.floor-decisions.v0"}
    with pytest.raises(decisions.DecisionsError):
        replay.replay(fixture_run.load(), document)


@pytest.mark.parametrize(
    ("status", "code", "step", "ended"),
    [
        ("failed", "all_channels_flat", "flatline", RecordingError),
        ("skipped", "no_signal_channels", None, RecordingSkipped),
    ],
)
def test_a_recording_the_floor_did_not_succeed_on_ends_as_the_floor_ended_it(
    fixture_run, status, code, step, ended
):
    row = {
        "path": fixture_run.recording.path,
        "datatype": "eeg",
        "status": status,
        "code": code,
        "step": step,
        "detail": None,
    }
    document = decisions.loads(decisions.text(decisions.from_row(row)).encode("utf-8"))
    with pytest.raises(ended) as caught:
        replay.replay(fixture_run.load(), document)
    assert type(caught.value) is ended
    assert (caught.value.status, caught.value.code, caught.value.step) == (status, code, step)


# ---- the mask grid is held whole, on every recording ---------------------------------------------


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    """The short smoke set: a flat channel, the bad-channel and window steps skipped."""
    case = next(case for case in CASES if case.name == "short_smoke")
    return run(case, tmp_path_factory.mktemp("short-refusals"))


def test_a_mask_grid_whose_rate_is_not_the_copys_is_refused(fixture_run):
    """The profile is the input's (``outputs.grid_profile``), not the copy's: verify holds it to the
    profiles, and replay holds the grid's length and rate to the copy."""
    document = _changed(fixture_run)
    document["mask_grid"]["rate"] += 1.0
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("bad_windows", "mask_grid")


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda g: g.update(n_samples=g["n_samples"] + 1), id="another length"),
        pytest.param(lambda g: g.update(rate=g["rate"] * 2), id="another rate"),
    ],
)
def test_a_short_recordings_mask_grid_is_held_too(short_run, change):
    """The window step was skipped, so no window reads the grid: it is held all the same."""
    document = copy.deepcopy(short_run.document)
    assert document["bad_windows"] is None
    change(document["mask_grid"])
    with pytest.raises(replay.ReplayMismatch) as caught:
        replay.replay(short_run.load(), document)
    assert (caught.value.step, caught.value.detail) == ("bad_windows", "mask_grid")


# ---- every other mismatch replay can name ------------------------------------------------------


def _short_refused(short_run, document) -> replay.ReplayMismatch:
    with pytest.raises(replay.ReplayMismatch) as caught:
        replay.replay(short_run.load(), document)
    return caught.value


def test_a_channel_name_that_is_not_the_recordings_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["channels"][0]["name"] = "XX"
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("load", "channel_names")


def test_a_stored_branch_that_is_not_the_guards_is_refused(fixture_run):
    document = _changed(fixture_run)
    step = next(s for s in document["steps"] if s["step_id"] == "bad_channels")
    assert step["quality"]["branch"] == "ransac"
    step["quality"]["branch"] = "nolocs"
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("bad_channels", "branch")


def test_a_bad_channel_where_the_step_was_skipped_is_refused(short_run):
    """No branch ran on the short set, so the table may call no channel bad but the flat ones."""
    document = copy.deepcopy(short_run.document)
    row = next(r for r in document["channels"] if r["nemar_reason"] == "not_assessed")
    row.update(status="bad", nemar_reason="ransac_correlation_or_noise")
    refused = _short_refused(short_run, resigned(document))
    assert (refused.step, refused.detail) == ("bad_channels", "bad_channels")


def test_a_flat_channel_the_table_calls_good_is_refused(short_run):
    """Flatline removes it as before, so the channels the replay keeps are not the table's."""
    document = copy.deepcopy(short_run.document)
    row = next(r for r in document["channels"] if r["nemar_reason"] == "flatline")
    assert row["status"] == "bad"
    row["status"] = "good"
    refused = _short_refused(short_run, resigned(document))
    assert (refused.step, refused.detail) == ("bad_channels", "bad_channels")


def test_a_channel_judged_on_noise_alone_the_table_does_not_say_is_refused(fixture_run):
    document = _changed(fixture_run)
    row = next(r for r in document["channels"] if r["nemar_reason"] == "noise_only")
    row["nemar_reason"] = None
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("bad_channels", "noise_only")


def test_a_channel_the_table_calls_not_assessed_is_refused(fixture_run):
    document = _changed(fixture_run)
    row = next(r for r in document["channels"] if r["status"] == "good" and not r["nemar_reason"])
    row["nemar_reason"] = "not_assessed"
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("bad_channels", "not_assessed")


def test_bad_windows_on_a_recording_too_short_for_them_are_refused(fixture_run, short_run):
    document = copy.deepcopy(short_run.document)
    mask = next(e for e in fixture_run.document["files"] if e["role"] == "samplemask.tsv")
    document["files"].append(dict(mask))
    document["bad_windows"] = []
    refused = _short_refused(short_run, resigned(document))
    assert (refused.step, refused.detail) == ("bad_windows", "sample_mask")


def test_no_bad_windows_where_the_step_ran_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["bad_windows"] = None
    document["files"] = [e for e in document["files"] if e["role"] != "samplemask.tsv"]
    refused = _refused(fixture_run, resigned(document))
    assert (refused.step, refused.detail) == ("bad_windows", "sample_mask")


def test_bad_windows_on_another_grid_length_are_refused(fixture_run):
    document = _changed(fixture_run)
    document["mask_grid"]["n_samples"] += 1
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("bad_windows", "sample_mask")


def test_steps_in_another_order_are_refused(fixture_run):
    document = _changed(fixture_run)
    document["steps"][-1], document["steps"][-2] = document["steps"][-2], document["steps"][-1]
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("plan", "steps")


def test_a_skip_the_replay_did_not_make_is_refused(fixture_run):
    document = _changed(fixture_run)
    document["skipped_steps"].append(
        {"step_id": "bad_windows", "function": steps.WINDOWS_FUNCTION, "reason": "too_short"}
    )
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("plan", "skipped_steps")


def test_rules_the_replay_did_not_apply_are_refused(fixture_run):
    document = _changed(fixture_run)
    document["rules"].append("a_rule_no_step_applies")
    refused = _refused(fixture_run, document)
    assert (refused.step, refused.detail) == ("plan", "rules")


def test_the_window_rule_is_a_predicate_and_its_skip_is_recorded_apart():
    from nemar_process.common import plan as plans
    from nemar_process.nemar_floor import pipeline

    short, enough = steps.SHORT_RECORDING_S - 0.5, steps.SHORT_RECORDING_S
    assert pipeline.windows_skip(short, short) == "too_short"
    assert pipeline.windows_skip(enough, enough) is None
    recipe = plans.Plan("r", "1")
    pipeline.windows_skipped(recipe, "too_short")
    assert recipe.skipped == [
        {"step_id": "bad_windows", "function": steps.WINDOWS_FUNCTION, "reason": "too_short"}
    ]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda d: d["filters"]["lineNoise"]["beforeDb"].update({"50": "x"}), id="excess text"
        ),
        pytest.param(lambda d: d["metrics"].update(channels={"x": 1}), id="metrics channels"),
    ],
)
def test_measurements_that_are_not_numbers_end_the_recording_with_a_word(fixture_run, change):
    """Through nemar-ica's stored floor: a resigned document whose measurements are not numbers is
    refused as the document's (``record_mismatch``), never raised from inside the replay."""
    import hashlib

    from nemar_process.common.errors import FLOOR_REFUSED
    from nemar_process.nemar_ica import floor_source

    document = _changed(fixture_run)
    change(document)
    texts = {role: text.encode("utf-8") for role, text in decisions.rendered(document).items()}
    document["files"] = [
        {
            **entry,
            "size": len(texts[entry["role"]]),
            "sha256": hashlib.sha256(texts[entry["role"]]).hexdigest(),
        }
        for entry in document["files"]
    ]
    with pytest.raises(RecordingError) as caught:
        floor_source.replayed(fixture_run.load(), document)
    assert (caught.value.code, caught.value.step, caught.value.detail) == (
        FLOOR_REFUSED,
        floor_source.STEP,
        floor_source.RECORD_MISMATCH,
    )
