"""Recordings of the serving copy whose channels state different units, or none (nemarOrg/nemar-process#209).

Real stores written by zarr and served over real HTTP, as in ``test_nemar_ica_serving_input.py``. Every
store below holds the physical signal of ``MICRO``, the store of one unit throughout, written in other
units row by row, so what the load and the recipes make of it is known without asking the reader:

* the load gives microvolts, row by row, whatever unit each row states, and the record copies what the
  reader says it did (``extensions.nemar.reader_units``), absent for one unit throughout;
* which rows are signal: a row typed EEG that states no voltage is left out, a row that states no
  unit is left out beside EEG that states one and is the signal when none does, and the recorded types
  stay the store's own;
* a unit the reader refuses is ``convert_failed`` with the detail ``units_unusable``;
* the floor's decisions replay on the same rows;
* nemar-ica's browser matrix takes each column in its own row's unit, and its activations view is declared
  only when one unit is true of the whole matrix.
"""

from __future__ import annotations

import contextlib
import json

import numpy as np
import pytest
import zarr_support as z
from floor_replay_support import zarr_floor_document
from nemar_process import cli as command
from nemar_process import sj
from nemar_process.common import determinism, io, records, zarr_hosts, zarr_input
from nemar_process.common import plan as plans
from nemar_process.common.errors import RecordingError
from nemar_process.nemar_floor import decisions, replay
from nemar_process.nemar_floor import outputs as floor_outputs
from nemar_process.nemar_floor import pipeline as floor
from nemar_process.nemar_ica import floor_source, outputs, pipeline, steps
from recipe_support import make_context
from test_nemar_ica_serving_input import (
    FLAT,
    MAINS,
    OFFSET,
    ORDER,
    RELATIVE,
    SCALE,
    block_of,
    counts_of,
    decompose,
    matrix_of,
    opened,
    reference_content_sha256,
    referenced,
    step_of,
    store_files,
    worst_relative,
)

MICRO = "sub-40/eeg/sub-40_task-rest_eeg.edf"  # microvolts throughout
MIXED = "sub-41/eeg/sub-41_task-rest_eeg.edf"  # EEG rows in V, mV and uV
QUANTITY = "sub-42/eeg/sub-42_task-rest_eeg.edf"  # one row typed EEG states degrees
UNSTATED = "sub-43/eeg/sub-43_task-rest_eeg.edf"  # no row states a unit; the values are volts
BESIDE = "sub-44/eeg/sub-44_task-rest_eeg.edf"  # two rows with no unit beside EEG in V
REFUSED = "sub-45/eeg/sub-45_task-rest_eeg.edf"  # no unit, and an amplitude no unit makes EEG
SPELLED = "sub-46/eeg/sub-46_task-rest_eeg.edf"  # microvolts in two spellings, one row EOG in V
UNKNOWN = "sub-47/eeg/sub-47_task-rest_eeg.edf"  # an EEG row in nV, which the reader does not read
SIGN = "sub-48/eeg/sub-48_task-rest_eeg.edf"  # microvolts throughout, with the micro sign
VOLTS = "sub-49/eeg/sub-49_task-rest_eeg.edf"  # volts throughout
MILLIVOLTS = "sub-50/eeg/sub-50_task-rest_eeg.edf"  # millivolts throughout
NO_TYPE = "sub-51/eeg/sub-51_task-rest_eeg.edf"  # every word for no type, and no unit
NO_TYPE_BESIDE = (
    "sub-52/eeg/sub-52_task-rest_eeg.edf"  # two of the words without a unit beside EEG in V
)
NAN_TYPE = "sub-53/eeg/sub-53_task-rest_eeg.edf"  # microvolts throughout, one row typed nan
HALF = "sub-54/eeg/sub-54_task-rest_eeg.edf"  # half of the EEG rows state no unit
MOST = "sub-55/eeg/sub-55_task-rest_eeg.edf"  # ten of eighteen do

# microvolts per one of each unit, written out here and not asked of the reader; a row that states
# none, or degrees, is written in the unit its values are in
PER = {"V": 1e6, "mV": 1e3, "uV": 1.0, z.MICRO_SIGN: 1.0}
UNITS = {
    MICRO: ("uV",) * 8,
    MIXED: ("V", "mV", "uV", "V", "uV", "mV", "V", "uV"),
    QUANTITY: ("uV",) * 7 + ("DegC",),
    UNSTATED: ("n/a",) * 8,
    BESIDE: ("V",) * 6 + ("n/a", ""),
    REFUSED: ("n/a",) * 8,
    SPELLED: ("uV", z.MICRO_SIGN) * 3 + ("uV", "V"),
    UNKNOWN: ("uV",) * 7 + ("nV",),
    SIGN: (z.MICRO_SIGN,) * 8,
    VOLTS: ("V",) * 8,
    MILLIVOLTS: ("mV",) * 8,
    NO_TYPE: ("n/a",) * 8,
    NO_TYPE_BESIDE: ("V",) * 6 + ("n/a",) * 2,
    NAN_TYPE: ("uV",) * 8,
    HALF: ("V",) * 4 + ("n/a",) * 4,
}
WRITTEN = {
    **UNITS,
    QUANTITY: ("uV",) * 8,
    UNSTATED: ("V",) * 8,
    BESIDE: ("V",) * 8,
    REFUSED: ("uV",) * 8,
    UNKNOWN: ("uV",) * 8,
    NO_TYPE: ("V",) * 8,
    NO_TYPE_BESIDE: ("V",) * 8,
    HALF: ("V",) * 8,
}
TYPES = {
    SPELLED: ("EEG",) * 7 + ("EOG",),
    BESIDE: ("EEG",) * 6 + (None, "EEG"),
    NO_TYPE: ("none", "NaN", "n/a", "None", "NAN", None, "eeg", "EEG"),
    NO_TYPE_BESIDE: ("EEG",) * 6 + ("none", "nan"),
    NAN_TYPE: ("EEG",) * 7 + ("nan",),
}
# MOST has channels of its own: the eight with a unit are those with a position
MOST_LABELS = (*ORDER, *("X{}".format(row) for row in range(10)))


@pytest.fixture(scope="module", autouse=True)
def no_fence():
    """The stand-in is a server on the loopback address, which the socket fence refuses by design."""
    patch = pytest.MonkeyPatch()
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    served = z.Served(tmp_path_factory.mktemp("serving"))
    for path, stated in UNITS.items():
        per = [PER[unit] / (1e5 if path == REFUSED else 1) for unit in WRITTEN[path]]
        z.add_store(
            served,
            path,
            counts_of(11),
            labels=ORDER,
            attributes=z.root_attributes(z.POSITIONS, "CapTrak", "mm"),
            scale=tuple(value / each for value, each in zip(SCALE, per, strict=True)),
            offset=tuple(value / each for value, each in zip(OFFSET, per, strict=True)),
            units=stated,
            types=TYPES.get(path),
        )
    z.add_store(
        served,
        MOST,
        z._signal(12, len(MOST_LABELS)),
        labels=MOST_LABELS,
        attributes=z.root_attributes(z.POSITIONS, "CapTrak", "mm"),
        scale=1e-7,
        units=("V",) * 8 + ("n/a",) * 10,
    )
    yield served
    served.close()


def microvolts() -> np.ndarray:
    """The signal every store holds, in microvolts, from the counts and conversion they were made of."""
    return counts_of(11) * np.array(SCALE)[:, None] + np.array(OFFSET)[:, None]


def loaded_from(served, path: str) -> tuple[zarr_input.ZarrSource, io.Loaded]:
    source = opened(served, path)
    return source, source.load(path)


def opened_floor(loaded: io.Loaded) -> tuple[floor.Opened, dict | None]:
    """The floor's first two steps on a recording, and the quality of its ``signal_channels`` step
    (None when every row is signal and the step is skipped)."""
    plan = plans.Plan("nemar-floor", "1.0.0")
    found = floor.open_recording(plan, loaded)
    quality = [step.quality for step in plan.steps if step.step_id == "signal_channels"]
    return found, quality[0] if quality else None


# ---- the load ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [MICRO, MIXED, UNSTATED, BESIDE, SPELLED, NO_TYPE])
def test_every_row_is_loaded_in_microvolts_whatever_unit_it_states(stand_in, path):
    _, loaded = loaded_from(stand_in, path)
    assert worst_relative(loaded.eeg["data"], microvolts()) <= RELATIVE


def test_one_unit_throughout_records_no_units_and_leaves_no_row_out(stand_in):
    source, loaded = loaded_from(stand_in, MICRO)
    assert "reader_units" not in source.recording_extras(MICRO)
    assert loaded.excluded == {}
    assert loaded.serving is not None
    assert loaded.serving.units == (zarr_input.RowUnit("uV", 1.0, "stated"),) * 8
    assert opened_floor(loaded)[1] is None


@pytest.mark.parametrize("path", [MIXED, UNSTATED, BESIDE])
def test_the_record_copies_what_the_reader_did_with_each_unit(stand_in, path):
    source, loaded = loaded_from(stand_in, path)
    units = source.recording_extras(path)["reader_units"]
    assert units == loaded.eeg["etc"]["nemar"]["units"]
    guessed = [unit in ("n/a", "") for unit in UNITS[path]]
    assert units["channels"] == [
        {
            "label": label,
            "stated": stated,
            "factor": PER[written],
            "source": "estimated" if guess else "stated",
        }
        for label, stated, written, guess in zip(
            ORDER, UNITS[path], WRITTEN[path], guessed, strict=True
        )
    ]
    assert ("estimate" in units) == any(guessed)
    if any(guessed):
        assert units["estimate"]["unit"] == "V"


def test_a_store_not_loaded_has_no_record_of_units(stand_in):
    source = opened(stand_in, REFUSED)
    assert "reader_units" not in source.recording_extras(REFUSED)
    with pytest.raises(RecordingError):
        source.load(REFUSED)
    assert "reader_units" not in source.recording_extras(REFUSED)


@pytest.mark.parametrize("path", [REFUSED, UNKNOWN])
def test_a_unit_the_reader_refuses_fails_the_recording_with_its_own_detail(
    stand_in,
    path,
):
    source = opened(stand_in, path)
    with pytest.raises(RecordingError) as caught:
        source.load(path)
    failed = caught.value
    assert (failed.code, failed.step, failed.detail) == ("convert_failed", "load", "units_unusable")
    assert path in source.contents  # it was read in full, so its content is still named


def test_a_store_of_different_units_is_digested_as_a_store_of_none(stand_in):
    """The platform computes the same digest from the store, whose unit line carries a unit only when
    every row states it."""
    source, _ = loaded_from(stand_in, MIXED)
    assert source.contents[MIXED].sha256 == reference_content_sha256(stand_in, MIXED)


# ---- which rows are signal ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "left_out"),
    [
        (MIXED, {}),
        (UNSTATED, {}),
        (QUANTITY, {"E5": "not_a_voltage"}),
        (BESIDE, {"E4": "no_unit_beside_stated", "E5": "no_unit_beside_stated"}),
        (NO_TYPE, {}),
        (NO_TYPE_BESIDE, {"E4": "no_unit_beside_stated", "E5": "no_unit_beside_stated"}),
        (NAN_TYPE, {}),
    ],
)
def test_the_signal_rows_are_the_eeg_rows_that_hold_a_voltage(
    stand_in,
    path,
    left_out,
):
    _, loaded = loaded_from(stand_in, path)
    found, quality = opened_floor(loaded)
    assert found.signal_names == [label for label in ORDER if label not in left_out]
    # the type is the store's own text for every row, the rows left out too
    assert found.all_types == list(TYPES.get(path) or ("EEG",) * 8)
    if not left_out:
        assert quality is None
        return
    assert quality is not None
    assert quality["excludedChannels"] == list(left_out)
    assert quality["excludedByUnit"] == [
        {"name": name, "reason": reason} for name, reason in left_out.items()
    ]


def test_a_row_of_another_type_is_not_among_the_rows_left_out_for_their_unit(
    stand_in,
):
    """SPELLED's EOG row is left out by its type, as before, and nothing is said of its unit; an EOG
    row that states volts does not make EEG rows without a unit the lesser ones either."""
    _, loaded = loaded_from(stand_in, SPELLED)
    _, quality = opened_floor(loaded)
    assert quality is not None
    assert quality["excludedChannels"] == ["E5"]
    assert "excludedByUnit" not in quality
    estimated = zarr_input.RowUnit("n/a", 1e6, "estimated")
    eog = zarr_input.RowUnit("V", 1e6, "stated")
    assert zarr_input.unit_exclusions([0, 1], (estimated, estimated, eog)) == {}


def rules_of(loaded: io.Loaded) -> list[str]:
    plan = plans.Plan("nemar-floor", "1.0.0")
    floor.open_recording(plan, loaded)
    return plan.rules


@pytest.mark.parametrize(
    ("path", "rules"),
    [
        (MICRO, []),
        (MIXED, []),
        (QUANTITY, ["signal-channels-typed"]),
        (UNSTATED, ["unit-estimated"]),
        (BESIDE, ["signal-channels-typed", "unit-estimated"]),
        (HALF, ["signal-channels-typed", "unit-estimated"]),
        (MOST, ["signal-channels-typed", "most-eeg-rows-without-unit", "unit-estimated"]),
    ],
)
def test_the_rules_name_an_estimated_unit_and_the_loss_of_most_rows(stand_in, path, rules):
    """So that a spot check finds these recordings in the records; exactly half is not most."""
    assert rules_of(loaded_from(stand_in, path)[1]) == rules


def test_a_type_is_recorded_in_the_stores_own_text():
    """The reader is handed a blank for every word for no type; the record and its digest keep the text."""
    eeg = {"chanlocs": [{"labels": "A", "type": ""}, {"labels": "B", "type": "EEG"}]}
    zarr_input.apply_types(eeg, [("A", "n/a"), ("B", None)])
    assert eeg["chanlocs"] == [{"labels": "A", "type": "n/a"}, {"labels": "B"}]


# ---- the floor's decisions ----------------------------------------------------------------------------


@pytest.mark.parametrize("path", [MIXED, QUANTITY, BESIDE])
def test_the_floors_decisions_replay_on_the_same_rows(stand_in, tmp_path, path):
    source, loaded = loaded_from(stand_in, path)
    inputs = loaded.inputs
    recording = source.recording(source.index.store(path))
    with determinism.pinned_threads(1), command.quiet():
        result = floor.process(loaded, MAINS)
        product = floor_outputs.write_product(recording, make_context(), tmp_path, result, inputs)
        document = decisions.loads(
            decisions.text(
                decisions.from_product(tmp_path, product.record_path, product.row)
            ).encode("utf-8")
        )
        replayed = replay.replay(source.load(path), document)
    assert replayed.signal_indices == result.signal_indices
    assert np.array_equal(replayed.work["data"], result.work["data"])
    assert records.check(product.record, sj.validator()) == []


@pytest.mark.parametrize("path", [VOLTS, MILLIVOLTS, SIGN])
def test_the_amplitudes_are_microvolts_and_say_so_whatever_one_unit_the_store_states(
    stand_in, path
):
    with determinism.pinned_threads(1), command.quiet():
        expected = floor.process(loaded_from(stand_in, MICRO)[1], MAINS).metrics
        metrics = floor.process(loaded_from(stand_in, path)[1], MAINS).metrics
    for block, values in (("robustAmplitude", "values"), ("spectrum", "medianDb")):
        assert metrics[block]["unit"] == expected[block]["unit"]
        assert np.allclose(metrics[block][values], expected[block][values], atol=2e-3, rtol=0)
    assert metrics["robustAmplitude"]["unit"] == "uV"
    assert metrics["spectrum"]["unit"] == "dB of power spectral density, uV^2/Hz"


@pytest.mark.parametrize(
    ("path", "unit"), [(MICRO, "uV"), (SIGN, z.MICRO_SIGN), (SIGN, "\u03bcV"), (VOLTS, None)]
)
def test_an_earlier_floor_in_microvolts_replays_as_the_floor_run_now(
    stand_in, tmp_path, path, unit
):
    """Whatever spelling of microvolts it holds, what nemar-ica writes of it is what a floor run in
    the job writes."""
    source, loaded = loaded_from(stand_in, path)
    with command.quiet():
        document = zarr_floor_document(source, loaded, "1.0.0-b7", tmp_path, unit)
        with determinism.pinned_threads(1):
            now = floor.process(source.load(path))
            replayed = floor_source.replayed(source.load(path), document)
    assert replayed.metrics == now.metrics
    assert replayed.signal_indices == now.signal_indices
    assert np.array_equal(replayed.work["data"], now.work["data"])


@pytest.mark.parametrize(("path", "unit"), [(VOLTS, "V"), (MILLIVOLTS, "mV")])
def test_an_earlier_floor_that_called_microvolts_another_unit_is_refused(
    stand_in, tmp_path, path, unit
):
    source, loaded = loaded_from(stand_in, path)
    with command.quiet():
        document = zarr_floor_document(source, loaded, "1.0.0-b7", tmp_path, unit)
        with determinism.pinned_threads(1), pytest.raises(RecordingError) as caught:
            floor_source.replayed(source.load(path), document)
    assert (caught.value.code, caught.value.detail) == ("floor_refused", "replay_mismatch")
    cause = caught.value.__cause__
    assert isinstance(cause, replay.ReplayMismatch)
    assert (cause.step, cause.detail) == ("qc", "unit")


def test_an_earlier_floor_that_left_a_nan_typed_row_out_is_refused(stand_in, tmp_path, monkeypatch):
    """Floors before 1.0.0-b8 did not read ``nan`` as no type."""
    source, loaded = loaded_from(stand_in, NAN_TYPE)
    with command.quiet():
        with monkeypatch.context() as patch:
            patch.setattr(io, "UNTYPED", ("", "N/A", "NONE"))
            document = zarr_floor_document(source, loaded, "1.0.0-b7", tmp_path)
        with determinism.pinned_threads(1), pytest.raises(RecordingError) as caught:
            floor_source.replayed(source.load(NAN_TYPE), document)
    assert (caught.value.code, caught.value.detail) == ("floor_refused", "replay_mismatch")


# ---- the browser's matrix -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(stand_in, tmp_path_factory):
    return {
        path: decompose(stand_in, path, tmp_path_factory.mktemp("product"))
        for path in (MIXED, UNSTATED, BESIDE, SPELLED, MOST)
    }


def own_values(served, path: str, labels: list[str]) -> np.ndarray:
    """The store's physical values of the rows named, each in the unit it is written in."""
    _, level0 = store_files(served, path)
    rows = [ORDER.index(label) for label in labels]
    scale, offset = (np.array(level0.attrs[key])[rows, None] for key in ("scale", "offset"))
    return np.asarray(level0[:])[rows].astype(np.float64) * scale + offset


@pytest.mark.parametrize("path", [MIXED, UNSTATED, BESIDE, SPELLED])
def test_the_matrix_times_the_stores_own_values_is_the_unmixing_times_the_referenced_microvolts(
    runs, stand_in, path
):
    header, weights = matrix_of(runs[path], "servingunmixing.tsv")
    _, unmixing = matrix_of(runs[path], "unmixing.tsv")
    assert FLAT not in header
    raw = own_values(stand_in, path, header)
    factors = np.array([PER[WRITTEN[path][ORDER.index(label)]] for label in header])
    decomposition = unmixing @ referenced(raw * factors[:, None])
    assert worst_relative(weights @ raw, decomposition) <= RELATIVE


def test_the_reference_is_taken_before_the_units(stand_in):
    """An arbitrary unmixing, whose rows are not orthogonal to the common mode as a fitted one's are."""
    labels = [label for label in ORDER if label != FLAT]
    raw = own_values(stand_in, MIXED, labels)
    factors = [PER[UNITS[MIXED][ORDER.index(label)]] for label in labels]
    unmixing = np.random.default_rng(3).normal(size=(len(labels) - 1, len(labels)))
    browser = outputs.serving_unmixing(unmixing, factors) @ raw
    decomposition = unmixing @ referenced(raw * np.array(factors)[:, None])
    assert worst_relative(browser, decomposition) <= RELATIVE


@pytest.mark.parametrize(
    ("path", "unit"), [(MIXED, None), (UNSTATED, None), (BESIDE, "V"), (SPELLED, "uV")]
)
def test_the_activations_view_is_declared_only_when_one_unit_is_the_matrixs(runs, path, unit):
    """The view's transform names one unit and converts each row to it by the row's own unit, so a
    matrix that has folded a factor of its own into each column would be converted twice."""
    record = runs[path].product.record
    nemar = record["extensions"]["nemar"]
    assert block_of(runs[path])["browser_transform"]["unit"] == unit
    declared = {view["key"] for view in nemar["views"]}
    skipped = {view["key"]: view["reason"] for view in nemar.get("views_skipped") or []}
    assert ("icactivity" in declared) == (unit is not None)
    assert skipped.get("icactivity") == (None if unit else steps.NO_SHARED_UNIT)
    assert records.check(record, sj.validator()) == []


def test_nemar_ica_decomposes_no_row_left_out_for_its_unit(runs):
    run = runs[BESIDE]
    assert not {"E4", "E5"} & set(run.fit.good_channels)
    quality = step_of(run.product.record, "signal_channels")["qualityMetrics"]
    assert [row["name"] for row in quality["excludedByUnit"]] == ["E4", "E5"]
    typed = [list(row) for row in zip(ORDER, TYPES[BESIDE], strict=True)]
    given = block_of(run)["decomposition_input"]
    assert given["channel_types"] == typed
    assert given["channel_types_sha256"] == pipeline.types_sha256(typed)
    record = json.loads((run.directory / run.product.record_path).read_text(encoding="utf-8"))
    assert record["extensions"]["nemar"]["reader_units"] == run.source.reader_units[BESIDE]


def test_the_record_warns_when_most_rows_were_left_out_for_their_missing_unit(runs):
    def warnings(path):
        found = block_of(runs[path])["warnings"]
        return [w for w in found if w["warning"] == "most_eeg_rows_without_unit"]

    assert warnings(MOST) == [
        {"warning": "most_eeg_rows_without_unit", "n_left_out": 10, "n_eeg_or_untyped": 18}
    ]
    assert warnings(BESIDE) == []
