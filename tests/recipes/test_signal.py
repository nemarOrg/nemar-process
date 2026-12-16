"""``nemar-floor --input zarr`` writes each recording's cleaned EEG as one ``.bzx`` (nemar-cli ADR 0176).

The stand-in is the other Zarr tests' (real stores written by zarr, real HTTP with ``Range`` and the
Zarr host's redirect, the recipe's own transport, reader, steps and records; only ``fetch_https`` is
answered locally), given what a converted store carries: one store has a root ``nemar`` block, the
power-line frequency, electrode positions and an ``events`` group with events; another has a flat
channel the floor removes, a channel of no stated type, and positions for every channel. The command
runs once over them, and the files it wrote are read back: with Python's ``zipfile``, with nemar's own
layout, and as a Zarr store opened from the archive, and their samples are compared with the floor's
working copy after the bad-channel step, recomputed in this process through the same source. A
recording whose cleaned signal has a non-finite sample, a file over its bound, and the archive input
each write no file.
"""

from __future__ import annotations

import contextlib
import hashlib
import io as stdlib_io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import zarr
import zarr_support as z
from nemar_process import cli as command
from nemar_process import sj
from nemar_process.common import (
    bzx,
    determinism,
    naming,
    records,
    runner_facts,
    signal,
    zarr_hosts,
    zarr_input,
)
from nemar_process.common import plan as plans
from nemar_process.nemar_floor import outputs, zarr_recipe
from nemar_process.nemar_floor.pipeline import process
from recipe_support import DATASET, make_context
from zarr.storage import LocalStore, ZipStore

PARTIAL = "sub-20/eeg/sub-20_task-rest_eeg.edf"  # a flat channel, an untyped channel
SHORT = "sub-21/eeg/sub-21_task-rest_eeg.edf"  # 30 s: the bad-channel step is skipped (under 60 s)
SHORT_SAMPLES = 7_500
FLAT_ROW = 2  # E3 is flat: the flat-line step removes it
UNTYPED_ROW = 5  # E6 states no channel type
NEMAR_BLOCK = {
    "dataset_id": z.DATASET,
    "doi": "10.82901/nemar.{}".format(z.DATASET),
    "license": "CC0-1.0",
    "citation": "A stand-in dataset (2026). NEMAR.",
    "source_commit": z.SOURCE_COMMIT,
    "source_tree": "raw",
    "derived": False,
    "hed_version": None,
    "engine_version": "3",
    "contract_url": "https://zarr.nemar.org/xx000001/zarr/sub-01/eeg/sub-01_task-rest_eeg.zarr/",
    "provenance_fetch_failed": False,
}
EVENTS = {
    "onset": np.array([1.0, 12.5, 40.25]),
    "duration": np.array([0.0, 2.0, 0.5]),
    "code": np.array([0, 1, 0], dtype=np.int32),
}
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
]
SUCCEEDED = (z.EEG_ONE, z.EEG_TWO, z.EEG_MU, PARTIAL, SHORT)


def store_directory(served: z.Served, path: str) -> Path:
    return served.root / z.DATASET / "zarr" / z.zarr_name(path)


def write_events(store: Path) -> None:
    """An events group as biosigIO writes one: the code to label map, the count, three arrays."""
    root = zarr.open_group(store=LocalStore(store), mode="r+")
    group = root.create_group("events")
    for name, values in EVENTS.items():
        array = group.create_array(
            name, shape=values.shape, chunks=values.shape, dtype=values.dtype
        )
        array[:] = values
    group.attrs.update({"label_map": {"0": "go", "1": "stop"}, "n_events": len(EVENTS["onset"])})


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    attributes = {
        **z.root_attributes(z.POSITIONS, "CapTrak", "mm", source="dataset", file="electrodes.tsv"),
        "power_line_frequency": 50,
        "nemar": NEMAR_BLOCK,
    }
    served = z.Served(tmp_path_factory.mktemp("served"), attributes={z.EEG_ONE: attributes})
    write_events(store_directory(served, z.EEG_ONE))
    data = z._signal(20)
    data[FLAT_ROW] = 0
    types = tuple(None if row == UNTYPED_ROW else "EEG" for row in range(z.N_CHANNELS))
    z.add_store(
        served,
        PARTIAL,
        data,
        attributes=z.root_attributes(z.POSITIONS, "CapTrak", "mm"),
        types=types,
    )
    z.add_store(served, SHORT, z._signal(21)[:, :SHORT_SAMPLES])
    yield served
    served.close()


def fetching(served: z.Served) -> pytest.MonkeyPatch:
    patch = pytest.MonkeyPatch()
    patch.setattr(zarr_input, "fetch_https", z.StandIn(served.port).fetch)
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    return patch


def run_command(served: z.Served, out: Path) -> None:
    patch = fetching(served)
    try:
        with contextlib.redirect_stdout(stdlib_io.StringIO()):
            code = command.main(["run", "nemar-floor", "--input", "zarr", "--out", str(out), *ARGS])
    finally:
        patch.undo()
    assert code == 0


@pytest.fixture(scope="module")
def ran(stand_in, tmp_path_factory):
    out = tmp_path_factory.mktemp("product")
    run_command(stand_in, out)
    return out


def table(out: Path) -> dict[str, dict[str, str]]:
    lines = (out / "desc-nemarfloor_recordings.tsv").read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    return {
        row[0]: dict(zip(names, row, strict=True))
        for row in (line.split("\t") for line in lines[1:])
    }


def located(path: str, suffix: str, extension: str) -> str:
    return naming.product_path(path, "nemarfloor", suffix, extension)


def record_of(out: Path, path: str) -> dict:
    return json.loads((out / located(path, "signalJourney", "json")).read_text(encoding="utf-8"))


def run_mains(out: Path):
    """The dataset's mains as the command's run decided it, from its dataset record."""
    from nemar_process.nemar_floor import mains

    record = json.loads((out / "desc-nemarfloor_signalJourney.json").read_text(encoding="utf-8"))
    return mains.of(mains.held(record["extensions"]["nemar"]["mains"]))


def cleaned(served: z.Served, path: str, out: Path):
    """The floor's working copy after the bad-channel step, recomputed in this process through the
    same source the command reads, with the dataset's mains the command's run decided (``out``), what
    the store gives its signal, and the source."""
    patch = fetching(served)
    try:
        source = zarr_input.ZarrSource(
            z.ORIGIN,
            z.DATASET,
            z.VERSION,
            zarr_input.attest(z.SOURCE_COMMIT),
            max_bytes=z.TEST_MAX_BYTES,
        )
        source.open()
        source.select([])
        loaded = source.load(path, signal=True)
    finally:
        patch.undo()
    taken = loaded.signal
    assert taken is not None  # the load was asked for what a signal copies of its store
    with determinism.pinned_threads():
        result = process(loaded, run_mains(out))
    return result, taken, source


# ---- the files --------------------------------------------------------------------------------


def test_one_signal_file_per_recording_with_its_size_in_the_table(ran):
    rows = table(ran)
    for path in SUCCEEDED:
        assert rows[path]["status"] == "succeeded"
        file = ran / located(path, "eeg", "bzx")
        assert int(rows[path]["signal_size"]) == file.stat().st_size
        assert "signal:" not in rows[path]["skipped_steps"]
    for path, row in rows.items():
        if row["status"] != "succeeded":
            assert row["signal_size"] == "n/a"
            assert not (ran / located(path, "eeg", "bzx")).exists()
    assert sorted(p.relative_to(ran).as_posix() for p in ran.rglob("*.bzx")) == sorted(
        located(path, "eeg", "bzx") for path in SUCCEEDED
    )
    # the scratch store is gone with its directory
    assert not [p for p in ran.rglob("*") if p.name.startswith(".signal-")]


def test_the_record_names_the_file_as_a_signal_output_of_a_last_step(ran):
    validator = sj.validator()
    for path in SUCCEEDED:
        record = record_of(ran, path)
        assert records.check(record, validator) == []
        assert plans.verify(record) == []
        step = record["processingSteps"][-1]
        assert step["stepId"] == "signal"
        assert step["name"] == signal.FUNCTION
        assert step["parameters"]["writer"] == signal.WRITER
        assert step["parameters"]["writer_version"] == "1.2.14"
        assert step["parameters"]["packing"] == {
            "rule": "nemar-cli ADR 0176 decision 6",
            "vectors_sha256": bzx.VECTORS_SHA256,
        }
        assert step["parameters"]["codec"] == signal.CODEC
        assert step["parameters"]["view_levels"] == 0
        assert step["parameters"]["rules"] == {"max_size": 5_000_000_000}
        # it takes the bad-channel step's working copy, not the quality step's (a recording too short
        # for that step: test_a_skipped_bad_channel_step_hands_on_the_copy_of_the_last_step_before_it)
        if path != SHORT:
            assert step["dependsOn"] == ["bad_channels"]
            assert step["inputSources"][0]["outputId"] == "EEG working copy after bad_channels"
        location = located(path, "eeg", "bzx")
        (target,) = [t for t in step["outputTargets"] if t["targetType"] == "file"]
        assert target["location"] == location
        assert target["format"] == "BZX"
        (entry,) = [e for e in record["extensions"]["nemar"]["outputs"] if e["role"] == "signal"]
        data = (ran / location).read_bytes()
        assert entry == {
            "location": location,
            "role": "signal",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        assert step["qualityMetrics"]["bytes"] == len(data)
        assert step["qualityMetrics"]["contentFormat"] == "nemar.store-content.v1"


def test_the_file_is_the_rules_archive_of_one_store_read_from_its_central_directory(ran):
    data = (ran / located(z.EEG_ONE, "eeg", "bzx")).read_bytes()
    with zipfile.ZipFile(stdlib_io.BytesIO(data)) as archive:
        names = [info.filename for info in archive.infolist()]
        assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())
        assert archive.comment == b'{"biosig-zarr":{"format":"biosigio-zarr","format_version":2}}'
        entries = {name: archive.read(name) for name in names}
    assert names[0] == "zarr.json"
    assert not [name for name in names if name.endswith("/")]
    # packing what the archive holds again gives the same bytes: the rule's order and fields
    assert bzx.pack(entries) == data


def test_the_store_reads_back_with_every_sample_within_half_a_scale(ran, stand_in):
    for path in (z.EEG_ONE, PARTIAL):
        result, _taken, _source = cleaned(stand_in, path, ran)
        work = np.asarray(result.work["data"], dtype=np.float64)
        file = ran / located(path, "eeg", "bzx")
        with ZipStore(file, mode="r") as store:
            root = zarr.open_group(store=store, mode="r")
            assert list(root.attrs["channel_groups"]) == ["eeg_250hz"]
            group = root["eeg_250hz"]
            level = group["0"]
            digital = np.asarray(level[:])
            scale = np.asarray(level.attrs["scale"])
            offset = np.asarray(level.attrs["offset"])
            assert digital.dtype == np.int16
            assert digital.shape == work.shape
            physical = digital.astype(np.float64) * scale[:, None] + offset[:, None]
            error = np.abs(physical - work)
            assert (error <= scale[:, None] / 2 * (1 + 1e-9)).all()
            # each channel's own range, never the serving copy's: its extremes are the int16 extremes
            assert (digital.min(axis=1) == -32768).all()
            assert (digital.max(axis=1) == 32767).all()
            assert group.attrs["rate"] == z.RATE == result.srate_hz
            assert group.attrs["n_samples"] == z.N_SAMPLES
            assert group.attrs["n_view_levels"] == 0
            assert group.attrs["view_levels"] == []
            assert list(group["view"].keys()) == []
            assert level.metadata.chunk_grid.chunk_shape == (work.shape[0], 18_000)
            codecs = level.metadata.to_dict()["codecs"][0]["configuration"]
            assert list(codecs["chunk_shape"]) == [work.shape[0], 1000]  # 4 s chunks in a shard
            blosc = codecs["codecs"][1]["configuration"]
            assert {key: blosc[key] for key in ("cname", "clevel", "shuffle")} == {
                key: signal.CODEC[key] for key in ("cname", "clevel", "shuffle")
            }
            for channel in group.attrs["channels"]:
                assert channel["unit"] == "uV"
                assert channel["original_rate"] == channel["target_rate"] == z.RATE


def test_the_kept_channels_carry_the_sources_labels_types_and_positions(ran, stand_in):
    record = record_of(ran, PARTIAL)
    (flatline,) = [step for step in record["processingSteps"] if step["stepId"] == "flatline"]
    removed = flatline["qualityMetrics"]["removedChannels"]
    assert removed == [z.LABELS[FLAT_ROW]]
    kept = [label for label in z.LABELS if label not in removed]
    with ZipStore(ran / located(PARTIAL, "eeg", "bzx"), mode="r") as store:
        root = zarr.open_group(store=store, mode="r")
        channels = root["eeg_250hz"].attrs["channels"]
        attributes = root.attrs.asdict()
    assert [channel["label"] for channel in channels] == kept
    for channel in channels:
        if channel["label"] == z.LABELS[UNTYPED_ROW]:
            assert "channel_type" not in channel
        else:
            assert channel["channel_type"] == "EEG"
    assert list(attributes["electrode_positions"]) == kept
    assert attributes["electrode_coordinate_system"] == "CapTrak"
    assert attributes["electrode_coordinate_units"] == "mm"
    assert "power_line_frequency" not in attributes  # the source states none


def test_the_root_is_the_sources_with_derived_true_and_the_derivation(ran, stand_in):
    record = record_of(ran, z.EEG_ONE)
    nemar = record["extensions"]["nemar"]
    with ZipStore(ran / located(z.EEG_ONE, "eeg", "bzx"), mode="r") as store:
        attributes = zarr.open_group(store=store, mode="r").attrs.asdict()
    assert attributes["format"] == "biosigio-zarr"
    assert attributes["format_version"] == 2
    assert attributes["biosigio_version"] == "1.2.14"
    assert attributes["recording_metadata"] == {}
    assert attributes["subject_info_excluded"] is True
    assert "created_utc" not in attributes
    assert attributes["power_line_frequency"] == 50
    assert attributes["electrode_positions_source"] == "dataset"
    assert attributes["electrode_positions"] == {k: list(v) for k, v in z.POSITIONS.items()}
    block = dict(attributes["nemar"])
    derivation = block.pop("derivation")
    assert block == {**NEMAR_BLOCK, "derived": True, "contract_url": None}
    engine = nemar["engine"]
    assert derivation == {
        "format": "nemar.derived-signal.v1",
        "recipe": "nemar-floor",
        "recipe_version": nemar["recipe"]["version"],
        "engine": "{}@{}".format(engine["package"], engine["version"]),
        "steps": changed(record),
        "record": Path(located(z.EEG_ONE, "signalJourney", "json")).name,
        "source": {
            "path": z.EEG_ONE,
            "group": "eeg_250hz",
            "content_sha256": nemar["input"]["content_sha256"],
            "locations": nemar["input"]["locations"],
        },
    }
    # the source row is the one the job's input digest states for the store
    stores = z.input_stores(ran, "nemarfloor")["stores_content"]
    assert derivation["source"] in stores
    # the partial store's derivation names the flat-line step, which removed a channel there
    with ZipStore(ran / located(PARTIAL, "eeg", "bzx"), mode="r") as store:
        steps = zarr.open_group(store=store, mode="r").attrs["nemar"]["derivation"]["steps"]
    assert steps == changed(record_of(ran, PARTIAL))
    assert "flatline" in steps


def changed(record: dict) -> list[str]:
    """The steps of a record that changed its samples, read from what each step states it did: the
    signal channels selected, a channel removed, the drift filter, a line-noise round kept."""
    found = []
    for step in record["processingSteps"]:
        quality = step["qualityMetrics"]
        if (
            step["stepId"] in ("signal_channels", "drift")
            or (step["stepId"] in ("flatline", "bad_channels") and quality.get("nRemoved"))
            or (step["stepId"] == "line_noise" and quality.get("status") in ("cleaned", "reduced"))
        ):
            found.append(step["stepId"])
    return found


def test_the_events_group_is_the_sources_byte_for_byte(ran, stand_in):
    source = store_directory(stand_in, z.EEG_ONE)
    expected = {
        p.relative_to(source).as_posix(): p.read_bytes()
        for p in (source / "events").rglob("*")
        if p.is_file()
    }
    assert {"events/zarr.json", "events/onset/c/0", "events/code/zarr.json"} <= set(expected)
    with zipfile.ZipFile(ran / located(z.EEG_ONE, "eeg", "bzx")) as archive:
        held = {
            name: archive.read(name) for name in archive.namelist() if name.startswith("events/")
        }
    assert held == expected
    # a store with no events group keeps the empty one the exporter writes
    with zipfile.ZipFile(ran / located(z.EEG_TWO, "eeg", "bzx")) as archive:
        events = json.loads(archive.read("events/zarr.json"))["attributes"]
    assert events == {"label_map": {}, "n_events": 0}


def test_no_runner_fact_is_in_any_attribute_of_any_signal(ran):
    for file in ran.rglob("*.bzx"):
        with zipfile.ZipFile(file) as archive:
            for name in archive.namelist():
                if name.endswith("zarr.json"):
                    document = json.loads(archive.read(name))
                    assert not runner_facts.holds_fact(document), (file.name, name)


def test_the_step_states_the_signals_content_digest_as_a_reader_computes_it(ran, stand_in):
    from eegprep_lean import Window

    record = record_of(ran, z.EEG_ONE)
    stated = record["processingSteps"][-1]["qualityMetrics"]["contentSha256"]
    with ZipStore(ran / located(z.EEG_ONE, "eeg", "bzx"), mode="r") as store:
        group = zarr.open_group(store=store, mode="r")["eeg_250hz"]
        level = group["0"]
        physical = np.asarray(level[:]).astype(np.float64)
        physical *= np.asarray(level.attrs["scale"])[:, None]
        physical += np.asarray(level.attrs["offset"])[:, None]
        labels = tuple(channel["label"] for channel in group.attrs["channels"])
    window = Window(
        data=physical,
        channels=tuple(range(len(labels))),
        start_sample=0,
        rate=z.RATE,
        group_name="eeg_250hz",
        physical=True,
        labels=labels,
        unit="uV",
    )
    assert zarr_input.window_content_sha256(window) == stated


# ---- what is not written ------------------------------------------------------------------------


def stage(stand_in, ran, tmp_path, path, mutate=None, max_bytes=signal.MAX_BYTES):
    """The signal step on a real floor result of ``path`` (``mutate`` may change its working copy),
    then the product written from it: what a recording of a run is given."""
    result, taken, source = cleaned(stand_in, path, ran)
    if mutate is not None:
        mutate(result.work["data"])
    context = make_context()
    recording = source.recording(source.index.store(path))
    staged = zarr_recipe.signal_stage(
        result, recording, context, tmp_path, taken, max_bytes=max_bytes
    )
    product = outputs.write_product(
        recording,
        context,
        tmp_path,
        result,
        [],
        info=zarr_recipe.INFO,
        extra_products=staged.products,
        nemar_extra=source.recording_extras(path),
    )
    return staged, product


def test_a_non_finite_cleaned_sample_writes_no_file_and_says_why(stand_in, ran, tmp_path):
    def poison(data):
        data[1, 1234] = np.nan

    staged, product = stage(stand_in, ran, tmp_path, z.EEG_TWO, poison)
    assert staged == zarr_recipe.SignalStage((), None)
    assert not list(tmp_path.rglob("*.bzx"))
    assert not [p for p in tmp_path.rglob("*") if p.name.startswith(".signal-")]
    nemar = product.record["extensions"]["nemar"]
    assert nemar["skipped_steps"][-1] == {
        "step_id": "signal",
        "function": signal.FUNCTION,
        "reason": "signal_nonfinite",
    }
    assert "signal" not in [step["stepId"] for step in product.record["processingSteps"]]
    assert "signal:signal_nonfinite" in product.row["skipped_steps"]
    # the rest of the product is kept
    assert any(location.endswith("_channels.tsv") for location in product.files)
    assert plans.verify(product.record) == []


def test_the_bound_is_the_files_own_size_inclusive(stand_in, ran, tmp_path):
    """A file of exactly ``max_bytes`` is written; one byte over, nothing is, and the rest of the
    product is kept."""
    size = (ran / located(z.EEG_TWO, "eeg", "bzx")).stat().st_size
    at = tmp_path / "at"
    staged, product = stage(stand_in, ran, at, z.EEG_TWO, max_bytes=size)
    assert staged.size == size
    assert (at / located(z.EEG_TWO, "eeg", "bzx")).stat().st_size == size
    over = tmp_path / "over"
    staged, product = stage(stand_in, ran, over, z.EEG_TWO, max_bytes=size - 1)
    assert staged.products == ()
    assert staged.size is None
    assert not list(over.rglob("*.bzx"))
    assert product.record["extensions"]["nemar"]["skipped_steps"][-1]["reason"] == (
        "signal_too_large"
    )
    assert "signal:signal_too_large" in product.row["skipped_steps"]
    assert located(z.EEG_TWO, "channels", "tsv") in product.files
    assert (over / located(z.EEG_TWO, "channels", "tsv")).is_file()


def test_a_signal_without_what_its_store_gives_is_an_internal_error(stand_in, ran, tmp_path):
    from nemar_process.common.errors import RecordingError

    result, _taken, source = cleaned(stand_in, z.EEG_TWO, ran)
    recording = source.recording(source.index.store(z.EEG_TWO))
    with pytest.raises(RecordingError) as failed:
        zarr_recipe.signal_stage(result, recording, make_context(), tmp_path, None)
    assert (failed.value.code, failed.value.step, failed.value.detail) == (
        "internal_error",
        "signal",
        "no_signal_source",
    )


def test_the_archive_input_writes_no_signal_and_no_signal_step(tmp_path):
    out = tmp_path / "product"
    code = command.main(["run", "nemar-floor", "--dataset-dir", str(DATASET), "--out", str(out)])
    assert code == 0
    assert not list(out.rglob("*.bzx"))
    for row in table(out).values():
        assert row["signal_size"] == "n/a"
    for file in out.rglob("*_desc-nemarfloor_signalJourney.json"):
        record = json.loads(file.read_text(encoding="utf-8"))
        assert "signal" not in [step["stepId"] for step in record["processingSteps"]]
        assert "signal" not in [
            skip["step_id"] for skip in record["extensions"]["nemar"]["skipped_steps"]
        ]


def test_a_store_whose_attributes_would_hold_a_runner_fact_is_refused(stand_in, ran, tmp_path):
    result, taken, _source = cleaned(stand_in, z.EEG_ONE, ran)
    poisoned = taken._replace(root={**taken.root, "nemar": {**NEMAR_BLOCK, "threads": 4}})
    out = tmp_path / "eeg.bzx"
    channels = [taken.channels[index] for index in result.signal_indices]
    with pytest.raises(ValueError, match="runner fact"):
        signal.write_signal(
            out,
            result.work["data"],
            rate=result.srate_hz,
            channels=channels,
            source=poisoned,
            derivation={"format": signal.DERIVATION_FORMAT},
        )
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_two_runs_write_the_same_bytes(stand_in, ran, tmp_path):
    """The command run again on the same stand-in writes every signal file byte for byte the same."""
    again = tmp_path / "again"
    run_command(stand_in, again)

    def digests(out: Path) -> dict[str, str]:
        return {
            file.relative_to(out).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(out.rglob("*.bzx"))
        }

    first = digests(ran)
    assert len(first) == len(SUCCEEDED)
    assert digests(again) == first


def test_a_skipped_bad_channel_step_hands_on_the_copy_of_the_last_step_before_it(ran):
    """A recording under 60 s skips the bad-channel step: the signal takes the working copy of the last
    step that ran before it (the drift filter always runs, so it is the line-noise step or its
    measurement), and the record names that step as its input and dependency."""
    record = record_of(ran, SHORT)
    nemar = record["extensions"]["nemar"]
    assert {
        "step_id": "bad_channels",
        "function": "eegprep.clean_channels",
        "reason": "too_short",
    } in (nemar["skipped_steps"])
    ids = [step["stepId"] for step in record["processingSteps"]]
    assert "bad_channels" not in ids
    before = [i for i in ids if i in ("drift", "line_noise_measure", "line_noise")][-1]
    assert before in ("line_noise_measure", "line_noise")
    step = record["processingSteps"][-1]
    assert step["stepId"] == "signal"
    assert step["dependsOn"] == [before]
    assert step["inputSources"][0]["outputId"] == "EEG working copy after {}".format(before)
    assert records.references_problems(record) == []
    assert plans.verify(record) == []
    assert (ran / located(SHORT, "eeg", "bzx")).is_file()


def test_the_writer_imports_and_writes_without_wfdb(tmp_path):
    """biosigIO declares wfdb, which the floor's image leaves out (card BIO1): its Zarr exporter imports
    and writes a store without it."""
    import importlib
    import importlib.util

    assert importlib.util.find_spec("wfdb") is None
    importlib.import_module("biosigio.exporters.zarr")
    values = np.random.default_rng(7).normal(0, 20, (3, 2_600))
    group = signal._export(tmp_path / "store.zarr", values, z.RATE)
    level = zarr.open_group(store=str(tmp_path / "store.zarr"), mode="r")[group]["0"]
    assert np.asarray(level[:]).shape == (3, 2_600)
