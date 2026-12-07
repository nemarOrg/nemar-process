"""nemar-ica's quality views end to end (ADR 0137, phase P7): the command on a tiny fixture, every view.

``nemar-recipe run nemar-ica`` runs in its own process (the stand-in runtime's way of running a recipe,
``test_floor_launch.STANDIN_COMMAND``) on the repository's EEG fixture (one recording, 22 channels,
282 seconds at 200 Hz), five iterations on the CPU with one thread, given the serving index that lists
the recording (``tests/fixtures/ica-views/index.json``: the converter keeps 200 Hz, under its 250 Hz
ceiling). What a backend and a renderer read of the product is checked as they read it:

* the product tree: the files of one recording and of the dataset, TSV and JSON only, and the file
  count against nemar-ica's ``maxFiles`` (``views_support.NEMAR_ICA_MAX_FILES``, which
  tests/contract/test_progress_drift.py holds to nemar-cli's registry at the progress pin);
* the views: the recipe's three, then the plugins' two, each declaration valid, each file it names in
  the product with its declared size and SHA-256 and an output of a step of the record, the serving
  copy's group the one the index lists, the window chosen on that grid;
* the record: every check of the writer (``records.problems_of``), the plan read back from it, and the
  recording's ``dataQuality`` entry as nemar-cli's backend projects it (``record_entry``), valid against
  the bundle and passing ``nemar.record-checks.v1`` (``views.record_findings``);
* the dataset ``dataQuality`` document, and the table's row as nemar-cli's rules count it.

The produced product is the source of the fixtures of nemar-cli's backend (B1, B2) and of the website:
a copy is kept in ``tests/fixtures/ica-views/product/`` with the index it was given, and the test
holds the copy to a fresh run (the skeleton of every JSON file with its floats and what a machine or a
release changes masked, every TSV header, the plan and plugins, the store inputs, view parameters,
captions and bases, the metric names and units and the dataQuality shape; the digits differ by
platform, and the copy was made on one machine) and runs a backend's checks on it. ``NEMAR_ICA_VIEWS_PRODUCT`` names
a directory to write the fresh product and its index into, which is how the copy is made again
(tests/fixtures/ica-views/README.md).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from recipe_support import DATASET, DATASET_ID, DATASET_VERSION, ROOT, require_runtime
from test_floor_launch import STANDIN_COMMAND
from views_support import NEMAR_ICA_MAX_FILES, check_view_files, product_files

FIXTURE = ROOT / "tests" / "fixtures" / "ica-views"
INDEX = FIXTURE / "index.json"
SNAPSHOT = FIXTURE / "product"
KEEP = "NEMAR_ICA_VIEWS_PRODUCT"
RECORDING = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_eeg.edf"
STEM = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarica_"
GROUP = "eeg_200hz"
SOURCE_COMMIT = "5" * 40
ARGUMENTS = [
    "run",
    "nemar-ica",
    "--dataset-dir",
    str(DATASET),
    "--dataset-id",
    DATASET_ID,
    "--dataset-version",
    DATASET_VERSION,
    "--source-commit",
    SOURCE_COMMIT,
    "--image-digest",
    "sha256:" + "e" * 64,
    "--run-id",
    "ica-views-e2e",
    "--ica-max-iter",
    "5",
    "--ica-device",
    "cpu",
    "--ica-threads",
    "1",
]
RECORDING_FILES = (
    "asr.json",
    "badsegments.tsv",
    "chanlocs.tsv",
    "channels.tsv",
    "components.tsv",
    "filters.json",
    "ica.json",
    "icclasses.json",
    "mixing.tsv",
    "qc.json",
    "samplemask.tsv",
    "servingunmixing.tsv",
    "signalJourney.json",
    "spectrum.tsv",
    "sphere.tsv",
    "unmixing.tsv",
    "weights.tsv",
)
DATASET_FILES = (
    "desc-nemarica_dataquality.json",
    "desc-nemarica_datagate.json",
    "desc-nemarica_recordings.tsv",
    "desc-nemarica_signalJourney.json",
)
VIEWS = [
    ("icmaps", "nemar.ic-maps", "recipe"),
    ("icactivity", "nemar.ic-activity", "recipe"),
    ("midsegment", "nemar.signal-window", "recipe"),
    ("icclasses", "nemar.ic-classes", "plugin"),
    ("spectrum", "nemar.spectrum", "plugin"),
]
# The dataset size nemar-cli's estimate of nemar-ica's maxFiles holds headroom for.
RECORDINGS_HELD = 1_000


def run_recipe(out: Path, *extra: str, arguments=ARGUMENTS) -> subprocess.CompletedProcess:
    environment = {**os.environ, "MPLBACKEND": "Agg"}
    return subprocess.run(
        [
            sys.executable,
            *STANDIN_COMMAND[1:],
            *arguments,
            "--out",
            str(out),
            *extra,
        ],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


@pytest.fixture(scope="module")
def produced(tmp_path_factory) -> Path:
    require_runtime()
    out = tmp_path_factory.mktemp("ica-views") / "product"
    done = run_recipe(out, "--serving-index", str(INDEX))
    assert done.returncode == 0, done.stderr[-3000:]
    final = json.loads(done.stdout.strip().splitlines()[-1])
    assert final["counts"] == {"discovered": 1, "failed": 0, "skipped": 0, "succeeded": 1}
    keep = os.environ.get(KEEP)
    if keep:
        target = Path(keep)
        shutil.rmtree(target / "product", ignore_errors=True)
        shutil.copytree(out, target / "product")
        if (target / "index.json").resolve() != INDEX.resolve():
            shutil.copy(INDEX, target / "index.json")
    return out


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def record_of(root: Path) -> dict:
    return read_json(root / (STEM + "signalJourney.json"))


def views_of(record: dict) -> dict:
    return {view["key"]: view for view in record["extensions"]["nemar"]["views"]}


def table_rows(root: Path) -> list[dict]:
    lines = (root / "desc-nemarica_recordings.tsv").read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    return [dict(zip(names, line.split("\t"), strict=True)) for line in lines[1:]]


def record_entry(root: Path) -> dict:
    """The recording's ``dataQuality`` entry for nemar-ica (``recordRecipeResults``), as nemar-cli's
    backend projects it from the record: the recipe's metrics (``extensions.nemar.metrics``) and each
    plugin's that ran (its step's ``qualityMetrics``), the views and the views skipped, and the SHA-256
    of the record's bytes."""
    data = (root / (STEM + "signalJourney.json")).read_bytes()
    record = json.loads(data)
    nemar = record["extensions"]["nemar"]
    metrics = dict(nemar["metrics"])
    by_step = {step["stepId"]: step for step in record["processingSteps"]}
    for plugin in nemar["plugins"]:
        if plugin["status"] == "ran":
            metrics.update(by_step[plugin["name"]].get("qualityMetrics") or {})
    entry = {
        "recipe_version": nemar["recipe"]["version"],
        "input_kind": "bids",
        "profile": nemar["mask_grid"]["profile"],
        "record_sha256": hashlib.sha256(data).hexdigest(),
        "metrics": metrics,
        "views": nemar["views"],
    }
    if "views_skipped" in nemar:
        entry["views_skipped"] = nemar["views_skipped"]
    return entry


# ---- the run and the product tree ---------------------------------------------------------------------


def test_the_product_is_one_recordings_files_and_the_datasets(produced):
    names = product_files(produced)  # TSV and JSON only: no image is stored
    assert names == sorted([*(STEM + name for name in RECORDING_FILES), *DATASET_FILES])


def test_the_file_count_holds_the_registrys_max_files_for_a_thousand_recordings(produced):
    """nemar-cli's estimate for nemar-ica: the files of a recording, the record's among them, times a
    dataset of a thousand recordings, and the dataset's, are within the registry's maxFiles
    (``NEMAR_ICA_MAX_FILES``, held to the registry at the progress pin by the drift test)."""
    per_recording = len([name for name in product_files(produced) if name.startswith(STEM)])
    assert per_recording == len(RECORDING_FILES) == 17
    assert per_recording * RECORDINGS_HELD + len(DATASET_FILES) <= NEMAR_ICA_MAX_FILES


def test_the_serving_index_lists_the_recording_on_the_grid_the_floor_read(produced):
    """The committed index is what the data plane lists for the fixture: the converter keeps 200 Hz,
    so the serving copy's grid is the one the floor read."""
    grid = record_of(produced)["extensions"]["nemar"]["mask_grid"]
    (store,) = read_json(INDEX)["stores"]
    (group,) = store["groups"]
    assert (store["path"], group["name"], group["modality"]) == (RECORDING, GROUP, "EEG")
    assert (group["rate"], group["n_samples"]) == (grid["rate"], grid["n_samples"])
    assert read_json(INDEX)["dataset_id"] == DATASET_ID


# ---- the views -------------------------------------------------------------------------------------


def test_every_view_is_declared_in_order_with_its_files_and_their_digests(produced):
    from nemar_process.common import records, views

    record = record_of(produced)
    nemar = record["extensions"]["nemar"]
    assert [(v["key"], v["kind"], *v["source"]) for v in nemar["views"]] == VIEWS
    assert "views_skipped" not in nemar
    for declaration in nemar["views"]:
        assert views.declaration_errors(declaration) == [], declaration["key"]
    named = check_view_files(produced, record)  # each file: its declared size and SHA-256
    assert set(named) == {
        STEM + name
        for name in (
            "mixing.tsv",
            "chanlocs.tsv",
            "components.tsv",
            "servingunmixing.tsv",
            "badsegments.tsv",
            "channels.tsv",
            "icclasses.json",
            "spectrum.tsv",
        )
    }
    assert records.views_problems(record) == []  # each an output of a step, sized and digested
    text = (produced / (STEM + "signalJourney.json")).read_text(encoding="utf-8")
    assert views.ijson_problem(text, require_object=True) is None  # so each has its view digest


def test_the_views_of_the_serving_copy_name_the_group_the_index_lists(produced):
    from nemar_process.common import views

    found = views_of(record_of(produced))
    for key in ("icactivity", "midsegment"):
        (store,) = [item["store"] for item in found[key]["inputs"] if "store" in item]
        assert store == {
            "recording": RECORDING,
            "group": GROUP,
            "content_sha256": None,
            "profile": "archive",
        }
    ica = record_of(produced)["extensions"]["nemar"]["ica"]
    assert ica["serving_index"] == {
        "sha256": hashlib.sha256(INDEX.read_bytes()).hexdigest(),
        "dataset_id": DATASET_ID,
        "source_commit": read_json(INDEX)["source_commit"],
        "row": {"path": RECORDING, "group": GROUP, "rate": 200.0, "n_samples": 56_400},
        "reason": None,
        "attestation": None,  # an index of the run's own commit needs none
    }
    window = found["midsegment"]["parameters"]
    rows = views.read_table(
        (produced / (STEM + "badsegments.tsv")).read_bytes(),
        views.SEGMENT_COLUMNS,
        ("onset", "duration"),
    )
    chosen = [k for k in range(56_400) if window["start_s"] <= k / 200.0 < window["start_s"] + 2]
    assert len(chosen) == 400
    for row in rows:
        assert not any(row["onset"] <= k / 200.0 < row["onset"] + row["duration"] for k in chosen)


def test_the_plugins_views_are_what_their_kinds_read(produced):
    from nemar_process.common import views

    record = record_of(produced)
    found = views_of(record)
    spectrum = {entry["role"]: entry for entry in found["spectrum"]["data"]}
    maps = {entry["role"]: entry for entry in found["icmaps"]["data"]}
    assert spectrum["layout"] == maps["layout"]  # the recipe's one layout
    header, rows = views.read_tsv((produced / spectrum["values"]["location"]).read_bytes())
    layout_header, layout_rows = views.read_tsv(
        (produced / maps["layout"]["location"]).read_bytes()
    )
    unmixing, _ = views.read_tsv((produced / (STEM + "unmixing.tsv")).read_bytes())
    names = [row[layout_header.index("name")] for row in layout_rows]
    assert list(header[1:]) == names == list(unmixing)
    parameters = found["spectrum"]["parameters"]
    assert parameters["upper_hz"] == 100.0  # the Nyquist frequency, under 125 Hz
    freqs = [float(row[0]) for row in rows]
    assert freqs == [k / parameters["window_s"] for k in range(1, len(freqs) + 1)]
    assert freqs[-1] == 100.0
    (classes,) = found["icclasses"]["data"]
    content = read_json(produced / classes["location"])
    rank = record["extensions"]["nemar"]["ica"]["rank"]
    assert sum(content["counts"]) == content["n_components"] == rank


def test_every_mixing_column_of_the_product_and_the_kept_copy_is_at_an_rms_of_one(produced):
    """The components are stored at EEGLAB's default scale (nemar-ica's ``scale_components``): every
    column of ``_mixing.tsv`` has a root mean square of 1 within 1e-9, fresh and in the kept copy."""
    from nemar_process.common import views

    found = []
    for root in (produced, SNAPSHOT):
        _, rows = views.read_tsv((root / (STEM + "mixing.tsv")).read_bytes())
        values = [[float(value) for value in row] for row in rows]
        for column in range(len(values[0])):
            rms = (sum(row[column] ** 2 for row in values) / len(values)) ** 0.5
            found.append(abs(rms - 1))
    assert max(found) <= 1e-9


# ---- the record and its dataQuality entry -------------------------------------------------------------


def test_the_record_passes_every_check_and_its_plan_holds_both_plugins(produced):
    from nemar_process import sj
    from nemar_process.common import plan as plans
    from nemar_process.common import records

    record = record_of(produced)
    assert records.problems_of(record, sj.validator()) == []
    assert plans.verify(record) == []
    resolved = plans.resolved_plan(record)
    assert plans.plan_hash(resolved) == record["extensions"]["nemar"]["plan_hash"]
    plugin_steps = [entry for entry in resolved["steps"] if "plugin" in entry]
    assert [entry["step_id"] for entry in plugin_steps] == ["nemar-quality", "nemar-spectrum"]
    (row,) = table_rows(produced)
    assert row["plan_hash"] == record["extensions"]["nemar"]["plan_hash"]


def test_the_recordings_data_quality_entry_validates_and_passes_the_record_checks(produced):
    from nemar_process.common import contract, views

    entry = record_entry(produced)
    document = {"level": "record", "recipes": {"nemar-ica": entry}}
    validator = contract.bundle_validator("nsc:/extensions/dataQuality.schema.json#/$defs/record")
    assert sorted(error.message for error in validator.iter_errors(document)) == []
    assert views.record_findings("nemar-ica", entry) == []
    brain = entry["metrics"]["nemar-quality:percentBrainComponents"]
    assert brain["plugin"] == {"name": "nemar-quality", "version": "0.2.0"}
    mir = entry["metrics"]["nemar-quality:mutualInformationReduction"]
    assert (mir["plugin"], mir["unit"]) == ({"name": "nemar-quality", "version": "0.2.0"}, "nat")
    assert isinstance(mir["value"], float)
    assert entry["metrics"]["icaRank"]["recipe"]["name"] == "nemar-ica"


def test_the_table_row_fills_the_brain_share_and_mir_and_counts_every_checkpoint_passed(produced):
    from nemar_launch import checkpoints as rules
    from nemar_process.nemar_ica import steps

    record = record_of(produced)
    lines = (produced / "desc-nemarica_recordings.tsv").read_text(encoding="utf-8").splitlines()
    (row,) = table_rows(produced)
    value = record["summaryMetrics"]["nemar-quality:percentBrainComponents"]
    assert float(row["pct_brain_components"]) == value
    (quality,) = [s for s in record["processingSteps"] if s["stepId"] == "nemar-quality"]
    mir = quality["qualityMetrics"]["nemar-quality:mutualInformationReduction"]["value"]
    assert float(row["mir_nats"]) == round(mir, 6)
    assert row["skipped_steps"] == "n/a"
    (parsed,) = rules.parse_recordings_lines(lines)
    outcomes = rules.recording_outcomes(parsed, steps.CHECKPOINTS)
    assert [outcome["status"] for outcome in outcomes] == ["passed"] * len(steps.CHECKPOINTS)


def test_the_dataset_data_quality_document_holds_the_plugins_metrics(produced):
    from nemar_process.common import dataquality

    document = read_json(produced / "desc-nemarica_dataquality.json")
    assert dataquality.problems(document) == []
    (entry,) = document["recipes"].values()
    assert entry["counts"] == {"passed": 1, "failed": 0, "skipped": 0, "total": 1}
    record_bytes = (produced / "desc-nemarica_signalJourney.json").read_bytes()
    assert entry["record_sha256"] == hashlib.sha256(record_bytes).hexdigest()
    (row,) = table_rows(produced)
    brain = entry["distributions"]["nemar-quality:percentBrainComponents"]
    assert (brain["n"], brain["unit"]) == (1, "%")
    value = float(row["pct_brain_components"])
    assert entry["observed_range"]["nemar-quality:percentBrainComponents"] == {
        "min": value,
        "max": value,
    }
    mir = entry["distributions"]["nemar-quality:mutualInformationReduction"]
    assert (mir["n"], mir["unit"], mir["histogram"]["missing"]) == (1, "nat", 0)
    value = float(row["mir_nats"])
    assert entry["observed_range"]["nemar-quality:mutualInformationReduction"] == {
        "min": value,
        "max": value,
    }


# ---- the kept copy: the source of nemar-cli's backend fixtures -----------------------------------------


# What differs between two products of the recipe made on different machines or at different releases,
# and is masked in a skeleton: clocks; the digests and sizes of files (the digits of the numbers they
# hold); the release bot's nemar-process version and the source commit it was read from; the interpreter's
# patch release, the thread pools and environment found, and torch's local version tag (``+cpu`` on
# Linux); and the counts and samples ASR, pAMICA and ICLabel derive from floating-point sums (the spans
# ASR repaired, the best iteration, a class count, a histogram bin). Every float is masked too.
CLOCKS = frozenset({"executionDate", "executionDateTime", "started_utc", "finished_utc"})
MACHINE = frozenset(
    {
        "size",
        "python",
        "threadpools",
        "environment",
        "torch",
        "torch_version",
        "n_repaired",
        "spans",
        "nBurstSpans",
        "best_iter",
    }
)
RELEASE = (("process", "version"), ("process", "commit"))
DIGEST = re.compile(r"(?:sha256:)?[0-9a-f]{64}")
# Zapline-plus's stored factors (``_filters.json``, ``lineNoise.zapline``): float64 bytes as base64, whose
# last bits are the machine's like any float's, so only their decoded length is compared
FACTORS = frozenset({"unmixing", "mixing"})


def skeleton(value, path=()):
    """A JSON value with what ``MACHINE``, ``CLOCKS``, ``RELEASE`` and ``DIGEST`` name masked, every
    float replaced by its type and each of Zapline-plus's base64 factors (``FACTORS``) by its count of
    float64 values: the keys, the texts, the integers and the shape of every list kept."""
    key = path[-1] if path else None
    if key in CLOCKS:
        return "<clock>"
    if key in MACHINE or path[-2:] in RELEASE:
        return "<machine>"
    if key == "counts" and isinstance(value, list):
        return "<counts>"
    if key in FACTORS and isinstance(value, str):
        return "<float64 x {}>".format(len(base64.b64decode(value, validate=True)) // 8)
    if isinstance(value, float):
        return "<float>"
    if isinstance(value, str):
        return "<sha256>" if DIGEST.fullmatch(value) else value
    if isinstance(value, list):
        return [skeleton(item, (*path, "[]")) for item in value]
    if isinstance(value, dict):
        return {
            ("<sha256>" if DIGEST.fullmatch(name) else name): skeleton(item, (*path, name))
            for name, item in value.items()
        }
    return value


def described(root: Path) -> dict:
    """What a product is apart from the digits its numbers depend on: the skeleton of every JSON file,
    the header of every TSV file, and from the recording's record, as a backend and a renderer read
    them: each view's store inputs (group, profile, content digest), parameters, caption, base and base
    version, each metric's name and unit (the recipe's and the plugins'), and the shape of the dataset
    dataQuality document."""
    files = {}
    for name in product_files(root):
        text = (root / name).read_text(encoding="utf-8")
        files[name] = (
            skeleton(json.loads(text)) if name.endswith(".json") else text.split("\n", 1)[0]
        )
    record = record_of(root)
    nemar = record["extensions"]["nemar"]
    stores = {
        view["key"]: [
            {k: item["store"][k] for k in ("group", "profile", "content_sha256")}
            for item in view.get("inputs", [])
            if "store" in item
        ]
        for view in nemar["views"]
    }
    shown = {
        view["key"]: {
            "parameters": view.get("parameters"),
            "caption": view["caption"],
            "base": (view.get("base"), view.get("base_version")),
        }
        for view in nemar["views"]
    }
    entry = record_entry(root)
    metrics = {name: metric["unit"] for name, metric in entry["metrics"].items()}
    quality = read_json(root / "desc-nemarica_dataquality.json")
    return {
        "files": files,
        "plan_hash": nemar["plan_hash"],
        "plugins": [(p["name"], p["version"], p["tree_sha256"]) for p in nemar["plugins"]],
        "stores": stores,
        "views": shown,
        "views_skipped": nemar.get("views_skipped"),
        "metrics": metrics,
        "data_quality": skeleton(quality),
    }


def test_the_kept_copy_is_this_recipes_product(produced):
    """The copy in tests/fixtures/ica-views/product is a product of the recipe as it is: a fresh run
    has the same files, the same skeleton of every JSON file (floats and what a machine or a release
    changes masked), the same TSV headers, plan and plugins, and the same store inputs, view parameters,
    captions, bases, metric names and units and dataQuality shape. A change to the recipe, its plugins
    or their views fails here until the copy is made again (its README)."""
    kept, fresh = described(SNAPSHOT), described(produced)
    assert sorted(kept["files"]) == sorted(fresh["files"])
    for name in kept["files"]:
        assert kept["files"][name] == fresh["files"][name], name
    assert kept == fresh


def test_the_floor_plan_hash_is_the_kept_copys(produced):
    """The skeleton masks digests; the hash of the floor's part of the plan is compared whole: nemar-ica
    starts from the floor with its own values, so it is the floor's own plan hash for the recording,
    and a move of the floor's version moves it (and nemar-ica's version with it). The kept copy ran its
    floor in the job, and its record says so."""
    kept = record_of(SNAPSHOT)["extensions"]["nemar"]
    fresh = record_of(produced)["extensions"]["nemar"]
    assert fresh["floor_plan_hash"] == kept["floor_plan_hash"]
    assert kept["ica"]["floor"]["source"] == "in_job"
    assert kept["ica"]["floor"]["plan_hash"] == kept["floor_plan_hash"]


@pytest.fixture(scope="module")
def from_stored_floor(tmp_path_factory) -> Path:
    """The same run of nemar-ica, given the decisions file of a nemar-floor run of the same recording
    (``--floor-decisions``), so its floor is replayed from the stored product, not run."""
    require_runtime()
    root = tmp_path_factory.mktemp("ica-from-floor")
    floor_arguments = ["run", "nemar-floor", *ARGUMENTS[2:-8], "--run-id", "floor-e2e"]
    done = run_recipe(root / "floor", arguments=floor_arguments)
    assert done.returncode == 0, done.stderr[-3000:]
    decisions = root / "floor" / "desc-nemarfloor_decisions.json"
    out = root / "product"
    done = run_recipe(out, "--serving-index", str(INDEX), "--floor-decisions", str(decisions))
    assert done.returncode == 0, done.stderr[-3000:]
    return out


def differences(left, right, where: str = "") -> set[str]:
    """The paths at which two JSON values differ (a dict by key, a list of one length by position)."""
    if isinstance(left, dict) and isinstance(right, dict):
        return {
            found
            for key in set(left) | set(right)
            for found in differences(left.get(key), right.get(key), "{}.{}".format(where, key))
        }
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return {
            found
            for index, (a, b) in enumerate(zip(left, right, strict=True))
            for found in differences(a, b, "{}[{}]".format(where, index))
        }
    return set() if left == right else {where}


# The files of the two products that state where the floor came from: the recording's record (its
# lineage), the table (the record's content digest), the dataset record (its summary of the floor) and the
# dataQuality document (the record's digest), and the gate document (the run's floor, which it states
# beside the recordings the data gate ruled out, none here).
LINEAGE_FILES = (
    STEM + "signalJourney.json",
    "desc-nemarica_recordings.tsv",
    "desc-nemarica_signalJourney.json",
    "desc-nemarica_dataquality.json",
    "desc-nemarica_datagate.json",
)


def test_i2_the_product_from_the_stored_floor_is_the_product_of_the_floor_run_here(
    produced, from_stored_floor
):
    """Gate I2 on the CPU, through the command on the whole fixture: every file but the four that state
    where the floor came from is the same bytes; the recording's record differs only in its lineage and
    the clock, the table and the dataQuality document only in the record's digest, and the dataset
    record only in its summary of the floor, the table's digests and the clock."""
    names = product_files(produced)
    assert product_files(from_stored_floor) == names
    differ = [
        name
        for name in names
        if (produced / name).read_bytes() != (from_stored_floor / name).read_bytes()
    ]
    assert sorted(differ) == sorted(LINEAGE_FILES)
    # the dataQuality document: only the record's byte digest
    assert differences(
        read_json(produced / "desc-nemarica_dataquality.json"),
        read_json(from_stored_floor / "desc-nemarica_dataquality.json"),
    ) == {".recipes.nemar-ica.record_sha256"}
    # the table: only the record's content digest
    job_rows, stored_rows = table_rows(produced), table_rows(from_stored_floor)
    assert [
        [k for k in row if row[k] != other[k]]
        for row, other in zip(job_rows, stored_rows, strict=True)
    ] == [["record_content_sha256"]]
    # the dataset record: its summary of the floor, the table's digests and the clock
    found = differences(
        read_json(produced / "desc-nemarica_signalJourney.json"),
        read_json(from_stored_floor / "desc-nemarica_signalJourney.json"),
    )
    assert {d for d in found if not d.startswith(".extensions.nemar.floor.")} == {
        ".extensions.nemar.recordings[0][{}]".format(
            list(job_rows[0]).index("record_content_sha256")
        ),
        ".extensions.nemar.recordings_table.sha256",
        # the gate document states the run's floor
        ".extensions.nemar.dataset_files[0].sha256",
        ".extensions.nemar.dataset_files[0].size",
        ".extensions.nemar.report.started_utc",
        ".extensions.nemar.report.finished_utc",
        ".pipelineInfo.executionDate",
    }
    assert ".extensions.nemar.floor.source" in found
    job, stored = record_of(produced), record_of(from_stored_floor)
    assert job["extensions"]["nemar"]["ica"].pop("floor")["source"] == "in_job"
    lineage = stored["extensions"]["nemar"]["ica"].pop("floor")
    assert lineage["source"] == "stored"
    assert lineage["plan_hash"] == stored["extensions"]["nemar"]["floor_plan_hash"]
    for record in (job, stored):
        record["pipelineInfo"].pop("executionDate")
        record["extensions"]["nemar"]["engine"].pop("threadpools")
        for step in record["processingSteps"]:
            step.pop("executionDateTime")
    assert job == stored
    dataset = read_json(from_stored_floor / "desc-nemarica_signalJourney.json")
    assert dataset["extensions"]["nemar"]["floor"]["source"] == "stored"


def test_the_skeleton_masks_only_what_a_machine_or_a_release_changes():
    """Floats, clocks, digests, sizes and the listed machine and release values are masked; the keys,
    texts, integers and list shapes stay, so any other difference is a difference of the product."""
    value = {
        "rank": 18,
        "final_ll": -2.7,
        "executionDate": "2026-11-25T18:29:40Z",
        "sha256": "a" * 64,
        "plan_hash": "sha256:" + "b" * 64,
        "process": {"version": "0.1.2-dev2", "build": "source"},
        "pamica": {"version": "0.4.0", "torch": "2.12.1"},
        "group": "eeg_200hz",
        "histogram": {"counts": [0, 1], "edges": [0, 10]},
        "spans": [[0, 4]],
        "outputs": [{"size": 12, "shape": [18, 19]}],
    }
    assert skeleton(value) == {
        "rank": 18,
        "final_ll": "<float>",
        "executionDate": "<clock>",
        "sha256": "<sha256>",
        "plan_hash": "<sha256>",
        "process": {"version": "<machine>", "build": "source"},
        "pamica": {"version": "0.4.0", "torch": "<machine>"},
        "group": "eeg_200hz",
        "histogram": {"counts": "<counts>", "edges": [0, 10]},
        "spans": "<machine>",
        "outputs": [{"size": "<machine>", "shape": [18, 19]}],
    }


def test_the_kept_copy_passes_the_checks_a_backend_makes(produced):
    from nemar_process import sj
    from nemar_process.common import contract, dataquality, records, views

    record = record_of(SNAPSHOT)
    validator = sj.validator()
    assert records.problems_of(record, validator) == []  # the schema, references, views, metrics
    dataset = read_json(SNAPSHOT / "desc-nemarica_signalJourney.json")
    assert records.problems_of(dataset, validator) == []
    check_view_files(SNAPSHOT, record)
    entry = record_entry(SNAPSHOT)
    document = {"level": "record", "recipes": {"nemar-ica": entry}}
    schema = contract.bundle_validator("nsc:/extensions/dataQuality.schema.json#/$defs/record")
    assert sorted(error.message for error in schema.iter_errors(document)) == []
    assert views.record_findings("nemar-ica", entry) == []
    assert dataquality.problems(read_json(SNAPSHOT / "desc-nemarica_dataquality.json")) == []
    assert record["extensions"]["nemar"]["ica"]["serving_index"]["sha256"] == (
        hashlib.sha256(INDEX.read_bytes()).hexdigest()
    )
