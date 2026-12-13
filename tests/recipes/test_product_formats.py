"""A recipe annotates: nothing that carries samples is ever written, with one exception (docs/recipes.md).

Every file of a real product is TSV or JSON, the only two formats the recipes' writers produce
(``common/files.py``); a recording's samples, in any of the formats that hold them (EDF, BDF, SET,
FIF, a NumPy array, a Zarr chunk), would be any other file. The one exception is the floor's cleaned
EEG on the Zarr input, one packed biosig-zarr file per recording named
``<recording stem>_desc-<x>nemarfloor_eeg.bzx`` (``FLOOR_SIGNAL``; nemar-cli ADR 0176): it is allowed in
the floor's product and nowhere else, and no other file of the floor's product may carry samples. The
products listed are the floor's, run through the command on the fixture dataset (the archive input,
which writes no signal) and on the Zarr stand-in, and nemar-ica's, the committed product with every
view (``tests/fixtures/ica-views/product``).
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
from pathlib import Path

import pytest
import zarr_support as z
from recipe_support import DATASET, ROOT
from zarr_support import served  # noqa: F401  fixture

ICA_PRODUCT = ROOT / "tests" / "fixtures" / "ica-views" / "product"
ALLOWED_SUFFIXES = (".tsv", ".json")
# The floor's signal file and nothing else (nemar-cli ADR 0176): the recording's stem, its desc entity
# carrying the floor's label (``naming.product_stem``), and the suffix and extension of the signal.
FLOOR_SIGNAL = re.compile(r"[^/]+_desc-[^_/]*nemarfloor_eeg\.bzx")


def not_tsv_or_json(product: Path, allowed: re.Pattern[str] | None = None) -> list[str]:
    """Every path under ``product`` that is not a regular TSV or JSON file, nor a regular file whose
    name ``allowed`` matches whole, sorted and relative.

    A symbolic link is listed whatever its name: it could point at samples outside the tree.
    """
    found = []
    for path in sorted(product.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        if (
            path.is_symlink()
            or not path.is_file()
            or (
                path.suffix not in ALLOWED_SUFFIXES
                and not (allowed is not None and allowed.fullmatch(path.name))
            )
        ):
            found.append(path.relative_to(product).as_posix())
    return found


@pytest.fixture(scope="module")
def floor_out(tmp_path_factory):
    """The floor's whole product for the fixture dataset, written by the command."""
    from nemar_process import cli as command

    out = tmp_path_factory.mktemp("formats") / "product"
    code = command.main(["run", "nemar-floor", "--dataset-dir", str(DATASET), "--out", str(out)])
    assert code == 0
    return out


@pytest.fixture(scope="module")
def floor_zarr_out(served, tmp_path_factory):  # noqa: F811
    """The floor's whole product on the Zarr stand-in (``tests/zarr_support``), written by the command."""
    from nemar_process import cli as command
    from nemar_process.common import zarr_hosts, zarr_input

    out = tmp_path_factory.mktemp("formats") / "zarr"
    patch = pytest.MonkeyPatch()
    patch.setattr(zarr_input, "fetch_https", z.StandIn(served.port).fetch)
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    arguments = ["--zarr-base", z.ORIGIN, "--dataset-id", z.DATASET, "--dataset-version", z.VERSION]
    arguments += ["--source-commit", z.SOURCE_COMMIT]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code = command.main(
                ["run", "nemar-floor", "--input", "zarr", "--out", str(out), *arguments]
            )
    finally:
        patch.undo()
    assert code == 0
    return out


def test_the_floors_product_is_only_tsv_and_json(floor_out):
    assert any(floor_out.rglob("*_signalJourney.json"))
    assert not_tsv_or_json(floor_out) == []
    assert not_tsv_or_json(floor_out, FLOOR_SIGNAL) == []


def test_the_floors_zarr_product_is_tsv_json_and_one_signal_per_recording(floor_zarr_out):
    signals = sorted(path.name for path in floor_zarr_out.rglob("*.bzx"))
    records = sorted(floor_zarr_out.rglob("sub-*_signalJourney.json"))
    assert signals
    assert len(signals) == len(records)
    assert not_tsv_or_json(floor_zarr_out, FLOOR_SIGNAL) == []
    # without the allowance, the signal files are exactly what carries samples
    assert sorted(Path(name).name for name in not_tsv_or_json(floor_zarr_out)) == signals


@pytest.mark.parametrize(
    "intruder",
    [
        "sub-01/eeg/sub-01_task-rest_desc-nemarfloor_eeg.zarr",
        "sub-01/eeg/sub-01_task-rest_desc-nemarfloor_ica.bzx",
        "sub-01/eeg/sub-01_task-rest_desc-nemarica_eeg.bzx",
        "sub-01/eeg/sub-01_task-rest_desc-nemarfloor_eeg.bzx.gz",
        "sub-01/eeg/sub-01_task-rest_eeg.bzx",
        "desc-nemarfloor_eeg.npy",
    ],
)
def test_nothing_else_that_carries_samples_is_allowed_in_the_floors_product(
    floor_zarr_out, tmp_path, intruder
):
    copy = tmp_path / "product"
    shutil.copytree(floor_zarr_out, copy)
    (copy / intruder).parent.mkdir(parents=True, exist_ok=True)
    (copy / intruder).write_bytes(b"\x00\x01")
    assert not_tsv_or_json(copy, FLOOR_SIGNAL) == [intruder]


def test_a_floor_signal_name_in_another_recipes_product_is_found(tmp_path):
    copy = tmp_path / "product"
    shutil.copytree(ICA_PRODUCT, copy)
    intruder = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarfloor_eeg.bzx"
    (copy / intruder).write_bytes(b"\x00\x01")
    # nemar-ica's product is held with no allowance
    assert not_tsv_or_json(copy) == [intruder]


def test_nemar_icas_product_is_only_tsv_and_json():
    assert any(ICA_PRODUCT.rglob("*_mixing.tsv"))
    assert not_tsv_or_json(ICA_PRODUCT) == []


@pytest.mark.parametrize(
    "intruder",
    [
        "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarica_data.npy",
        "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_eeg.edf",
        "desc-nemarica_recordings.tsv.gz",
    ],
)
def test_a_file_that_is_not_tsv_or_json_is_found(tmp_path, intruder):
    copy = tmp_path / "product"
    shutil.copytree(ICA_PRODUCT, copy)
    (copy / intruder).write_bytes(b"\x00\x01")
    assert not_tsv_or_json(copy) == [intruder]


def test_a_symbolic_link_is_found_even_with_a_tsv_name(tmp_path):
    copy = tmp_path / "product"
    shutil.copytree(ICA_PRODUCT, copy)
    target = tmp_path / "samples.edf"
    target.write_bytes(b"\x00")
    (copy / "desc-nemarica_link.tsv").symlink_to(target)
    assert not_tsv_or_json(copy) == ["desc-nemarica_link.tsv"]
