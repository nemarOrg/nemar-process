"""The recordings the floor's decisions and their replay are tested on, and how a case is run.

Every case is a real recording: the EEG fixture (as published, or with line noise added in memory as
``tests/recipes/test_line_noise.py`` adds it), the smoke set, and EEGLAB sets written by eegprep's own
``pop_saveset`` (``recipe_support.write_set``). Between them they take every branch of the floor: the
RANSAC branch with and without a removal, the no-locations branch, the short, few-channel and
low-rate skips, a flat channel, one band-stop and two.

A case runs with the floor's own values. The reference is ``process``; its product is written, the
decisions are read from that product and passed through their bytes, and ``replay`` rebuilds the
result from a fresh load.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from recipe_support import (
    DATASET,
    SMOKE_SET,
    correlated_channels,
    loaded_fixture,
    make_context,
    sphere_positions,
    write_set,
)

SET_NAME = "sub-01/eeg/sub-01_task-x_eeg.set"


def _set_dataset(root: Path, data: Any, **options: Any) -> Path:
    write_set(root / SET_NAME, data, **options)
    return root


def _line_noise(frequencies: tuple[float, ...]) -> Callable[[Any], Any]:
    def add(loaded: Any) -> Any:
        t = np.arange(loaded.eeg["pnts"]) / loaded.eeg["srate"]
        for frequency in frequencies:
            loaded.eeg["data"] = loaded.eeg["data"] + 20.0 * np.sin(2 * np.pi * frequency * t)
        return loaded

    return add


def _nolocs(root: Path) -> Path:
    """Eight correlated channels at 250 Hz, the last one sharing nothing: removed by the no-locations
    criterion (``test_steps``' case)."""
    data = correlated_channels(np.random.default_rng(14), 8, 250 * 70)
    data[7] = np.random.default_rng(15).standard_normal(250 * 70)
    return _set_dataset(root, data)


def _flat_nolocs(root: Path) -> Path:
    """Seven correlated channels and one flat one: flatline removes it, the no-locations criterion
    judges the rest."""
    data = correlated_channels(np.random.default_rng(21), 8, 250 * 70)
    data[2] = 3.0
    return _set_dataset(root, data)


def _ransac_located(root: Path) -> Path:
    """Sixteen correlated channels with positions on a sphere at 250 Hz, one with added noise: the
    RANSAC branch on a set, with its noise criterion."""
    names = ["E{}".format(i + 1) for i in range(16)]
    data = correlated_channels(np.random.default_rng(31), 16, 250 * 70)
    data[5] = data[5] + 4.0 * np.random.default_rng(32).standard_normal(250 * 70)
    return _set_dataset(root, data, labels=names, locations=sphere_positions(names, seed=3))


def _flat_fixture(loaded: Any) -> Any:
    """The fixture with its first channel (Fp1) held constant: flatline removes it, RANSAC still
    removes its own."""
    loaded.eeg["data"][0, :] = 5.0
    return loaded


def _flat_nolocs_removal(root: Path) -> Path:
    """Eight correlated channels at 250 Hz, one flat and one sharing nothing: flatline removes the
    first, the no-locations criterion the second."""
    data = correlated_channels(np.random.default_rng(41), 8, 250 * 70)
    data[2] = 3.0
    data[7] = np.random.default_rng(42).standard_normal(250 * 70)
    return _set_dataset(root, data)


def _ransac_low_rate_unlocated(root: Path) -> Path:
    """Sixteen correlated channels at 100 Hz, two without positions: the RANSAC branch at a rate where
    its noise criterion does not apply (``steps.NOISE_CRITERION_SRATE_HZ``), so the two are not
    assessed."""
    names = ["E{}".format(i + 1) for i in range(16)]
    data = correlated_channels(np.random.default_rng(51), 16, 100 * 70)
    data[4] = np.random.default_rng(52).standard_normal(100 * 70)
    located = sphere_positions(names[:14], seed=5)
    return _set_dataset(root, data, labels=names, srate=100.0, locations=located)


def _few(root: Path) -> Path:
    return _set_dataset(root, np.random.default_rng(4).standard_normal((3, 250 * 70)))


def _low_rate(root: Path) -> Path:
    return _set_dataset(root, np.random.default_rng(6).standard_normal((6, 100 * 70)), srate=100.0)


def _smoke(root: Path) -> Path:
    target = root / "sub-01" / "eeg" / "sub-01_task-smoke_eeg.set"
    target.parent.mkdir(parents=True)
    target.write_bytes(SMOKE_SET.read_bytes())
    return root


@dataclass(frozen=True)
class Case:
    """A recording to run: a dataset to make (None is the fixture), and a change made in memory."""

    name: str
    make: Callable[[Path], Path] | None = None
    change: Callable[[Any], Any] | None = None
    # what the floor does on it, held by test_floor_replay_identity.py: the bad-channel branch (None
    # when the step was skipped), whether flatline and the branch removed a channel, the band-stops,
    # whether a channel was left not assessed by the branch, and whether the window step ran
    branch: str | None = None
    flat: bool = False
    removed: bool = False
    band_stops: tuple[int, ...] = ()
    not_assessed: bool = False
    windows: bool = True


CASES = (
    Case("fixture", branch="ransac", removed=True),
    Case("fixture_flat_ransac", change=_flat_fixture, branch="ransac", flat=True, removed=True),
    Case(
        "fixture_line_50",
        change=_line_noise((50.0,)),
        branch="ransac",
        removed=True,
        band_stops=(50,),
    ),
    Case(
        "fixture_line_60",
        change=_line_noise((60.0,)),
        branch="ransac",
        band_stops=(60,),
    ),
    Case(
        "fixture_line_50_60",
        change=_line_noise((50.0, 60.0)),
        branch="ransac",
        band_stops=(50, 60),
    ),
    Case("nolocs_removal", _nolocs, branch="nolocs", removed=True),
    Case("flat_then_nolocs", _flat_nolocs, branch="nolocs", flat=True),
    Case("flat_nolocs_removal", _flat_nolocs_removal, branch="nolocs", flat=True, removed=True),
    Case("ransac_located_set", _ransac_located, branch="ransac", removed=True),
    Case(
        "ransac_low_rate_unlocated",
        _ransac_low_rate_unlocated,
        branch="ransac",
        removed=True,
        not_assessed=True,
    ),
    Case("few_channels", _few),
    Case("low_rate_without_locations", _low_rate),
    Case("short_smoke", _smoke, flat=True, windows=False),
)


@dataclass
class Run:
    """One case: the reference, its product, the decisions, the replay."""

    reference: Any
    recording: Any
    inputs: list[dict[str, Any]]
    directory: Path
    product: Any
    document: dict[str, Any]
    document_bytes: bytes
    replayed: Any
    load: Callable[[], Any]


def loader(case: Case, root: Path) -> tuple[Any, Callable[[], Any]]:
    """The case's recording and a function that loads it afresh (the floor consumes a load)."""
    from nemar_process.common import io

    dataset = DATASET if case.make is None else case.make(root / "dataset")
    (recording,) = io.discover(dataset)

    def load() -> Any:
        loaded = loaded_fixture() if case.make is None else io.load(recording)
        return loaded if case.change is None else case.change(loaded)

    return recording, load


def run(case: Case, root: Path) -> Run:
    from nemar_process.common import determinism
    from nemar_process.nemar_floor import decisions, outputs, replay
    from nemar_process.nemar_floor.pipeline import process

    recording, load = loader(case, root)
    directory = root / "product"
    with determinism.pinned_threads():
        first = load()
        inputs = first.inputs
        reference = process(first)
        product = outputs.write_product(recording, make_context(), directory, reference, inputs)
        document_bytes = decisions.text(
            decisions.from_product(directory, product.record_path, product.row)
        ).encode("utf-8")
        document = decisions.loads(document_bytes)
        replayed = replay.replay(load(), document)
    return Run(
        reference, recording, inputs, directory, product, document, document_bytes, replayed, load
    )


def same_value(left: Any, right: Any, where: str = "") -> list[str]:
    """Where two header values differ: the same type, and for an array the same dtype, shape and
    bytes; a float is compared exactly, NaN equal to NaN. Empty when they are the same."""
    if type(left) is not type(right):
        return ["{}: type {} != {}".format(where, type(left).__name__, type(right).__name__)]
    if isinstance(left, np.ndarray):
        if left.dtype != right.dtype or left.shape != right.shape:
            return ["{}: dtype or shape".format(where)]
        if left.dtype == object:
            return [
                problem
                for index, (a, b) in enumerate(zip(left.ravel(), right.ravel(), strict=True))
                for problem in same_value(a, b, "{}[{}]".format(where, index))
            ]
        return [] if left.tobytes() == right.tobytes() else ["{}: bytes".format(where)]
    if isinstance(left, dict):
        if list(left) != list(right):
            return ["{}: keys".format(where)]
        return [
            problem
            for key in left
            for problem in same_value(left[key], right[key], "{}.{}".format(where, key))
        ]
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return ["{}: length".format(where)]
        return [
            problem
            for index, (a, b) in enumerate(zip(left, right, strict=True))
            for problem in same_value(a, b, "{}[{}]".format(where, index))
        ]
    if isinstance(left, (float, np.floating)):
        both_nan = bool(np.isnan(left)) and bool(np.isnan(right))
        return [] if both_nan or left == right else ["{}: value".format(where)]
    return [] if left == right else ["{}: value".format(where)]


def resigned(document: dict[str, Any]) -> dict[str, Any]:
    """A document whose content was changed, with its file digests made to agree with the change: it
    holds to itself (``decisions.verify``), so only what replay checks against the recording can
    refuse it."""
    import hashlib

    from nemar_process.nemar_floor import decisions

    texts = decisions.rendered(document)
    document["files"] = [
        {
            **entry,
            "size": len(texts[entry["role"]].encode("utf-8")),
            "sha256": hashlib.sha256(texts[entry["role"]].encode("utf-8")).hexdigest(),
        }
        for entry in document["files"]
    ]
    decisions.verify(document)
    return document
