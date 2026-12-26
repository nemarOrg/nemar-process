"""The recordings the floor's decisions and their replay are tested on, and how a case is run.

Every case is a real recording: the EEG fixture (as published, or with line noise added in memory as
``tests/recipes/test_line_noise.py`` adds it), the smoke set, and EEGLAB sets written by eegprep's own
``pop_saveset`` (``recipe_support.write_set``). Between them they take every branch of the floor: the
RANSAC branch with and without a removal, the no-locations branch, the short, few-channel and
low-rate skips, a flat channel, Zapline-plus cleaning one line frequency, two, and a line with its
harmonics, finding none, and skipped on a recording too short for it.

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
    TEST_LOAD_BOUND,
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


def _harmonics(root: Path, with_line: bool = True) -> Path:
    """Sixteen correlated channels with positions at 500 Hz for 70 s, with a 60 Hz line and its 120 and
    180 Hz harmonics, each with its own spatial pattern (or with no line): the RANSAC branch."""
    names = ["E{}".format(i + 1) for i in range(16)]
    samples = 500 * 70
    data = 10.0 * correlated_channels(np.random.default_rng(61), 16, samples)
    if with_line:
        t = np.arange(samples) / 500.0
        for number, (frequency, amplitude) in enumerate(((60, 20.0), (120, 16.0), (180, 12.0))):
            gains = np.random.default_rng(70 + number).uniform(0.2, 1.5, (16, 1))
            data = data + gains * amplitude * np.sin(2 * np.pi * frequency * t + 0.7 * number)
    located = sphere_positions(names, seed=7)
    return _set_dataset(root, data, labels=names, srate=500.0, locations=located)


def _line_at_128_hz(root: Path) -> Path:
    """Sixteen correlated channels with positions at 128 Hz for 70 s with a 60 Hz line of one gain on
    every channel: at 128 Hz the floor's excess at 60 Hz has no neighborhood under Nyquist, so in a
    dataset whose mains is 60 Hz the line-noise step is skipped (``frequency_not_measurable``)."""
    names = ["E{}".format(i + 1) for i in range(16)]
    samples = 128 * 70
    t = np.arange(samples) / 128.0
    data = 10.0 * correlated_channels(np.random.default_rng(62), 16, samples)
    data = data + 30.0 * np.sin(2 * np.pi * 60.0 * t)
    located = sphere_positions(names, seed=8)
    return _set_dataset(root, data, labels=names, srate=128.0, locations=located)


def _no_line(root: Path) -> Path:
    return _harmonics(root, with_line=False)


def _too_short_for_zapline(root: Path) -> Path:
    """Eight correlated channels at 250 Hz for 6 s with a 50 Hz line: Zapline-plus needs 8 s, so the
    step is skipped (``too_short``) and the line stays."""
    data = correlated_channels(np.random.default_rng(81), 8, 250 * 6)
    t = np.arange(250 * 6) / 250.0
    return _set_dataset(root, data + 2.0 * np.sin(2 * np.pi * 50.0 * t))


def _short_with_line(root: Path) -> Path:
    """Eight correlated channels at 250 Hz for 30 s with a 50 Hz line: too short for the bad-channel
    and window steps, long enough for Zapline-plus (one chunk)."""
    data = correlated_channels(np.random.default_rng(82), 8, 250 * 30)
    t = np.arange(250 * 30) / 250.0
    gains = np.random.default_rng(83).uniform(0.2, 1.5, (8, 1))
    return _set_dataset(root, data + 2.0 * gains * np.sin(2 * np.pi * 50.0 * t))


def _no_bin_at_the_mains(root: Path) -> Path:
    """Eight correlated channels at 250 Hz for 8.1 s with a 60 Hz line: long enough for Zapline-plus,
    but the mains spectrum's grid (0.977 Hz) has no bin within 0.25 Hz of 60 Hz, so the dip band is
    empty and the recording is not assessed (``frequency_not_measurable``, ``no_bin_in_band``)."""
    samples = round(250 * 8.1)
    data = correlated_channels(np.random.default_rng(84), 8, samples)
    t = np.arange(samples) / 250.0
    return _set_dataset(root, data + 2.0 * np.sin(2 * np.pi * 60.0 * t))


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
    # when the step was skipped), whether flatline and the branch removed a channel, the line
    # frequency the line-noise step cleaned (to the nearest hertz), the status word it ended with (a
    # skip's reason among them) and the rounds it kept, whether a channel was left not assessed by the
    # branch, whether the window step ran, and the all-channel flat stretches the flatline step flagged
    branch: str | None = None
    flat: bool = False
    removed: bool = False
    lines: tuple[int, ...] = ()
    status: str = "mains_undetermined"
    rounds: int = 0
    not_assessed: bool = False
    windows: bool = True
    stretches: int = 0
    # the dataset's mains the recording is processed with, as a run's survey would hand it (basis
    # ``line``); None is a recording that stands alone: its declared value, which only the fixture has
    mains: int | None = None
    # the detail of the line-noise block (``steps.LINE_NOT_MEASURABLE_DETAILS``), or None
    detail: str | None = None


def _shared_pause(root: Path) -> Path:
    """Eight correlated channels at 250 Hz for 70 s whose last 8 s are constant on every channel, and
    whose fourth channel is also flat for 6 s of its own: one all-channel flat stretch, one channel
    removed by flatline."""
    data = 10.0 * correlated_channels(np.random.default_rng(91), 8, 250 * 70)
    data[:, -2000:] = data[:, [-2001]]
    data[3, 5000:6500] = data[3, 5000]
    return _set_dataset(root, data)


CASES = (
    Case("fixture", branch="ransac", lines=(60,), status="cleaned", rounds=1),
    Case(
        "fixture_flat_ransac",
        change=_flat_fixture,
        branch="ransac",
        flat=True,
        lines=(60,),
        status="cleaned",
        rounds=1,
    ),
    # a line at 50 Hz beside the fixture's own at 60 Hz, its declared mains: only 60 Hz is cleaned
    Case(
        "fixture_line_50",
        change=_line_noise((50.0,)),
        branch="ransac",
        lines=(60,),
        status="cleaned",
        rounds=1,
    ),
    # the same recording in a dataset whose mains is 50 Hz: only 50 Hz is cleaned, and the fixture's
    # own line at 60 Hz stays (RANSAC then removes a channel, as it did before Zapline-plus took it)
    Case(
        "fixture_line_50_mains_50",
        change=_line_noise((50.0,)),
        branch="ransac",
        removed=True,
        lines=(50,),
        status="cleaned",
        rounds=1,
        mains=50,
    ),
    # a second line at 60 Hz on the fixture's own: two rounds are kept and the line still stands
    Case(
        "fixture_line_60",
        change=_line_noise((60.0,)),
        branch="ransac",
        lines=(60,),
        status="reduced",
        rounds=2,
    ),
    # harmonics with spatial patterns of their own, as strong as the fundamental: the one component a
    # round removes is not the fundamental's, the peak at 60 Hz stays, and the round is undone
    Case("line_with_harmonics", _harmonics, branch="ransac", status="not_reduced", mains=60),
    Case("no_line_noise", _no_line, branch="ransac", status="no_line", mains=60),
    # at 128 Hz the excess at 60 Hz has no neighborhood under Nyquist
    Case(
        "line_60_at_128_hz",
        _line_at_128_hz,
        branch="ransac",
        status="frequency_not_measurable",
        mains=60,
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
        status="frequency_not_measurable",
        not_assessed=True,
        mains=50,
    ),
    Case("few_channels", _few, status="no_line", mains=50),
    Case("low_rate_without_locations", _low_rate, status="frequency_not_measurable", mains=60),
    Case("short_smoke", _smoke, flat=True, windows=False),
    Case(
        "short_with_line",
        _short_with_line,
        lines=(50,),
        status="cleaned",
        rounds=1,
        windows=False,
        mains=50,
    ),
    Case(
        "no_bin_at_the_mains",
        _no_bin_at_the_mains,
        status="frequency_not_measurable",
        windows=False,
        mains=60,
        detail="no_bin_in_band",
    ),
    Case(
        "too_short_for_zapline",
        _too_short_for_zapline,
        status="too_short",
        windows=False,
        mains=50,
    ),
    Case("shared_pause", _shared_pause, branch="nolocs", flat=True, stretches=1),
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
        loaded = (
            loaded_fixture()
            if case.make is None
            else io.load(recording, max_channel_samples=TEST_LOAD_BOUND)
        )
        return loaded if case.change is None else case.change(loaded)

    return recording, load


def run(case: Case, root: Path) -> Run:
    from nemar_process.common import determinism
    from nemar_process.nemar_floor import decisions, outputs, replay
    from nemar_process.nemar_floor.mains import Mains
    from nemar_process.nemar_floor.pipeline import process

    recording, load = loader(case, root)
    directory = root / "product"
    with determinism.pinned_threads():
        first = load()
        inputs = first.inputs
        mains = None if case.mains is None else Mains(case.mains, "line")
        reference = process(first, mains)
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


def zarr_floor_document(
    source: Any, loaded: Any, version: str, directory: Path, unit: str | None = None
) -> dict[str, Any]:
    """The decisions of a floor of ``version`` stored for a recording of the serving copy, made by this
    code: the plan is hashed under that version, and ``unit`` is what its files call the amplitudes'
    unit, as floors before 1.0.0-b8 named the store's own."""
    import dataclasses

    from nemar_process.common import determinism
    from nemar_process.nemar_floor import decisions, outputs
    from nemar_process.nemar_floor.pipeline import process

    recording = source.recording(source.index.store(loaded.serving.path))
    inputs = loaded.inputs
    info = dataclasses.replace(outputs.INFO, version=version)
    with determinism.pinned_threads(1):
        result = process(loaded, recipe_version=version)
        product = outputs.write_product(
            recording, make_context(), directory, result, inputs, info=info
        )
    text = decisions.text(decisions.from_product(directory, product.record_path, product.row))
    document = decisions.loads(text.encode("utf-8"))
    if unit is None:
        return document
    metrics = document["metrics"]
    metrics["robustAmplitude"]["unit"] = unit
    metrics["spectrum"]["unit"] = "dB of power spectral density, {}^2/Hz".format(unit)
    return resigned(document)
