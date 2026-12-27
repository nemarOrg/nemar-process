"""Finding recordings in a dataset directory and loading each one, float64 throughout.

Discovery reads names, never files: a recording is a file ``sub-*/[ses-*/]eeg/*_eeg.<ext>`` at the
top of the dataset directory. ``.edf``, ``.bdf``, ``.vhdr`` and ``.set`` are loaded by eegprep; any
other extension is discovered and marked unsupported, so the caller can say it was skipped and never
convert it with another engine. Other datatypes (``meg``, ``ieeg``, ...) are counted, not discovered.

Loading dispatches by format: ``.set`` goes to ``pop_loadset`` and the rest to ``pop_load_frombids``
(which reads ``channels.tsv``, ``electrodes.tsv`` and the sidecar, and needs ``dataset_description.json``
at the root). Then the working state is made safe for eegprep's cleaning steps (an ``etc`` that is a
dict, no stale cleaning state, float64, finite samples).
"""

from __future__ import annotations

import math
import posixpath
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from eegprep import pop_load_frombids, pop_loadset

from nemar_process.common import files, headers, naming, qc
from nemar_process.common.errors import (
    FILE_NOT_FOUND,
    LOAD_FAILED,
    NON_FINITE_SAMPLES,
    OUT_OF_MEMORY,
    UNSUPPORTED_FORMAT,
    RecordingError,
    RecordingSkipped,
)
from nemar_process.common.params import jsonable, signature_defaults

if TYPE_CHECKING:
    from nemar_process.common.zarr_input import ServingStore, SignalSource

SUPPORTED = (".edf", ".bdf", ".vhdr", ".set")
# The loader's peak, pinned to eegprep-lean's admission rule for a Zarr recording.
PEAK_BYTES_PER_CHANNEL_SAMPLE = 24
COMPANION_EXTENSIONS = (".eeg", ".vmrk", ".fdt", ".json", ".tsv")
# The files beside a recording that carry part of its data and are read through it. eegprep opens a
# BrainVision header's ``.dat`` when its ``.eeg`` is not there, so the ``.dat`` is one of them, and
# the ``.dat`` of a name no header has is a recording of a format nobody reads.
DATA_COMPANIONS = (".eeg", ".vmrk", ".dat", ".fdt")
IGNORED_DATATYPES = ("meg", "ieeg", "emg", "nirs", "motion")
# Cleaning state an earlier run left in a set's `etc`; it would corrupt the mask bookkeeping.
STALE_ETC_KEYS = ("clean_channel_mask", "clean_sample_mask", "clean_drifts_kernel")
# The words for no type, in any letter case: a row that states one is untyped, on either input.
UNTYPED = ("", "N/A", "NAN", "NONE")

DTYPE = np.float64
BIDS_FUNCTION = "eegprep.pop_load_frombids"
SET_FUNCTION = "eegprep.pop_loadset"
# What the call passes, and, through ``jsonable``, what the record says it passed: one table.
BIDS_CALL = {
    "dtype": DTYPE,
    "bidsevent": False,
    "infer_locations": False,
    "return_report": True,
    "verbose": False,
}
BIDS_APPLIED = ("bidsmetadata", "bidschanloc", "eventtype", "numeric_null")
# A set is loaded by its path alone and cast to ``DTYPE`` afterwards (``normalize``).
SET_PASSED = {"dtype": DTYPE.__name__}
SET_APPLIED = ("loadmode", "memmap")
# The sidecars eegprep's report names, and the role each plays in the record.
SIDECAR_KEYS = (
    ("ChanlocsFrom", "channels.tsv"),
    ("ElectrodesFrom", "electrodes.tsv"),
    ("CoordsystemFrom", "coordsystem.json"),
)


@dataclass(frozen=True)
class Recording:
    """One recording found in a dataset directory."""

    root: Path
    path: str
    extension: str
    entities: dict[str, str]
    companions: tuple[str, ...]
    # A recording read over the network from a Zarr serving copy (nemar-floor --input zarr): there is no file
    # under ``root``, ``path`` is the recording's source path in the index, and it is always supported.
    streamed: bool = False

    @property
    def abs_path(self) -> Path:
        return self.root / self.path

    @property
    def supported(self) -> bool:
        return self.streamed or self.extension in SUPPORTED

    @property
    def format(self) -> str:
        return self.extension.lstrip(".")


@dataclass
class Notes:
    """What making the loaded state safe changed, for the record."""

    etc_normalized: bool = False
    keys_dropped: list[str] = field(default_factory=list)


@dataclass
class Loaded:
    """A loaded recording and what the loader reported about it.

    ``serving`` names the store a recording of the Zarr serving copy was read from
    (``zarr_input.ServingStore``); it is None for a dataset directory. ``signal`` is what a signal
    written from that store copies of it (``zarr_input.SignalSource``), when the load was asked for it.
    ``excluded`` maps the row of each channel that its type calls signal and its unit does not to the
    reason (``zarr_input.unit_exclusions``); a dataset directory's recording has none.
    """

    eeg: dict[str, Any]
    function: str
    parameters: dict[str, Any]
    etc_normalized: bool
    etc_keys_dropped: list[str]
    location_source: str
    n_channels_with_locations: int
    power_line_hz_declared: float | int | None
    inputs: list[dict[str, Any]]
    serving: ServingStore | None = None
    signal: SignalSource | None = None
    excluded: dict[int, str] = field(default_factory=dict)

    def take(self) -> dict[str, Any]:
        """Hand the dataset to the caller and keep nothing: a long recording is gigabytes per copy.

        ``eeg`` is an empty dict afterwards, which is how a consumed recording is recognized.
        """
        eeg, self.eeg = self.eeg, {}
        return eeg


# ---- discovery --------------------------------------------------------------------------------


def _subjects(root: Path) -> Iterator[Path]:
    """The subject directories at the top of the dataset, in name order."""
    for subject in sorted(root.iterdir()):
        if subject.name.startswith("sub-") and subject.is_dir():
            yield subject


def _bases(root: Path) -> Iterator[Path]:
    """The directories that can hold a datatype directory: each subject's, then its sessions'."""
    for subject in _subjects(root):
        yield subject
        yield from (
            d for d in sorted(subject.iterdir()) if d.name.startswith("ses-") and d.is_dir()
        )


def discover(dataset_dir: Path) -> list[Recording]:
    """Every EEG recording of the dataset, sorted by path, supported or not.

    A link counts when it points at nothing: the recording then fails to load and has its row,
    where ``is_file`` alone would have dropped it without a word.
    """
    root = Path(dataset_dir)
    found = []
    for base in _bases(root):
        directory = base / "eeg"
        if not directory.is_dir():
            continue
        entries = sorted(directory.iterdir())
        # eegprep finds a BrainVision data file in another case, so a companion is found like that
        by_name: dict[str, list[Path]] = {}
        for entry in entries:
            by_name.setdefault(entry.name.casefold(), []).append(entry)
        for entry in entries:
            match = naming.match_recording(entry.name)
            if match is None or not (entry.is_file() or entry.is_symlink()):
                continue
            extension = "." + match.group("extension").lower()
            stem = match.group("stem") + "_eeg"
            if extension in COMPANION_EXTENSIONS or (
                extension == ".dat" and (stem + ".vhdr").casefold() in by_name
            ):
                continue
            relative = entry.relative_to(root).as_posix()
            companions = tuple(
                sorted(
                    sibling.relative_to(root).as_posix()
                    for suffix in DATA_COMPANIONS
                    for sibling in by_name.get((stem + suffix).casefold(), ())
                    if sibling.is_file()
                )
            )
            found.append(
                Recording(root, relative, extension, naming.entity_labels(relative), companions)
            )
    return sorted(found, key=lambda recording: recording.path)


def owned_subjects(
    dataset_dir: Path, discovered: Sequence[Recording], chosen: Collection[Recording]
) -> set[str]:
    """The subjects whose other datatypes a run that processes ``chosen`` counts.

    The subjects whose first recording (in path order) is among ``chosen``; and, when ``chosen`` has
    the first recording of the whole dataset, every subject that has no EEG recording, because no
    run has such a subject's first recording and it would be counted by none. A run that processes
    part of a dataset counts the other datatypes of these subjects and of no others, so runs that
    split a dataset between them count each file once, whichever way they split a subject's
    recordings.
    """
    ordered = sorted(discovered, key=lambda found: found.path)
    first: dict[str, Recording] = {}
    for recording in ordered:
        first.setdefault(recording.path.split("/", 1)[0], recording)
    owned = {subject for subject, recording in first.items() if recording in chosen}
    if ordered and ordered[0] in chosen:
        owned |= {subject.name for subject in _subjects(Path(dataset_dir))} - first.keys()
    return owned


def ignored_datatypes(dataset_dir: Path, subjects: Collection[str] | None = None) -> dict[str, int]:
    """For each other recording datatype, how many of its recordings the dataset holds.

    A file or a directory (a ``.ds`` folder) named ``*_<datatype>.<ext>``, sidecars excepted, so a
    reader can see that the recipe left them alone. ``subjects`` limits the count to these subject
    directories (``None`` counts them all).
    """
    root = Path(dataset_dir)
    counts: dict[str, int] = {}
    for base in _bases(root):
        if subjects is not None and base.relative_to(root).parts[0] not in subjects:
            continue
        for datatype in IGNORED_DATATYPES:
            directory = base / datatype
            if not directory.is_dir():
                continue
            for entry in directory.iterdir():
                stem, _, extension = entry.name.partition(".")
                if stem.endswith("_" + datatype) and extension not in ("json", "tsv"):
                    counts[datatype] = counts.get(datatype, 0) + 1
    return dict(sorted(counts.items()))


def select(
    dataset_dir: Path, requested: list[str], discovered: list[Recording]
) -> tuple[list[Recording], list[tuple[str, RecordingError]]]:
    """Match requested paths with the discovered recordings, in path order.

    A path that is not a file of the dataset is ``file_not_found``; a file that is not an EEG
    recording the recipe discovers is skipped as ``unsupported_format``. Repeats are ignored.
    """
    root = Path(dataset_dir)
    index = {recording.path: recording for recording in discovered}
    chosen: dict[str, Recording] = {}
    problems: list[tuple[str, RecordingError]] = []
    seen: set[str] = set()
    for name in requested:
        if name in seen:
            continue
        seen.add(name)
        normal = posixpath.normpath(name) if name else ""
        outside = (
            not name
            or normal in (".", "")
            or posixpath.isabs(normal)
            or normal == ".."
            or normal.startswith("../")
        )
        if outside or not (root / normal).is_file():
            problems.append((name, RecordingError(FILE_NOT_FOUND)))
        elif normal in index:
            chosen[normal] = index[normal]
        else:
            problems.append((name, RecordingSkipped(UNSUPPORTED_FORMAT)))
    return [chosen[path] for path in sorted(chosen)], problems


# ---- typing and labels ------------------------------------------------------------------------


def channel_labels(eeg: dict[str, Any]) -> list[str]:
    return [str(chanloc.get("labels", "")) for chanloc in eeg["chanlocs"]]


def channel_types(eeg: dict[str, Any]) -> list[str | None]:
    """The type of each channel as the loader delivered it, None when it has none."""
    types = []
    for chanloc in eeg["chanlocs"]:
        value = chanloc.get("type")
        types.append(None if value is None else str(value))
    return types


def untyped(kind: str | None) -> bool:
    """Whether a channel's type states none: absent, blank or one of ``UNTYPED``."""
    return (kind or "").strip().upper() in UNTYPED


def signal_channel_indices(eeg: dict[str, Any]) -> list[int]:
    """Indices of the channels typed EEG, or not typed at all; the case of the type is ignored."""
    indices = []
    for index, kind in enumerate(channel_types(eeg)):
        if untyped(kind) or str(kind).strip().upper() == "EEG":
            indices.append(index)
    return indices


# ---- loading ----------------------------------------------------------------------------------


def normalize(eeg: dict[str, Any]) -> tuple[dict[str, Any], Notes]:
    """Make a loaded dataset safe for eegprep's cleaning steps, and say what was changed.

    An ``etc`` that is not a dict (eegprep reads an empty one back as an array) breaks every cleaning
    step that writes its result into it: sccn/eegprep#533, which the recipe works around here and
    which an upstream fix would make unnecessary.
    """
    notes = Notes()
    data = np.asarray(eeg["data"], dtype=DTYPE)
    if data.ndim != 2 or int(eeg.get("trials") or 1) != 1:
        raise RecordingError(LOAD_FAILED, "load", "epoched_data")
    rate = float(eeg["srate"])
    if not (math.isfinite(rate) and rate > 0):
        raise RecordingError(LOAD_FAILED, "load", "invalid_sampling_rate")
    if data.shape[1] == 0:
        raise RecordingError(LOAD_FAILED, "load", "no_samples")
    if not np.isfinite(data).all():
        raise RecordingError(NON_FINITE_SAMPLES, "load")
    eeg["data"] = data
    if not isinstance(eeg.get("etc"), dict):
        eeg["etc"] = {}
        notes.etc_normalized = True
    for key in STALE_ETC_KEYS:
        if key in eeg["etc"]:
            del eeg["etc"][key]
            notes.keys_dropped.append(key)
    notes.keys_dropped.sort()
    return eeg, notes


def bids_parameters() -> dict[str, Any]:
    """The parameters of the BIDS route: what is passed, then what eegprep applies by default."""
    return {**signature_defaults(pop_load_frombids, BIDS_APPLIED), **jsonable(BIDS_CALL)}


def _read(recording: Recording) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    """The raw load: the dataset, eegprep's report (empty for a set), the function, its parameters."""
    path = str(recording.abs_path)
    if recording.extension == ".set":
        eeg = pop_loadset(path)
        parameters = {**signature_defaults(pop_loadset, SET_APPLIED), **SET_PASSED}
        return eeg, {}, SET_FUNCTION, parameters
    eeg, report = pop_load_frombids(path, **BIDS_CALL)
    return eeg, report, BIDS_FUNCTION, bids_parameters()


def _location_source(report: dict[str, Any], located: int) -> str:
    if int(report.get("NumUpdatedChanlocs") or 0) > 0:
        return "electrodes.tsv"
    if report.get("EEGFileHadLocations") or (not report and located > 0):
        return "embedded"
    return "none"


def _declared_power_line(eeg: dict[str, Any]) -> float | int | None:
    sidecar = eeg["etc"].get("BIDS")
    value = sidecar.get("PowerLineFrequency") if isinstance(sidecar, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if value > 0 else None


def _inputs(recording: Recording, report: dict[str, Any]) -> list[dict[str, Any]]:
    """The recording, its data companions and the sidecars eegprep says it read, with their bytes.

    A file that leads, links followed, outside the dataset is refused: the record would list a file
    that is not the dataset's. Sidecars are known only from eegprep's report, after it read them.
    """
    wanted = [(recording.path, "recording")]
    wanted += [(name, "companion") for name in recording.companions]
    for key, role in SIDECAR_KEYS:
        name = report.get(key)
        if isinstance(name, str) and name:
            wanted.append((name, role))
    items, seen = [], set()
    for name, role in wanted:
        path = recording.root / name
        if name in seen or posixpath.isabs(name) or ".." in name.split("/") or not path.is_file():
            continue
        if not headers.inside(path, recording.root):
            raise RecordingError(LOAD_FAILED, "load", headers.EXTERNAL_REFERENCE)
        seen.add(name)
        size, digest = files.size_and_sha256(path)
        items.append({"path": name, "role": role, "size": size, "sha256": digest})
    return items


def load(recording: Recording, max_channel_samples: int) -> Loaded:
    """Load a supported recording. Failures are ``RecordingError`` with a word and a class name.

    The header is read first (``headers.check``): a recording that names a file other than its own
    companions, or declares or holds more than ``max_channel_samples``, fails before eegprep reads any
    of it, and so does one read through BIDS metadata when a link around it leaves the dataset
    (``headers.bids_links``). Making the loaded state safe (``normalize``) is part of the load: a set that eegprep reads
    back without a sampling rate fails there, and the float64 cast needs a second copy of the samples,
    so running out of memory there is ``out_of_memory`` in this step like anywhere else in it.
    """
    try:
        headers.check(recording.abs_path, max_channel_samples, recording.root)
        if recording.extension != ".set":  # a set is read by pop_loadset, which reads no sidecar
            headers.bids_links(recording.abs_path, recording.root)
        eeg, report, function, parameters = _read(recording)
        located = qc.count_located(eeg["chanlocs"])
        inputs = _inputs(recording, report)
        eeg, notes = normalize(eeg)
    except RecordingError:
        raise
    except MemoryError as error:
        raise RecordingError(OUT_OF_MEMORY, "load", type(error).__name__) from error
    except Exception as error:
        raise RecordingError(LOAD_FAILED, "load", type(error).__name__) from error
    return Loaded(
        eeg=eeg,
        function=function,
        parameters=parameters,
        etc_normalized=notes.etc_normalized,
        etc_keys_dropped=notes.keys_dropped,
        location_source=_location_source(report, located),
        n_channels_with_locations=located,
        power_line_hz_declared=_declared_power_line(eeg),
        inputs=inputs,
    )
