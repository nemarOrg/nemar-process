"""A recording's cleaned EEG as one packed biosig-zarr file, ``.bzx`` (nemar-cli ADR 0176).

The one file of a product that carries samples: ``nemar-floor`` on the Zarr input writes its working
copy after the bad-channel step as ``{recording stem}_desc-nemarfloor_eeg.bzx``, beside the
recording's other files (``nemar_floor/zarr_recipe.py`` decides when; this module writes it).

* **Samples** (decision 3): ``int16``, each channel scaled from its own cleaned range by biosigIO's
  rule, ``scale = (max - min) / 65535`` and ``offset = min + 32768 * scale``, so no finite sample
  clips and the error is at most half a ``scale``; never the serving copy's scale.
* **Time** (decision 4): the source group's rate and every sample, nothing resampled, so
  ``original_rate`` and ``target_rate`` are the serving rate; the source store's ``events`` group is
  copied unchanged, object by object.
* **Store** (decision 5): what the pinned biosigIO writes (``format`` ``biosigio-zarr``,
  ``format_version`` 2), with one channel group ``eeg_<rate>hz`` of modality ``EEG``, each channel's
  label and type as the source store states them and the unit ``uV`` (the floor's working unit);
  level 0 in 4-second chunks inside 300-second shards, blosc with zstd at level 5 and byte shuffle;
  ``n_view_levels`` 0 and an empty ``view`` group; ``recording_metadata`` empty and
  ``subject_info_excluded`` true; the source root's ``power_line_frequency`` and electrode attributes
  copied, the positions for the kept channels only; the root ``nemar`` block the source's with
  ``derived`` true, ``contract_url`` null and the member ``derivation``
  (``nemar.derived-signal.v1``: what the file was made from, and the record that says how). The
  exporter's ``created_utc`` is left out: it is the clock of the run, the one thing that would make two
  runs on the same data write different bytes. No runner fact is written anywhere in the file
  (decision 5, ``runner_facts``): a store whose attributes held one is refused.
* **Packing** (decision 6): ``bzx``, NEMAR's one rule, streamed from the store on disk.
* **Skips** (decisions 1 and 11): a cleaned signal with a non-finite sample (``signal_nonfinite``), or
  whose file would pass one upload's 5,000,000,000 bytes (``signal_too_large``), is not written.

The store is written into a scratch directory beside the file and removed with it; the ``.bzx`` is
written a header and a block at a time and never held whole in memory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from nemar_process.common import bzx, runner_facts, versions
from nemar_process.common.zarr_input import STORE_CONTENT_FORMAT, SignalSource, store_content_header

STEP_ID = "signal"
FUNCTION = "nemar_process.common.signal.write_signal"
DESCRIPTION = (
    "Write the cleaned EEG after the bad-channel step, every sample, as one packed biosig-zarr file"
)
SUFFIX = "eeg"
EXTENSION = "bzx"
ROLE = "signal"
DERIVATION_FORMAT = "nemar.derived-signal.v1"
# One upload is one presigned PUT of at most this many bytes (decision 11).
MAX_BYTES = 5_000_000_000
NONFINITE = "signal_nonfinite"
TOO_LARGE = "signal_too_large"
SKIPS = (NONFINITE, TOO_LARGE)

MODALITY = "EEG"
UNIT = "uV"
WRITER = "biosigio.exporters.zarr.ZarrExporter.export"
WRITER_DISTRIBUTION = "biosigio"
DTYPE = "int16"
CHUNK_SECONDS = 4.0
SHARD_SECONDS = 300.0
COMPRESSION_LEVEL = 5
# What the exporter writes for level 0 with ``COMPRESSION_LEVEL`` (zarr's blosc codec, its shuffle
# for a 2-byte type): tests/recipes/test_signal.py holds the written metadata to it.
CODEC = {"name": "blosc", "cname": "zstd", "clevel": COMPRESSION_LEVEL, "shuffle": "shuffle"}
QUANTIZATION = (
    "per channel, from its own cleaned values: scale = (max - min) / 65535, "
    "offset = min + 32768 * scale (a constant channel: scale 1, offset its value)"
)
# The store root's electrode attributes besides the positions, copied as the source states them.
ELECTRODE_KEYS = (
    "electrode_coordinate_system",
    "electrode_coordinate_units",
    "electrode_positions_source",
    "electrode_positions_file",
    "electrode_coordsystem_file",
)
STORE = "signal.zarr"
EVENTS = "events"


class SignalSkipped(Exception):
    """The signal is not written, and ``reason`` (one of ``SKIPS``) says why; the rest of the product
    is kept."""

    def __init__(self, reason: str) -> None:
        if reason not in SKIPS:
            raise ValueError("{} is not a reason a signal is skipped".format(reason))
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class Written:
    """A signal file as written: its bytes and digest, and the store it holds, named by its content
    (``nemar.store-content.v1``) as a reader of the file computes it."""

    size: int
    sha256: str
    group: str
    content_sha256: str
    n_channels: int
    n_samples: int


def parameters() -> dict[str, Any]:
    """The ``signal`` step's parameters: the writer and its version, the sample type and the
    quantization rule, the codec and the chunking, the view levels, the packing rule's version (the
    digest of the vectors that pin it) and the upload bound. A change to any is a new plan hash."""
    return {
        "writer": WRITER,
        "writer_version": versions.distribution_version(WRITER_DISTRIBUTION),
        "dtype": DTYPE,
        "quantization": QUANTIZATION,
        "codec": dict(CODEC),
        "chunking": {"chunk_s": CHUNK_SECONDS, "shard_s": SHARD_SECONDS},
        "view_levels": 0,
        "packing": {"rule": bzx.RULE, "vectors_sha256": bzx.VECTORS_SHA256},
        "rules": {"max_bytes": MAX_BYTES},
    }


def finite(values: np.ndarray) -> bool:
    """Whether every sample is finite, one channel at a time (no second copy of the recording)."""
    return all(bool(np.isfinite(row).all()) for row in values)


def _export(store: Path, values: np.ndarray, rate: float) -> str:
    """The store biosigIO's exporter writes for ``values`` at ``rate``: one EEG group at the rate
    itself (its cap is the rate, so nothing is resampled), own-range ``int16``, no view level, and no
    subject information. Its channels are named by their row here; the source's labels are written
    over them (``_rewrite``), so a label the source repeats never meets the exporter's table of
    channels by label. The group's name."""
    import pandas as pd
    from biosigio.core.emg import Recording
    from biosigio.exporters.zarr import ZarrExporter

    names = [str(row) for row in range(values.shape[0])]
    recording = Recording()
    # samples by channels, as the exporter reads it: a view of the working copy, not a copy
    recording.signals = pd.DataFrame(values.T, columns=names, copy=False)
    recording.channels = {
        name: {
            "modality": MODALITY,
            "sample_frequency": float(rate),
            "channel_type": MODALITY,
            "physical_dimension": UNIT,
        }
        for name in names
    }
    ZarrExporter.export(
        recording,
        str(store),
        modality_rates={MODALITY: round(rate)},
        dtype=DTYPE,
        max_view_levels=0,
        chunk_seconds=CHUNK_SECONDS,
        shard_seconds=SHARD_SECONDS,
        compressor_level=COMPRESSION_LEVEL,
        exclude_subject_info=True,
    )
    groups = json.loads((store / "zarr.json").read_text(encoding="utf-8"))["attributes"][
        "channel_groups"
    ]
    if len(groups) != 1:
        raise ValueError("the exporter wrote more than one channel group")
    return str(groups[0])


def root_attributes(
    exported: Mapping[str, Any],
    source: SignalSource,
    labels: Sequence[str],
    derivation: Mapping[str, Any],
) -> dict[str, Any]:
    """The store root's attributes: the exporter's, without its clock, with no recording metadata,
    the source root's power-line frequency and electrode attributes (the positions of the kept
    channels only, in the source's order), and the source's ``nemar`` block with ``derived`` true,
    ``contract_url`` null and ``derivation``."""
    attributes = {key: value for key, value in exported.items() if key != "created_utc"}
    attributes["recording_metadata"] = {}
    attributes["subject_info_excluded"] = True
    stated = source.root
    if "power_line_frequency" in stated:
        attributes["power_line_frequency"] = stated["power_line_frequency"]
    positions = stated.get("electrode_positions")
    if isinstance(positions, dict):
        kept = set(labels)
        attributes["electrode_positions"] = {
            label: value for label, value in positions.items() if label in kept
        }
    for key in ELECTRODE_KEYS:
        if key in stated:
            attributes[key] = stated[key]
    nemar = dict(stated["nemar"]) if isinstance(stated.get("nemar"), dict) else {}
    nemar["derived"] = True
    nemar["contract_url"] = None
    nemar["derivation"] = dict(derivation)
    attributes["nemar"] = nemar
    return attributes


def _rewrite(
    store: Path,
    group: str,
    rate: float,
    channels: Sequence[tuple[str, str | None]],
    source: SignalSource,
    derivation: Mapping[str, Any],
) -> None:
    """Write the store's metadata as decision 5 says, through zarr: the root (``root_attributes``),
    the group (the serving rate, and each channel's label and type as the source states them, a row
    with no stated type keeping none, and the unit ``uV``), level 0 (the serving rate), and the
    source's ``events`` group in place of the exporter's empty one, object by object."""
    import zarr

    root = zarr.open_group(store=str(store), mode="r+")
    labels = [label for label, _ in channels]
    root.attrs.put(root_attributes(root.attrs.asdict(), source, labels, derivation))
    node = root[group]
    attributes = node.attrs.asdict()
    entries = []
    for entry, (label, kind) in zip(attributes["channels"], channels, strict=True):
        written = dict(entry)
        written["label"] = label
        if kind is None:
            written.pop("channel_type", None)
        else:
            written["channel_type"] = kind
        written.update({"unit": UNIT, "original_rate": float(rate), "target_rate": float(rate)})
        entries.append(written)
    node.attrs.put(
        {**attributes, "rate": float(rate), "original_rate": float(rate), "channels": entries}
    )
    level = node["0"]
    level.attrs.put({**level.attrs.asdict(), "rate": float(rate), "source_rate_hz": float(rate)})
    if source.events is not None:
        shutil.rmtree(store / EVENTS)
        for name, data in source.events.items():
            problem = bzx.path_problem(name)
            if problem is not None or not name.startswith(EVENTS + "/"):
                raise ValueError("an events object is not a path under events/")
            target = store / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def _attributes(store: Path) -> Iterator[tuple[str, Any]]:
    for document in sorted(store.rglob("zarr.json")):
        yield (
            document.relative_to(store).as_posix(),
            json.loads(document.read_bytes()).get("attributes", {}),
        )


def content_sha256(store: Path, group: str, rate: float, labels: Sequence[str]) -> tuple[str, int]:
    """The ``nemar.store-content.v1`` digest of the store's group as a reader of the file computes it:
    the header of the rate, the shared unit ``uV`` and the labels, then each channel's physical values,
    ``digital * scale + offset`` as two separately rounded float64 operations (eegprep-lean's
    ``to_physical``), little-endian. The digest and the samples."""
    import zarr

    level = zarr.open_group(store=str(store), mode="r")[group]["0"]
    attributes = level.attrs.asdict()
    scale = np.asarray(attributes["scale"], dtype=np.float64)
    offset = np.asarray(attributes["offset"], dtype=np.float64)
    digital = np.asarray(level[:])
    channels, samples = digital.shape
    hasher = hashlib.sha256(
        store_content_header((channels, samples), rate, [UNIT] * channels, list(labels))
    )
    for row in range(channels):
        physical = digital[row].astype(np.float64)
        physical *= scale[row]
        physical += offset[row]
        hasher.update(np.ascontiguousarray(physical, dtype="<f8").tobytes())
    return hasher.hexdigest(), samples


class _Hashing:
    """A binary file that hashes and counts what is written to it."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.hasher = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        self.hasher.update(data)
        self.size += len(data)
        return self.stream.write(data)


def write_signal(
    out: Path,
    data: Any,
    *,
    rate: float,
    channels: Sequence[tuple[str, str | None]],
    source: SignalSource,
    derivation: Mapping[str, Any],
    max_bytes: int = MAX_BYTES,
) -> Written:
    """Write ``data`` (channels by samples, the cleaned values in microvolts at the source group's
    ``rate``) as the ``.bzx`` at ``out``; ``channels`` are the kept rows' labels and types as the
    source store states them, ``source`` what is copied from the store, ``derivation`` the member
    ``nemar.derivation``.

    ``SignalSkipped`` (``signal_nonfinite``) before anything is written when a sample is not finite,
    and (``signal_too_large``) when the packed file would be longer than ``max_bytes``, which is known
    from the store's layout before a byte of the file is written. Nothing is left at ``out`` when the
    write fails.
    """
    values = np.asarray(data)
    if values.ndim != 2 or values.shape[0] != len(channels) or 0 in values.shape:
        raise ValueError("the signal is not its channels by samples")
    if not finite(values):
        raise SignalSkipped(NONFINITE)
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = [label for label, _ in channels]
    try:
        with tempfile.TemporaryDirectory(prefix=".signal-", dir=out.parent) as scratch:
            store = Path(scratch) / STORE
            group = _export(store, values, rate)
            _rewrite(store, group, rate, channels, source, derivation)
            for where, attributes in _attributes(store):
                if runner_facts.holds_fact(attributes):
                    raise ValueError("{} states a runner fact".format(where))
            digest, samples = content_sha256(store, group, rate, labels)
            found = bzx.layout_directory(store)
            if found.layout.length > max_bytes:
                raise SignalSkipped(TOO_LARGE)
            with out.open("wb") as stream:
                written = _Hashing(stream)
                bzx.write_directory(found, written)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return Written(
        size=written.size,
        sha256=written.hasher.hexdigest(),
        group=group,
        content_sha256=digest,
        n_channels=len(channels),
        n_samples=samples,
    )


def quality(written: Written) -> dict[str, Any]:
    """The ``signal`` step's measurements: the file's bytes, and the store it holds, named by its
    content (``nemar.store-content.v1``) so a view or a child recipe can name the signal as an input."""
    return {
        "nChannels": written.n_channels,
        "nSamples": written.n_samples,
        "group": written.group,
        "contentFormat": STORE_CONTENT_FORMAT,
        "contentSha256": written.content_sha256,
        "bytes": written.size,
    }
