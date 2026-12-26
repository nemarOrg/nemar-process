"""A local stand-in for NEMAR's Zarr hosts, for the ``nemar-floor --input zarr`` tests.

Real Zarr stores written by zarr itself, served over real HTTP that honors ``Range`` (the way
eegprep-lean's own tests serve them), plus an index document in the format of the contract. The
only stand-in is ``StandIn.fetch`` (or ``DocumentFetch.fetch``), which replaces
``zarr_input.fetch_https``, the one function that touches the network: it answers the addresses of
the two external hosts (the Zarr host and the data bucket) from the local server, which redirects
the way the Zarr host does. The recipe's own transport, redirect policy, guards, reader and records
run end to end, and every URL asked for is kept.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import socket
import sys
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlsplit

import pytest
from nemar_process.common.zarr_input import Reply

# NEMAR's two Zarr environments, written out here as in the code under test (``zarr_hosts``), whose own
# test pins that the two tables agree. The unprefixed names are the production pair.
ZARR_HOST = "zarr.nemar.org"
DATA_HOST = "nemar.s3.us-east-2.amazonaws.com"
STAGING_ZARR_HOST = "zarr-test.nemar.org"
STAGING_DATA_HOST = "nemar-dev.s3.us-east-2.amazonaws.com"
PAIRS = {ZARR_HOST: DATA_HOST, STAGING_ZARR_HOST: STAGING_DATA_HOST}
ORIGIN = "https://" + ZARR_HOST
STAGING_ORIGIN = "https://" + STAGING_ZARR_HOST
DATASET = "xx000001"
VERSION = "v1.0.0"
SOURCE_COMMIT = "a" * 40
TAG_COMMIT = "b" * 40
RATE = 250.0
N_CHANNELS = 8
N_SAMPLES = 17_500  # 70 s: past the floor's short-recording rule, so every step runs
LABELS = tuple("E{}".format(i + 1) for i in range(N_CHANNELS))
# eight positions for those labels, in millimeters in a head-based RAS frame (CapTrak: +X right, +Y toward
# the nose, +Z up), spread so that the floor's location guard (rank 3) accepts them
POSITIONS = {
    "E1": (-40.0, 70.0, 40.0),
    "E2": (40.0, 70.0, 40.0),
    "E3": (-60.0, 0.0, 60.0),
    "E4": (60.0, 0.0, 60.0),
    "E5": (-40.0, -70.0, 40.0),
    "E6": (40.0, -70.0, 40.0),
    "E7": (0.0, 40.0, 80.0),
    "E8": (0.0, -40.0, 85.0),
}
EEG_ONE = "sub-01/eeg/sub-01_task-rest_eeg.edf"
EEG_TWO = "sub-02/eeg/sub-02_task-rest_eeg.edf"
EMG = "sub-03/emg/sub-03_task-rest_emg.edf"
HUGE = "sub-04/eeg/sub-04_task-rest_eeg.edf"
MISSING = "sub-05/eeg/sub-05_task-rest_eeg.edf"
EEG_MU = "sub-06/eeg/sub-06_task-rest_eeg.edf"  # microvolts spelled with the Greek mu
BAD_UNIT = "sub-07/eeg/sub-07_task-rest_eeg.edf"  # a unit that is not a voltage
FLAT = "sub-08/eeg/sub-08_task-rest_eeg.edf"  # every channel flat: the floor fails it
NON_FINITE = "sub-09/eeg/sub-09_task-rest_eeg.edf"  # a scale so large that the values overflow
HUGE_CHANNELS = 1000
HUGE_SAMPLES = 3_000_000  # this store has an index entry only and must never be read
LARGE = "sub-10/eeg/sub-10_task-rest_eeg.edf"
LARGE_CHANNELS = 128
LARGE_SAMPLES = 779_250
LARGE_VALUES = LARGE_CHANNELS * LARGE_SAMPLES
TEST_MAX_BYTES = 4 * 1024**3
MICRO_SIGN = "\u00b5V"
GREEK_MU = "\u03bcV"


def zarr_name(path: str) -> str:
    return path.removesuffix(".edf") + ".zarr"


def group_entry(name: str, modality: str, rate: float, channels: int, samples: int) -> dict:
    return {
        "name": name,
        "modality": modality,
        "rate": rate,
        "n_channels": channels,
        "n_samples": samples,
        "n_view_levels": 0,
        "duration_s": samples / rate,
    }


def _signal(seed: int, channels: int = N_CHANNELS, samples: int = N_SAMPLES):
    """Channels that share one source and each add noise of their own, so they correlate."""
    import numpy as np

    rng = np.random.default_rng(seed)
    time = np.arange(samples) / RATE
    shared = 150 * np.sin(2 * np.pi * 10 * time) + np.cumsum(rng.normal(0, 4, samples))
    shared -= np.convolve(shared, np.ones(250) / 250, mode="same")
    counts = np.empty((channels, samples), dtype=np.int16)
    for channel in counts:
        channel[:] = shared + rng.normal(0, 25, samples)
    return counts


def reference_content_sha256(
    seed: int | None,
    unit: str | None,
    scale: float = 0.5,
    labels: tuple[str, ...] | None = LABELS,
) -> str:
    """The content digest of a stand-in store (``seed`` None is the flat one), written out from the
    definition (``nemar.store-content.v1``) and apart from the recipe's own function: the header
    lines, then the physical values as little-endian binary64, channel-major. ``unit`` and
    ``labels`` are what the header carries (None is ``unit`` alone, and a ``label`` alone per
    channel), already decided by the two rules (shared or none, all or none)."""
    import struct

    import numpy as np

    counts = np.zeros((N_CHANNELS, N_SAMPLES), dtype=int) if seed is None else _signal(seed)
    with np.errstate(over="ignore"):
        values = counts.astype(np.int16).astype(np.float64) * scale + 0.0
    lines = [
        "nemar.store-content.v1",
        "shape {} {}".format(N_CHANNELS, N_SAMPLES),
        "rate " + struct.pack(">d", RATE).hex(),
        "unit" if unit is None else "unit " + unit,
        *(["label"] * N_CHANNELS if labels is None else ["label " + label for label in labels]),
        "data float64-le",
    ]
    header = "".join(line + "\n" for line in lines)
    return hashlib.sha256(header.encode() + values.astype("<f8").tobytes(order="C")).hexdigest()


def reference_locations_sha256(
    positions: Mapping[str, tuple[float, ...]] | None = None,
    system: str = "",
    units: str = "",
    labels: tuple[str, ...] = LABELS,
) -> str:
    """The locations digest of a stand-in store's group, written out from the definition
    (``nemar.store-locations.v1``) and apart from the recipe's own function: the header lines, then a
    ``position`` line per channel, with the 16 hexadecimal digits of each coordinate as a big-endian
    binary64 (a zero as positive zero) when the store gives that channel's label a position, else
    ``position`` alone. ``positions`` None is a store with no ``electrode_positions`` attribute: the
    system and the units are then written bare, whatever the store states."""
    import struct

    def hexadecimal(value: float) -> str:
        return struct.pack(">d", 0.0 if value == 0 else float(value)).hex()

    lines = [
        "nemar.store-locations.v1",
        "system " + system if positions is not None and system else "system",
        "units " + units if positions is not None and units else "units",
    ]
    for label in labels:
        point = (positions or {}).get(label)
        lines.append(
            "position " + " ".join(hexadecimal(axis) for axis in point)
            if point is not None
            else "position"
        )
    return hashlib.sha256("".join(line + "\n" for line in lines).encode()).hexdigest()


def write_group(
    root,
    name: str,
    *,
    modality: str,
    unit: str,
    data,
    scale: float | tuple[float, ...] = 0.5,
    labels: tuple[str, ...] | None = None,
    units: tuple[str, ...] | None = None,
    offset: float | tuple[float, ...] = 0.0,
    types: tuple[str | None, ...] | None = None,
) -> None:
    """One channel group in the contract's layout: level 0 as sharded int16, with its dequantization.

    The labels and units are the stand-in's own (``LABELS``, ``unit``) unless a test gives each
    channel's, as a store that states a label or a unit for some channels only would. ``scale`` and
    ``offset`` are one value for every channel or one per channel. ``types`` is each channel's
    ``channel_type`` (None leaves the key out for that channel); the group's modality by default."""
    import numpy as np

    channels, _samples = data.shape
    scales = list(scale) if isinstance(scale, tuple) else [scale] * channels
    offsets = list(offset) if isinstance(offset, tuple) else [offset] * channels
    group = root.create_group(name)
    group.attrs.update(
        {
            "modality": modality,
            "rate": RATE,
            "original_rate": 500.0,
            "n_channels": channels,
            "channels": [
                {
                    "label": labels[i]
                    if labels is not None
                    else (LABELS[i] if channels == N_CHANNELS else "C{}".format(i + 1)),
                    "unit": units[i] if units is not None else unit,
                    **(
                        {"channel_type": modality}
                        if types is None
                        else ({} if types[i] is None else {"channel_type": types[i]})
                    ),
                    "row_index": i,
                    "original_rate": 500.0,
                    "target_rate": RATE,
                    "usable_for_inference": True,
                }
                for i in range(channels)
            ],
        }
    )
    array = group.create_array(
        "0", shape=data.shape, dtype="int16", chunks=(channels, 125), shards=(channels, 2500)
    )
    array[:] = data.astype(np.int16)
    array.attrs.update(
        {
            "physical_formula": "physical = digital * scale + offset",
            "scale": scales,
            "offset": offsets,
            "level": 0,
            "rate": RATE,
            "source_rate_hz": 500.0,
        }
    )


def index_document(
    source_commit: str = SOURCE_COMMIT, zarr_host: str = ZARR_HOST, data_host: str = DATA_HOST
) -> dict:
    """The serving index of the stand-in dataset, in the contract's shape, for one pair of hosts."""
    eeg = group_entry("eeg_250hz", "EEG", RATE, N_CHANNELS, N_SAMPLES)
    stores = [
        {
            "path": EEG_ONE,
            "zarr": zarr_name(EEG_ONE),
            "groups": [eeg],
            "power_line_frequency": 50.0,
        },
        {"path": EEG_TWO, "zarr": zarr_name(EEG_TWO), "groups": [eeg]},
        {"path": EEG_MU, "zarr": zarr_name(EEG_MU), "groups": [eeg]},
        {
            "path": EMG,
            "zarr": zarr_name(EMG),
            "groups": [group_entry("emg_250hz", "EMG", RATE, 2, 500)],
        },
        {
            "path": HUGE,
            "zarr": zarr_name(HUGE),
            "groups": [group_entry("eeg_250hz", "EEG", RATE, HUGE_CHANNELS, HUGE_SAMPLES)],
        },
        {"path": MISSING, "zarr": zarr_name(MISSING), "groups": [eeg]},
        {"path": BAD_UNIT, "zarr": zarr_name(BAD_UNIT), "groups": [eeg]},
        {"path": FLAT, "zarr": zarr_name(FLAT), "groups": [eeg]},
        {"path": NON_FINITE, "zarr": zarr_name(NON_FINITE), "groups": [eeg]},
    ]
    return {
        "format": "nemar-zarr-index",
        "format_version": 3,
        "dataset_id": DATASET,
        "contract_base": "https://{}/{}/zarr/".format(zarr_host, DATASET),
        "data_base": "https://{}/{}/zarr/".format(data_host, DATASET),
        "source_commit": source_commit,
        "engine_version": "3",
        "store_count": len(stores),
        "stores": stores,
    }


def index_bytes(document: dict) -> bytes:
    """Indented, with a trailing newline: a digest is of these bytes, not of a re-serialization."""
    return (json.dumps(document, indent=1) + "\n").encode()


def job_root(root: Path, memory_mib: int, cores: int = 4) -> Path:
    """A real cgroup v2 file tree for a recipe running under a given grant."""
    proc = root / "proc/self"
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "cgroup").write_text("0::/job\n")
    job = root / "sys/fs/cgroup/job"
    job.mkdir(parents=True, exist_ok=True)
    (job / "memory.max").write_text(str(memory_mib * 1024**2))
    (job / "cpu.max").write_text(f"{cores * 100000} 100000")
    return root


def add_large_store(served: Served) -> None:
    """The serving shape of nm000145, with generated, varied int16 data."""
    add_store(served, LARGE, _signal(145, LARGE_CHANNELS, LARGE_SAMPLES))


def default_policy(host: str, path: str) -> tuple[str, str | None]:
    """What NEMAR's hosts do: a Zarr host answers the index itself and redirects every other read
    to the data host of its own pair, which serves it. Another policy may also answer ``("status",
    "<code>")`` (that status, no body) or ``("reset", None)`` (the connection closed unanswered)."""
    if host in PAIRS and not path.endswith("/index.json"):
        return "redirect", "https://{}{}".format(PAIRS[host], path)
    if host in PAIRS or host in PAIRS.values():
        return "serve", None
    return "missing", None


class Handler(BaseHTTPRequestHandler):
    """Files under a root, with ``Range``, answering as the policy says for the host asked for."""

    root: Path
    requested: list[tuple[str, str | None, str | None]]
    hosts: list[str]
    owner: Served

    def do_GET(self) -> None:
        host = self.headers.get("X-Stand-In-Host", "")
        type(self).requested.append(
            (self.path, self.headers.get("Range"), self.headers.get("User-Agent"))
        )
        type(self).hosts.append(host)
        action, location = type(self).owner.policy(host, self.path)
        if action == "reset":  # the connection ends with no answer, as a dropped one does
            self.close_connection = True
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        if action == "status":  # an answer of that status and no body
            self.send_response(int(str(location)))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if action == "redirect":
            self.send_response(302)
            self.send_header("Location", str(location))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        target = self.root / self.path.lstrip("/")
        if action != "serve" or not target.is_file():
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = target.read_bytes()
        spec = (self.headers.get("Range") or "").removeprefix("bytes=")
        status = 200
        if spec:
            status = 206
            if spec.startswith("-"):
                body = body[-int(spec[1:]) :]
            elif spec.endswith("-"):
                body = body[int(spec[:-1]) :]
            else:
                first, _, last = spec.partition("-")
                body = body[int(first) : int(last) + 1]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """Quiet."""


class Server(ThreadingHTTPServer):
    """One thread a request, and a backlog deep enough for zarr's burst of parallel range reads."""

    request_queue_size = 256
    daemon_threads = True


def root_attributes(
    positions: Mapping[str, tuple[float, ...]],
    system: str,
    units: str,
    *,
    source: str | None = None,
    file: str | None = None,
    coordsystem_file: str | None = None,
) -> dict[str, Any]:
    """The attributes of a store's root as NEMAR's converter writes them when the recording's dataset
    has an electrodes file: ``electrode_positions`` (label to ``[x, y, z]``, as the file states them),
    ``electrode_coordinate_system`` and ``electrode_coordinate_units`` (the coordsystem file's, each
    an empty string when there is none), and, when the converter that wrote the store says so, the
    provenance (``electrode_positions_source``, ``electrode_positions_file`` and
    ``electrode_coordsystem_file``). A store given none of this has no root attributes at all, as
    every store of a dataset without an electrodes file has none."""
    attributes: dict[str, Any] = {
        "electrode_positions": {label: list(point) for label, point in positions.items()},
        "electrode_coordinate_system": system,
        "electrode_coordinate_units": units,
    }
    for key, value in (
        ("electrode_positions_source", source),
        ("electrode_positions_file", file),
        ("electrode_coordsystem_file", coordsystem_file),
    ):
        if value is not None:
            attributes[key] = value
    return attributes


def _store(
    base: Path,
    path: str,
    groups: dict[str, tuple[Any, ...]],
    attributes: Mapping[str, Any] | None = None,
) -> None:
    import zarr
    from zarr.storage import LocalStore

    store = zarr.create_group(store=LocalStore(base / zarr_name(path)), overwrite=True)
    if attributes:
        store.attrs.update(dict(attributes))
    for name, (modality, unit, data, *scale) in groups.items():
        write_group(store, name, modality=modality, unit=unit, data=data, scale=(scale or [0.5])[0])


class Served:
    """A running stand-in for NEMAR's Zarr hosts: real stores, the index, the requests seen.

    ``policy(host, path)`` says what each host does with a path (``default_policy``); a test
    assigns another to make a host redirect somewhere else. ``attributes`` maps the path of one of
    the three stores a floor run processes (``EEG_ONE``, ``EEG_TWO``, ``EEG_MU``) to the root
    attributes its store carries (``root_attributes``); a store not named has none.
    """

    def __init__(
        self,
        root: Path,
        source_commit: str = SOURCE_COMMIT,
        zarr_host: str = ZARR_HOST,
        data_host: str = DATA_HOST,
        attributes: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        import numpy as np

        self.root = root
        base = root / DATASET / "zarr"
        base.mkdir(parents=True)
        eeg = "eeg_250hz"
        given = attributes or {}
        _store(base, EEG_ONE, {eeg: ("EEG", "uV", _signal(1))}, given.get(EEG_ONE))
        _store(base, EEG_TWO, {eeg: ("EEG", MICRO_SIGN, _signal(2))}, given.get(EEG_TWO))
        _store(base, EEG_MU, {eeg: ("EEG", GREEK_MU, _signal(3))}, given.get(EEG_MU))
        _store(base, EMG, {"emg_250hz": ("EMG", "uV", np.zeros((2, 500), dtype=int))})
        _store(base, BAD_UNIT, {eeg: ("EEG", "kV", _signal(4))})
        _store(base, FLAT, {eeg: ("EEG", "uV", np.zeros((N_CHANNELS, N_SAMPLES), dtype=int))})
        _store(base, NON_FINITE, {eeg: ("EEG", "uV", _signal(5), 1e308)})
        self.index_bytes = index_bytes(index_document(source_commit, zarr_host, data_host))
        (base / "index.json").write_bytes(self.index_bytes)
        self.index_sha256 = hashlib.sha256(self.index_bytes).hexdigest()
        self.policy = default_policy
        self.requested: list[tuple[str, str | None, str | None]] = []
        self.hosts: list[str] = []
        handler = type(
            "Handler",
            (Handler,),
            {"root": root, "requested": self.requested, "hosts": self.hosts, "owner": self},
        )
        self.server = Server(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_port

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def add_store(
    served: Served,
    path: str,
    data,
    *,
    labels: tuple[str, ...] | None = None,
    unit: str = "uV",
    attributes: Mapping[str, Any] | None = None,
    scale: float | tuple[float, ...] = 0.5,
    offset: float | tuple[float, ...] = 0.0,
    types: tuple[str | None, ...] | None = None,
    units: tuple[str, ...] | None = None,
) -> None:
    """One more EEG store under a running stand-in's root, listed in its index (rewritten, so the
    index's digest changes): one channel group of ``data``'s channels and samples, with the labels given
    (``LABELS`` for eight channels, else ``C1``, ``C2``, ...), the root attributes given
    (``root_attributes``; none by default), level 0's conversion and each channel's type and unit
    (``write_group``; ``unit`` for every channel by default)."""
    import zarr
    from zarr.storage import LocalStore

    base = served.root / DATASET / "zarr"
    root = zarr.create_group(store=LocalStore(base / zarr_name(path)), overwrite=True)
    if attributes:
        root.attrs.update(dict(attributes))
    write_group(
        root,
        "eeg_250hz",
        modality="EEG",
        unit=unit,
        data=data,
        labels=labels,
        scale=scale,
        offset=offset,
        types=types,
        units=units,
    )
    document = json.loads(served.index_bytes)
    channels, samples = data.shape
    group = group_entry("eeg_250hz", "EEG", RATE, channels, samples)
    document["stores"].append({"path": path, "zarr": zarr_name(path), "groups": [group]})
    document["store_count"] = len(document["stores"])
    body = index_bytes(document)
    (base / "index.json").write_bytes(body)
    served.index_bytes = body
    served.index_sha256 = hashlib.sha256(body).hexdigest()


class StandIn:
    """The external hosts as ``fetch_https`` sees them: one GET, no redirect followed, answered by a
    local server that is told which host was meant.

    It replaces ``nemar_process.common.zarr_input.fetch_https``, the one place the recipe touches the
    network, so the transport, its redirect policy, the guards and the records are the recipe's own.
    It keeps every URL asked for, every set of headers sent and the bytes of every 2xx answer.
    """

    def __init__(self, port: int) -> None:
        self.port = port
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []
        self.bytes = 0

    def fetch(self, url: str, headers, timeout: float, limit: int) -> Reply:
        self.urls.append(url)
        self.headers.append(dict(headers))
        parts = urlsplit(url)
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            connection.request(
                "GET",
                parts.path,
                headers={**headers, "X-Stand-In-Host": parts.netloc},
            )
            response = connection.getresponse()
            body = response.read()
            reply = Reply(response.status, {k.lower(): v for k, v in response.getheaders()}, body)
        finally:
            connection.close()
        if 200 <= reply.status < 300:
            self.bytes += len(body)
        return reply


class DocumentFetch:
    """A ``fetch_https`` stand-in that answers from a table of documents (an index and nothing else),
    for the tests that never reach a store. Every URL asked for is kept."""

    def __init__(self, documents: dict[str, bytes]) -> None:
        self.documents = documents
        self.urls: list[str] = []
        self.limits: list[int] = []

    def fetch(self, url: str, headers, timeout: float, limit: int) -> Reply:
        self.urls.append(url)
        self.limits.append(limit)
        if url in self.documents:
            return Reply(200, {}, self.documents[url])
        return Reply(404, {}, b"")


INDEX_URL = "{}/{}/zarr/index.json".format(ORIGIN, DATASET)


class Watch:
    """Every host a run addressed, from the interpreter's audit events, while it is switched on.

    An audit hook cannot be removed, so one is installed for the process and records only while a
    ``Watch`` is open. ``getaddrinfo`` gives the host name asked for, ``socket.connect`` the address
    connected to, and ``http.client.connect`` the host of each HTTP request (redirects included).
    """

    active: ClassVar[list[Watch]] = []

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.addresses: set[str] = set()
        self.hosts: set[str] = set()

    def __enter__(self) -> Watch:
        install()
        Watch.active.append(self)
        return self

    def __exit__(self, *exc) -> None:
        Watch.active.remove(self)


_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    _installed = True

    def hook(event: str, args: tuple) -> None:
        for watch in Watch.active:
            if event == "socket.getaddrinfo":
                watch.names.add(str(args[0]))
            elif event == "socket.connect":
                address = args[1]
                watch.addresses.add(str(address[0]) if isinstance(address, tuple) else str(address))
            elif event == "http.client.connect":
                watch.hosts.add(str(args[1]))

    sys.addaudithook(hook)


# ---- fixtures, imported by the test modules ---------------------------------------------------


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    stand_in = Served(tmp_path_factory.mktemp("served"))
    yield stand_in
    stand_in.close()


@pytest.fixture(scope="module")
def served_staging(tmp_path_factory):
    """The same stand-in dataset under the staging pair: its index names the staging hosts."""
    stand_in = Served(
        tmp_path_factory.mktemp("served_staging"),
        zarr_host=STAGING_ZARR_HOST,
        data_host=STAGING_DATA_HOST,
    )
    yield stand_in
    stand_in.close()


@pytest.fixture
def no_fence(monkeypatch):
    """The socket fence is switched off for a test whose stand-in is a server on the loopback address,
    which the fence refuses by design; the tests of the fence itself leave it on."""
    from nemar_process.common import zarr_hosts

    monkeypatch.setattr(zarr_hosts, "fence", contextlib.nullcontext)


@pytest.fixture
def routing(served, monkeypatch, no_fence):
    """``fetch_https`` answered by the running stand-in: the ``StandIn`` it records into."""
    from nemar_process.common import zarr_input

    served.requested.clear()
    served.hosts.clear()
    served.policy = default_policy
    stand_in = StandIn(served.port)
    monkeypatch.setattr(zarr_input, "fetch_https", stand_in.fetch)
    return stand_in


def input_stores(out: Path, label: str) -> dict:
    """The dataset's per-store lists, from ``desc-<label>_inputstores.json`` beside the record, after
    checking that the record names those bytes (``stores_file``) and that they are the canonical text."""
    from nemar_process.common import determinism

    record = json.loads((out / "desc-{}_signalJourney.json".format(label)).read_text())
    data = (out / "desc-{}_inputstores.json".format(label)).read_bytes()
    named = record["extensions"]["nemar"]["input"]["stores_file"]
    assert named == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    document = json.loads(data)
    assert determinism.jcs(document).encode("utf-8") == data
    return document


def dataset_input(out: Path, label: str) -> dict:
    """The record's input block with the per-store lists of its file beside it: what a reader of the
    product has, in one mapping (``reader_locations`` included)."""
    record = json.loads((out / "desc-{}_signalJourney.json".format(label)).read_text())
    return {**record["extensions"]["nemar"]["input"], **input_stores(out, label)}


def source_input(source) -> dict:
    """The same for a source that has not written a product: its record block and its lists."""
    return {**source.dataset_extras()["input"], **source.stores_document()}
