"""A product names no machine, and every runner fact it has is in its runner file (card NP2).

From the signals release on (nemar-cli ADR 0176), nemar-floor and nemar-ica write every runner fact
(the GPU's name, the memory caps and limits, the widths chosen from the runner's memory, the device
events' memory readings, every thread count and pin) into one file per job,
``desc-{label}_runner.json`` at the product root, and nowhere else (``common/runner_facts.py``). The
public copy of a product is the product without that file, so no other file may name its digest, and
every plan hash and content digest must hold on that copy.

Which member names state a runner fact is nemar-cli's list (card D6), vendored as
``recipes/nemar_process/common/contract/runner-facts.json``. This module reads the copy itself and
walks the products with its own walker (a port of nemar-cli's ``runnerFactProblems``), so it does not
trust the writer's ``runner_facts.split``.

The products walked: the floor's, written by the command on the fixture dataset; nemar-ica's, the
committed product with every view (``tests/fixtures/ica-views/product``, made again by its end to end
test); and the floor's golden decisions (``tests/recipes/golden``). In every file of each:

* no listed member, and no listed column, outside a private file (``PRIVATE_FILES``);
* no member shaped like a runner fact (``RUNNER_SHAPED``) that the lists do not name and this module
  has not ruled out with a reason (``NOT_RUNNER_FACTS``): a new one fails here until nemar-cli's lists
  name it (or it is ruled out here);
* no host fact: an IPv4 or IPv6 address literal, an absolute path under ``/home/``, ``/Users/``,
  ``/root/``, ``/scratch/`` or ``/expanse/``, a value under a member named ``hostname``, ``host``,
  ``node``, ``user`` or ``username`` (the public Zarr hosts aside), or this machine's own host or user
  name when it is longer than three characters;
* no mention of the runner file's digest, and no object that names the runner file with a size or a
  digest.

The device facts and the engine stamp are held to the same rule where they are made (``device.facts``
on a CPU and a CUDA resolution, ``determinism.engine_info``): every member is one this module
classes as public, and every member of their private counterparts is a listed runner fact.
"""

from __future__ import annotations

import copy
import getpass
import hashlib
import ipaddress
import json
import re
import shutil
import socket
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from recipe_support import DATASET, ROOT
from zarr_support import served  # noqa: F401  the stand-in serving copy, a fixture

LISTS = json.loads(
    (ROOT / "recipes" / "nemar_process" / "common" / "contract" / "runner-facts.json").read_text(
        encoding="utf-8"
    )
)
KEYS = frozenset(LISTS["RUNNER_FACT_KEYS"])
PARENTED = frozenset((entry["parent"], entry["member"]) for entry in LISTS["RUNNER_FACT_PARENTED"])
COLUMNS = frozenset(LISTS["RUNNER_FACT_COLUMNS"])
PRIVATE_FILES = tuple(LISTS["PRIVATE_FILES"])

ICA_PRODUCT = ROOT / "tests" / "fixtures" / "ica-views" / "product"
GOLDEN = ROOT / "tests" / "recipes" / "golden"
ICA_RECORDING = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_eeg.edf"
ICA_RECORD = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarica_signalJourney.json"

# A member name shaped like a runner fact: a device's identity or count, a thread count, memory, a
# width, a host, a user, a process. Listed members are runner facts; any other match must be ruled
# out in NOT_RUNNER_FACTS.
RUNNER_SHAPED = re.compile(
    r"(?:^|_)(?:gpus?|cuda|cpus?|cores?|threads?|threadpools?|memory|mem|ram|swap|rss|allocator|"
    r"width|hostname|host|node|user|username|serial|uuid|machine|pid|reproducible)(?:_|$)"
    r"|_(?:mb|mib|gb|gib|bytes)$|NUM_THREADS$",
    re.IGNORECASE,
)
# Members shaped like a runner fact that are not one, by (parent, name): the parent is the member whose
# value holds it (None at a document's root and in a list item), and "*" is any parent.
NOT_RUNNER_FACTS: dict[tuple[str | None, str], str] = {
    ("parallel", "context_mib"): "a recipe constant (device.CONTEXT_MIB)",
    ("parallel", "r_mib"): "computed from the data and the recipe's constants",
    ("nemar", "gpu_contention_mib"): "a recipe constant (device.CONTENTION_MIB)",
    ("asr", "maxmem_mb"): "ASR's memory budget, a recipe constant (steps.ASR_MAXMEM_MB)",
    ("parameters", "use_gpu"): "a device fact: which kind of device ASR may use (nemar-cli D6)",
    ("devices", "cpu"): "a device fact: the recordings that ran on the CPU (nemar-cli D6)",
    ("devices", "cuda"): "a device fact: the recordings that ran on a GPU (nemar-cli D6)",
    ("*", "torch_cuda"): "the CUDA version torch was built for: a software version",
    ("parameters", "max_bytes"): "the Zarr reader's cap on one read, a recipe constant",
    ("platform", "out_of_memory"): "the public reason a job's grant left recordings unopened",
    ("out_of_memory", "granted_mib"): "the job's disclosed grant for that reason",
    # an accepted disclosure (the lead's ruling on card NP2): a reproducibility statement, true only
    # for pAMICA on the CPU at one thread, so it reveals at most that the pin was one thread
    ("*", "bit_reproducible"): "a reproducibility statement, public by ruling",
    # a signal file's store (nemar-cli ADR 0176): Zarr's own metadata at the root of each zarr.json
    (None, "node_type"): "Zarr's metadata: whether the object is a group or an array",
}
# Who may be named as a host: the public Zarr serving hosts.
PUBLIC_HOSTS = frozenset({"zarr.nemar.org", "zarr-test.nemar.org"})
HOST_MEMBERS = frozenset({"hostname", "host", "node", "user", "username"})
USER_PATH = re.compile(r"(?<![A-Za-z0-9_.~-])/(?:home|Users|root|scratch|expanse)/")
IPV4 = re.compile(r"(?<![0-9.])[0-9]{1,3}(?:\.[0-9]{1,3}){3}(?![0-9.])")
IPV6 = re.compile(r"(?<![0-9A-Za-z:.])[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?![0-9A-Za-z:])")
SHA256 = re.compile(r"[0-9a-f]{64}")
# A GPU's index in a device's text (``cuda:0``): a runner fact (the owner's rule on hardware facts);
# a public file states the device's kind only.
GPU_INDEX = re.compile(r"cuda:[0-9]")
DIGEST_MEMBERS = frozenset(
    {"sha256", "size", "content_sha256", "file_sha256", "file_size", "bytes"}
)

# The device facts and the engine stamp's members, by name, that are public: each kind of device, why,
# whether it fell back, and the versions of the software and the image.
PUBLIC_DEVICE_FACTS = frozenset(
    {
        "device_requested",
        "device",
        "device_reason",
        "fallback",
        "torch_version",
        "torch_cuda",
        "image_flavor",
    }
)
PUBLIC_ENGINE_STAMP = frozenset(
    {
        "package",
        "version",
        "python",
        "numpy",
        "scipy",
        "environment",
        "commonLayer",
        "torch",
        "pamica",
        "onnxruntime",
    }
)
PUBLIC_ENVIRONMENT = frozenset({"PYTHONHASHSEED"})


# ---- the walker: nemar-cli's runnerFactProblems, ported -------------------------------------------


def no_repeated_names(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = [name for name, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError("an object repeats a member name")
    return dict(pairs)


def members(document: Any) -> Iterator[tuple[str, str | None, str, Any]]:
    """Every member of a JSON value, in document order: its JSON Pointer, its parent (the member whose
    value holds it; None at the root and in a list item), its name and its value."""
    stack: list[tuple[Any, str, str | None]] = [(document, "", None)]
    while stack:
        value, pointer, parent = stack.pop()
        found: list[tuple[Any, str, str | None]] = []
        if isinstance(value, dict):
            for name, inner in value.items():
                token = name.replace("~", "~0").replace("/", "~1")
                yield "{}/{}".format(pointer, token), parent, name, inner
                found.append((inner, "{}/{}".format(pointer, token), name))
        elif isinstance(value, list):
            found = [(item, "{}/{}".format(pointer, i), None) for i, item in enumerate(value)]
        stack.extend(reversed(found))


def objects(document: Any) -> Iterator[dict[str, Any]]:
    """Every JSON object of a value, at any depth, list items included."""
    stack = [document]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            yield value
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)


def is_listed(parent: str | None, name: str) -> bool:
    return name in KEYS or (parent, name) in PARENTED


def is_private(location: str) -> bool:
    return any(location.endswith(suffix) for suffix in PRIVATE_FILES)


def read_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"), object_pairs_hook=no_repeated_names)


def product_files(root: Path) -> dict[str, bytes]:
    """Every file of a product tree, by its path relative to the root.

    A signal file (``.bzx``, the floor on the Zarr input; nemar-cli ADR 0176) is binary: what it can
    say of a runner or a host is in the attributes of its store, so it is listed as each ``zarr.json``
    it holds, at ``<file>!/<entry>``, and its chunks, which hold samples and no text, are left out."""
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        location = path.relative_to(root).as_posix()
        if path.suffix == ".bzx":
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if name == "zarr.json" or name.endswith("/zarr.json"):
                        files["{}!/{}".format(location, name)] = archive.read(name)
        else:
            files[location] = path.read_bytes()
    return files


def listed_facts(location: str, data: bytes) -> list[str]:
    """The listed runner facts of a file: each member's pointer, each column's name."""
    if location.endswith(".json"):
        return [
            pointer
            for pointer, parent, name, _ in members(read_json(data))
            if is_listed(parent, name)
        ]
    if location.endswith(".tsv"):
        header = data.decode("utf-8").lstrip("﻿").split("\n", 1)[0].rstrip("\r").split("\t")
        return [column for column in header if column in COLUMNS]
    return []


def unclassified(location: str, data: bytes) -> list[str]:
    """Members (and columns) shaped like a runner fact that are neither listed nor ruled out."""
    found = []
    if location.endswith(".json"):
        for pointer, parent, name, _ in members(read_json(data)):
            if not RUNNER_SHAPED.search(name) or is_listed(parent, name) or name in HOST_MEMBERS:
                continue  # a host member is a host fact's, ruled on by ``host_facts``
            if (parent, name) in NOT_RUNNER_FACTS or ("*", name) in NOT_RUNNER_FACTS:
                continue
            found.append(pointer)
    elif location.endswith(".tsv"):
        header = data.decode("utf-8").split("\n", 1)[0].split("\t")
        found = [c for c in header if RUNNER_SHAPED.search(c) and c not in COLUMNS]
    return found


def is_address(text: str) -> bool:
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return False
    return True


def local_names() -> list[str]:
    """This machine's host name (whole, and before its first dot) and user name, when longer than three
    characters. Matched as a whole token (``host_facts``): on a hosted CI runner the user is ``runner``,
    which a product names only inside longer words (``nemar.runner-facts.v1``)."""
    names = {getpass.getuser()}
    host = socket.gethostname()
    names |= {host, host.split(".", 1)[0]}
    return sorted(name for name in names if len(name) > 3)


def host_facts(location: str, data: bytes) -> list[str]:
    """What a file says of a machine: address literals, user paths, host and user members, and this
    machine's own names."""
    text = data.decode("utf-8")
    found = ["address {}".format(m) for m in IPV4.findall(text) if is_address(m)]
    found += [
        "address {}".format(m)
        for m in IPV6.findall(text)
        if ("::" in m or m.count(":") == 7) and is_address(m)
    ]
    found += ["path {}".format(m.group(0)) for m in USER_PATH.finditer(text)]
    for name in local_names():
        bounded = r"(?<![A-Za-z0-9._-]){}(?![A-Za-z0-9._-])".format(re.escape(name))
        if re.search(bounded, text, re.IGNORECASE):
            found.append("this machine's name")
    if location.endswith(".json"):
        for pointer, _, name, value in members(read_json(data)):
            if name in HOST_MEMBERS and value is not None and value not in PUBLIC_HOSTS:
                found.append("member {}".format(pointer))
    return found


def runner_mentions(files: dict[str, bytes], label: str) -> list[str]:
    """Where a file other than the runner file names its digest, or names it with a size or digest."""
    runner = "desc-{}_runner.json".format(label)
    digest = hashlib.sha256(files[runner]).hexdigest()
    found = []
    for location, data in files.items():
        if is_private(location):
            continue
        text = data.decode("utf-8")
        if digest in text or digest.upper() in text:
            found.append("{} names its digest".format(location))
        if not location.endswith(".json"):
            continue
        for value in objects(read_json(data)):
            names_it = any(isinstance(v, str) and v.endswith(runner) for v in value.values())
            if names_it and DIGEST_MEMBERS & set(value):
                found.append("{} names it with its size or digest".format(location))
    return found


def problems(files: dict[str, bytes], label: str | None) -> dict[str, list[str]]:
    """Everything this module refuses in a product, by file."""
    found: dict[str, list[str]] = {}
    for location, data in files.items():
        here = host_facts(location, data)
        if not is_private(location):
            here += ["runner fact {}".format(p) for p in listed_facts(location, data)]
            here += ["gpu index {}".format(m) for m in GPU_INDEX.findall(data.decode("utf-8"))]
            here += ["unclassified {}".format(p) for p in unclassified(location, data)]
        if here:
            found[location] = here
    if label is not None:
        for line in runner_mentions(files, label):
            found.setdefault("<runner file>", []).append(line)
    return found


# ---- the products --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def floor_product(tmp_path_factory) -> Path:
    """The floor's whole product for the fixture dataset, written by the command."""
    from nemar_process import cli as command

    out = tmp_path_factory.mktemp("runner-facts") / "product"
    code = command.main(["run", "nemar-floor", "--dataset-dir", str(DATASET), "--out", str(out)])
    assert code == 0
    return out


def products(floor_product: Path) -> dict[str, tuple[dict[str, bytes], str | None]]:
    return {
        "nemar-floor": (product_files(floor_product), "nemarfloor"),
        "nemar-ica": (product_files(ICA_PRODUCT), "nemarica"),
        "golden": (product_files(GOLDEN), None),
    }


def test_the_lists_are_nemar_clis_shape():
    assert PRIVATE_FILES == ("_runner.json",)
    assert {"gpu_name", "threads", "threadpools", "OMP_NUM_THREADS"} <= KEYS
    assert ("parallel", "width") in PARENTED


@pytest.mark.parametrize("name", ["nemar-floor", "nemar-ica", "golden"])
def test_no_product_file_holds_a_runner_or_host_fact_or_names_the_runner_file(floor_product, name):
    files, label = products(floor_product)[name]
    assert files
    assert problems(files, label) == {}


@pytest.mark.parametrize("name", ["nemar-floor", "nemar-ica"])
def test_each_product_has_one_runner_file_and_it_holds_runner_facts_only(floor_product, name):
    files, label = products(floor_product)[name]
    private = [location for location in files if is_private(location)]
    assert private == ["desc-{}_runner.json".format(label)]
    document = read_json(files[private[0]])
    assert document["format"] == "nemar.runner-facts.v1"
    assert document["recipe"]["id"] == name
    # with every listed member taken out, what is left is the file's frame, and no value but its
    # format, its recipe and each job's run id
    left = []
    skip: set[str] = set()
    for pointer, parent, member, value in members(document):
        if any(pointer.startswith(s + "/") for s in skip):
            continue
        if is_listed(parent, member):
            skip.add(pointer)
            continue
        if not isinstance(value, (dict, list)):
            left.append(re.sub(r"/[0-9]+/", "/N/", pointer))
    # pAMICA's device with its GPU index (``cuda:0``), whose kind alone the record states, is the one
    # value the runner file holds that is not under a listed member (a run on a GPU only)
    indexed = re.compile(r"/recordings/[^/]+/extensions/nemar/ica/pamica/device")
    left = [pointer for pointer in left if not indexed.fullmatch(pointer)]
    assert sorted(set(left)) == ["/format", "/jobs/N/run_id", "/recipe/id", "/recipe/version"]


def facts_in(document: Any) -> set[str]:
    return {
        re.sub(r"/[0-9]+(?=/|$)", "/N", pointer)
        for pointer, parent, name, _ in members(document)
        if is_listed(parent, name)
    }


ENGINE = "/jobs/N/extensions/nemar/engine"
ENGINE_FACTS = {
    ENGINE + "/threads",
    ENGINE + "/threadpools",
    ENGINE + "/environment/OMP_NUM_THREADS",
    ENGINE + "/environment/OPENBLAS_NUM_THREADS",
    ENGINE + "/environment/MKL_NUM_THREADS",
    ENGINE + "/environment/NUMEXPR_NUM_THREADS",
}


def test_the_floors_runner_file_holds_the_engines_thread_pin_and_pools(floor_product):
    files, _ = products(floor_product)["nemar-floor"]
    document = read_json(files["desc-nemarfloor_runner.json"])
    assert len(document["jobs"]) == 1
    assert document["recordings"] == {}  # the floor states no fact of its own per recording
    # the pools' thread counts sit inside threadpools, which is taken whole
    assert facts_in(document) - {ENGINE + "/threadpools/N/num_threads"} == ENGINE_FACTS
    assert document["jobs"][0]["extensions"]["nemar"]["engine"]["threads"] == 1


def test_nemar_icas_runner_file_holds_the_device_width_and_thread_facts():
    document = read_json((ICA_PRODUCT / "desc-nemarica_runner.json").read_bytes())
    run = "/jobs/N/extensions/nemar/ica_run"
    ica = "/recordings/{}/extensions/nemar/ica".format(ICA_RECORDING.replace("/", "~1"))
    step = "/recordings/{}/processingSteps/ica/parameters".format(ICA_RECORDING.replace("/", "~1"))
    assert facts_in(document) - {ENGINE + "/threadpools/N/num_threads"} == ENGINE_FACTS | {
        run + "/threads",
        run + "/parallel/width",
        run + "/parallel/allocator_limit_mb",
        ica + "/gpu_name",
        ica + "/gpu_memory_cap_mb",
        ica + "/gpu_allocator_limit_mb",
        ica + "/threads",
        ica + "/parallel_width",
        ica + "/pamica/threads",
        ica + "/iclabel/onnxruntime_threads",
        step + "/threads",
    }
    facts = document["recordings"][ICA_RECORDING]
    assert facts["processingSteps"]["ica"]["parameters"] == {"threads": 1}
    assert facts["extensions"]["nemar"]["ica"]["gpu_name"] is None  # the fixture ran on the CPU


# ---- the public copy verifies --------------------------------------------------------------------


def public_copy(product: Path, target: Path) -> Path:
    """The product without its private files, as the public store holds it."""
    shutil.copytree(product, target, ignore=lambda _, names: [n for n in names if is_private(n)])
    assert not any(is_private(p.name) for p in target.rglob("*"))
    return target


def digest_entries(document: Any) -> Iterator[tuple[str, str, int]]:
    """Every object of a JSON value that names a file of the product by its location, size and SHA-256."""
    for value in objects(document):
        if (
            isinstance(value.get("location"), str)
            and isinstance(value.get("sha256"), str)
            and isinstance(value.get("size"), int)
        ):
            yield value["location"], value["sha256"], value["size"]


@pytest.mark.parametrize("name", ["nemar-floor", "nemar-ica"])
def test_every_hash_holds_on_the_public_copy(floor_product, name, tmp_path):
    """On the product without its runner file: every file a record names by location, size and SHA-256
    is those bytes, every record passes its checks (its plan hash among them, ``plans.verify``), each
    recording's record is the content its row names, and the floor's decisions file holds to itself,
    to each recording's document (``decisions.verify``) and to the table."""
    from nemar_process import sj
    from nemar_process.cli import REGISTRY
    from nemar_process.common import naming, plan, records, table
    from nemar_process.nemar_floor import decisions

    source = floor_product if name == "nemar-floor" else ICA_PRODUCT
    root = public_copy(source, tmp_path / "public")
    label = name.replace("-", "")
    validator = sj.validator()
    checked = 0
    for path in sorted(root.rglob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        for location, sha256, size in digest_entries(document):
            data = (root / location).read_bytes()
            assert (len(data), hashlib.sha256(data).hexdigest()) == (size, sha256), location
            checked += 1
        if path.name.endswith("_signalJourney.json"):
            assert records.check(document, validator) == [], path.name
    assert checked > 10
    rows = table.read_rows(
        root / naming.dataset_path(label, "recordings", "tsv"), REGISTRY[name].columns
    )
    succeeded = [row for row in rows if row["status"] == "succeeded"]
    assert succeeded
    for row in succeeded:
        location = naming.product_path(row["path"], label, "signalJourney", "json")
        record = json.loads((root / location).read_text(encoding="utf-8"))
        assert plan.verify(record) == []
        assert records.content_sha256(record) == row["record_content_sha256"]
    if name == "nemar-floor":
        found = decisions.read_product(root)
        assert len(found["recordings"]) == len(rows)
        for document in found["recordings"]:
            decisions.verify(document)


# ---- where the facts are made ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requested", "ran", "reason"),
    [("cpu", "cpu", "requested"), ("auto", "cuda", "gpu_idle"), ("cuda", "cuda", "requested")],
)
def test_the_device_facts_are_public_and_the_runner_facts_are_listed(requested, ran, reason):
    from nemar_process.common import device

    resolution = device.Resolution(requested, ran, reason)
    public = device.facts(resolution)
    assert set(public) <= PUBLIC_DEVICE_FACTS, (
        "classify the new member: public here, or a runner fact in nemar-cli's lists"
    )
    assert not [n for _, p, n, _ in members(public) if is_listed(p, n)]
    private = device.runner_facts(
        resolution, threads=2, gpu_memory_cap_mb=4096, gpu_allocator_limit_mb=4000
    )
    assert set(private)
    assert all(is_listed(None, name) for name in private)


def test_the_engine_stamp_is_public_and_the_thread_facts_are_listed():
    from nemar_process.common import determinism

    with determinism.pinned_threads(2):
        stamp = determinism.engine_info({"ica_engine": "pamica-torch"})
        threads = determinism.thread_facts(2)
    assert set(stamp) - {"ica_engine"} <= PUBLIC_ENGINE_STAMP
    assert set(stamp["environment"]) == PUBLIC_ENVIRONMENT
    assert not [n for _, p, n, _ in members(stamp) if is_listed(p, n)]
    assert set(threads) == {"threads", "threadpools", "environment"}
    assert threads["threads"] == 2
    assert all(is_listed(None, name) for name in threads["environment"])
    assert set(threads["environment"].values()) == {"2"}


@pytest.mark.parametrize("extra", [{"threads": 4}, {"gpu": {"gpu_name": "example-gpu"}}])
def test_the_engine_stamp_refuses_a_recipe_field_that_holds_a_runner_fact(extra):
    from nemar_process.common import determinism

    with pytest.raises(ValueError, match="runner fact"):
        determinism.engine_info(extra)


# ---- the checks find what they look for --------------------------------------------------------------


def with_change(files: dict[str, bytes], location: str, change) -> dict[str, bytes]:
    changed = dict(files)
    document = json.loads(files[location].decode("utf-8"))
    change(document)
    changed[location] = json.dumps(document).encode("utf-8")
    return changed


def ica_files() -> dict[str, bytes]:
    return product_files(ICA_PRODUCT)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda r: r["extensions"]["nemar"]["ica"].update(gpu_name="example-gpu"), "runner fact"),
        (lambda r: r["extensions"]["nemar"].update(threads=1), "runner fact"),
        (lambda r: r["extensions"]["nemar"].update(hostname="example-host"), "member"),
        (lambda r: r["extensions"]["nemar"].update(gpu_serial="0x00"), "unclassified"),
        (lambda r: r["extensions"]["nemar"].update(note="ran at 192.0.2.7"), "address"),
        (lambda r: r["extensions"]["nemar"].update(note="fe80::1"), "address"),
        # written in two halves: the repository's hygiene test refuses a home path in a tracked file
        (lambda r: r["extensions"]["nemar"].update(note="/ho" + "me/example/data"), "path"),
        (lambda r: r["extensions"]["nemar"].update(parallel={"width": 2}), "runner fact"),
        (lambda r: r["extensions"]["nemar"]["ica"]["pamica"].update(device="cuda:1"), "gpu index"),
    ],
)
def test_a_planted_fact_is_found(change, expected):
    files = with_change(ica_files(), ICA_RECORD, change)
    found = problems(files, "nemarica")
    assert list(found) == [ICA_RECORD]
    assert any(expected in line for line in found[ICA_RECORD]), found


def test_a_record_that_names_the_runner_files_digest_is_found():
    files = ica_files()
    digest = hashlib.sha256(files["desc-nemarica_runner.json"]).hexdigest()
    entry = {"location": "desc-nemarica_runner.json", "sha256": digest, "size": 1}
    planted = with_change(
        files, ICA_RECORD, lambda r: r["extensions"]["nemar"]["outputs"].append(entry)
    )
    found = problems(planted, "nemarica")["<runner file>"]
    assert any("names its digest" in line for line in found)
    assert any("with its size or digest" in line for line in found)
    # naming its path alone is allowed
    named = with_change(
        files,
        ICA_RECORD,
        lambda r: r["extensions"]["nemar"].update(
            named_file={"location": "desc-nemarica_runner.json"}
        ),
    )
    assert problems(named, "nemarica") == {}


def test_this_machines_name_is_found_but_not_inside_a_longer_word(monkeypatch):
    files = ica_files()
    monkeypatch.setattr(getpass, "getuser", lambda: "example-person")
    planted = with_change(
        files, ICA_RECORD, lambda r: r["extensions"]["nemar"].update(note="by example-person")
    )
    assert "this machine's name" in problems(planted, "nemarica")[ICA_RECORD]
    inside = with_change(
        files, ICA_RECORD, lambda r: r["extensions"]["nemar"].update(note="x.example-person-y")
    )
    assert problems(inside, "nemarica") == {}


def test_a_public_host_and_a_container_path_are_allowed():
    files = with_change(
        ica_files(),
        ICA_RECORD,
        lambda r: r["extensions"]["nemar"].update(
            host="zarr.nemar.org", note="/data/x and /work/y and /opt/z"
        ),
    )
    assert problems(files, "nemarica") == {}


def test_a_listed_column_is_found(monkeypatch):
    monkeypatch.setitem(globals(), "COLUMNS", frozenset({"device"}))
    files = ica_files()
    assert listed_facts("desc-nemarica_recordings.tsv", files["desc-nemarica_recordings.tsv"]) == [
        "device"
    ]


def test_the_writers_split_matches_this_walker():
    """``runner_facts.split`` takes out exactly what this module's walker finds, at the same paths."""
    from nemar_process.common import runner_facts

    document = read_json((ICA_PRODUCT / "desc-nemarica_runner.json").read_bytes())
    planted = copy.deepcopy(read_json((ICA_PRODUCT / ICA_RECORD).read_bytes()))
    planted["extensions"]["nemar"]["ica"].update(
        document["recordings"][ICA_RECORDING]["extensions"]["nemar"]["ica"]
    )
    public, private = runner_facts.split(planted)
    assert facts_in(public) == set()
    assert private == {
        "extensions": {
            "nemar": {"ica": document["recordings"][ICA_RECORDING]["extensions"]["nemar"]["ica"]}
        }
    }


# ---- the floor on the Zarr serving copy, through the stand-in -------------------------------------


@pytest.fixture(scope="module")
def zarr_floor(served, tmp_path_factory) -> Path:  # noqa: F811
    """nemar-floor's product on the stand-in serving copy (``zarr_support``): real Zarr over real
    HTTP, the stand-in replacing only ``fetch_https`` (as ``test_floor_input_zarr.py`` runs it)."""
    import contextlib
    import io as stdlib_io

    import zarr_support as z
    from nemar_process import cli as command
    from nemar_process.common import width, zarr_hosts, zarr_input

    out = tmp_path_factory.mktemp("zarr-runner-facts") / "product"
    stand_in = z.StandIn(served.port)
    served.policy = z.default_policy
    patch = pytest.MonkeyPatch()
    patch.setattr(width, "ROOT", z.job_root(tmp_path_factory.mktemp("runner-grant"), 4096))
    patch.setattr(zarr_input, "fetch_https", stand_in.fetch)
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    arguments = [
        *("--zarr-base", z.ORIGIN, "--dataset-id", z.DATASET, "--dataset-version", z.VERSION),
        *("--source-commit", z.SOURCE_COMMIT, "--image-digest", "sha256:" + "0" * 64),
    ]
    try:
        with contextlib.redirect_stdout(stdlib_io.StringIO()):
            code = command.main(
                [
                    "run",
                    "nemar-floor",
                    "--input",
                    "zarr",
                    "--floor-parallel",
                    "1",
                    "--out",
                    str(out),
                    *arguments,
                ]
            )
    finally:
        patch.undo()
    assert code == 0
    return out


def test_the_floor_on_the_serving_copy_names_no_machine_but_the_public_hosts(zarr_floor):
    """Every file of the floor's product on the serving copy: no runner fact outside the runner file
    and no host fact, and every host it names is a public Zarr host (``zarr_hosts.ALLOWED_HOSTS``) or a
    software's public page (``SOFTWARE_HOSTS``)."""
    from nemar_process.common import zarr_hosts

    files = product_files(zarr_floor)
    assert any(name.endswith("_inputstores.json") for name in files)
    # the signal files' store attributes are held to the same rule
    assert any(name.endswith("_eeg.bzx!/zarr.json") for name in files)
    assert problems(files, "nemarfloor") == {}
    unopened = read_json(files["desc-nemarfloor_signalJourney.json"])["extensions"]["nemar"][
        "mains"
    ]["unopened"]
    assert unopened["platform"] == {
        "out_of_memory": {"channel_samples": [3_000_000_000], "granted_mib": 4096}
    }
    assert "out_of_memory" not in unopened
    assert unopened["read_failed"] == 1
    # every host the product names: the values under a member whose name says host
    # (``hosts_contacted``, ``store_hosts``) and the host of every URL in any text it holds
    hosts: set[str] = set()
    for location, data in files.items():
        if not location.endswith(".json"):
            continue
        document = read_json(data)
        for _, _, name, value in members(document):
            if "host" in name.lower():
                hosts |= set(texts_in(value))
        hosts |= {m.group(1) for t in texts_in(document) for m in URL_HOST.finditer(t)}
    assert zarr_hosts.ZARR_HOSTS & hosts, "the product names the serving host it read from"
    allowed = zarr_hosts.ALLOWED_HOSTS | SOFTWARE_HOSTS
    assert hosts <= allowed, hosts - allowed


# The public pages of the software a record names (each step's ``software.url``): eegprep's repository.
SOFTWARE_HOSTS = frozenset({"github.com"})


URL_HOST = re.compile(r"[a-z][a-z0-9+.-]*://([^/:?#\s]+)")


def texts_in(value: Any) -> list[str]:
    """Every text a JSON value holds, at any depth (an object's member names aside)."""
    if isinstance(value, dict):
        return [t for item in value.values() for t in texts_in(item)]
    if isinstance(value, list):
        return [t for item in value for t in texts_in(item)]
    return [value] if isinstance(value, str) else []
