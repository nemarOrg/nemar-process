"""Test 1: the launch specification is refused when it is not the one the schema describes.

The launcher reads the schema file it ships (``launcher/schema/launch-spec.v3.json``) with its own
small validator, because it may use only the standard library. The validator is held to the
reference implementation (``jsonschema``, a test-only dependency) on a corpus of mutations.
"""

from __future__ import annotations

import copy
import json

import pytest
from harness import JOB_ID, encode_spec, sha256_hex, spec_text, wire_encode
from jsonschema import Draft202012Validator
from nemar_launch import spec as spec_mod
from nemar_launch.codes import DEVICE_REASONS_CPU
from nemar_launch.settings import Device

SCHEMA = spec_mod.load_schema()
ROOT = Draft202012Validator(SCHEMA)


def base(rig=None) -> dict:
    return {
        "job_id": JOB_ID,
        "runtime": "python",
        "entry": "run.py",
        "args": ["--n", "3"],
        "bundle": {"sha256": "a" * 64, "size": 10},
        "datasets": [{"id": "nm000104", "version": "v1.0.2", "include": ["sub-01/**"]}],
        "api_base": "https://api.example.test",
        "image": {
            "uri": "docker://ghcr.io/example/runtime@sha256:" + "b" * 64,
            "digest": "sha256:" + "b" * 64,
            "sif": "b" * 64 + ".sif",
        },
        "env": {"OMP_NUM_THREADS": "4"},
        "resources": {"gpus": 0},
        "limits": {"max_files": 38000, "max_total_bytes": 1073741824},
        "job_token": "t" * 43,
    }


def refused(document, detail: str = "invalid_spec") -> None:
    """``document`` (a mapping, encoded here) or the bytes of an environment VALUE is refused."""
    raw = document if isinstance(document, bytes) else encode_spec(document)
    with pytest.raises(spec_mod.SpecError) as info:
        spec_mod.parse(raw)
    assert info.value.detail == detail


def test_a_valid_specification_parses():
    parsed = spec_mod.parse(encode_spec(base()))
    assert parsed.job_id == JOB_ID
    assert parsed.runtime == "python"
    assert parsed.entry == "run.py"
    assert parsed.command is None
    assert parsed.args == ["--n", "3"]
    assert parsed.bundle == {"sha256": "a" * 64, "size": 10}
    assert parsed.datasets[0]["include"] == ["sub-01/**"]
    assert parsed.gpus == 0
    assert parsed.max_files == 38000
    assert parsed.digest == sha256_hex(spec_text(base()))  # the text, not the encoded value


def test_the_token_is_not_in_the_representation_of_a_parsed_specification():
    parsed = spec_mod.parse(encode_spec(base()))
    assert "t" * 43 not in repr(parsed)
    assert "t" * 43 not in str(parsed)


@pytest.mark.parametrize(
    "where",
    [
        (),
        ("bundle",),
        ("datasets", 0),
        ("image",),
        ("env",),
        ("resources",),
        ("limits",),
    ],
)
def test_an_unknown_key_is_refused_at_every_level(where):
    document = base()
    node = document
    for step in where:
        node = node[step]
    node["surprise"] = "x" if where != ("env",) else "1"
    refused(document)


@pytest.mark.parametrize(
    "key",
    [
        "job_id",
        "runtime",
        "args",
        "datasets",
        "api_base",
        "image",
        "env",
        "resources",
        "limits",
        "job_token",
    ],
)
def test_a_missing_required_key_is_refused(key):
    document = base()
    del document[key]
    refused(document)


def test_the_token_is_required_and_there_is_no_upload_key():
    # The old design had an `upload` key; it no longer exists. `job_token` is what is required.
    document = base()
    document["upload"] = {"url": "https://x.test/"}
    refused(document)
    del document["upload"]
    del document["job_token"]
    refused(document)


@pytest.mark.parametrize("runtime", ["matlab", "Python", "", "docker", None, 1])
def test_an_unsupported_runtime_is_refused_with_its_own_detail(runtime):
    document = base()
    document["runtime"] = runtime
    refused(document, "unsupported_runtime")


def test_matlab_through_the_entry_point_is_a_runtime_error_and_nothing_is_fetched(rig):
    spec = rig.spec(runtime="matlab", entry="run.m", bundle={"sha256": "a" * 64, "size": 1})
    launch = rig.launch(spec)
    assert launch.exit == 13
    assert launch.result["failure_code"] == "runtime_error"
    assert launch.result["detail"] == "unsupported_runtime"
    assert launch.result["entry_exit_code"] is None
    assert rig.server.requests == []


def test_a_specification_over_64_kib_is_refused_before_it_is_parsed():
    # The cap is on the JSON text: 64 KiB of it is 87,382 characters of value. A text of one byte
    # more is a value of one character more, which is refused by its length.
    document = spec_text(base())
    padded = document + b" " * (65536 - len(document))
    assert len(padded) == 65536
    assert spec_mod.parse(wire_encode(padded)).job_id == JOB_ID  # exactly 64 KiB is accepted
    refused(wire_encode(padded + b" "))
    with pytest.raises(spec_mod.SpecError) as info:
        spec_mod.parse(wire_encode(padded + b" "))
    assert info.value.reason == "too_long"


def test_oversize_through_the_entry_point(rig):
    launch = rig.launch(spec_bytes=b"A" * 90000)  # valid base64url characters, too many of them
    assert launch.exit == 13
    assert launch.result["detail"] == "invalid_spec"
    assert rig.server.requests == []


@pytest.mark.parametrize(
    "glob", ["../x", "/abs", "a/../b", "a/..", "..", "a\\b", "ok\x01", "ok\x7f", ""]
)
def test_a_traversal_or_unsafe_include_glob_is_refused(glob):
    document = base()
    document["datasets"][0]["include"] = [glob]
    refused(document)


def test_ordinary_globs_are_accepted():
    document = base()
    document["datasets"][0]["include"] = ["sub-01/**", "*.json", "sub-0[12]/eeg/*.edf", "a..b/c"]
    assert spec_mod.parse(encode_spec(document)).datasets[0]["include"][3] == "a..b/c"


@pytest.mark.parametrize(
    "entry", ["../x", "/abs", "a/../b", "./x", "a//b", "a/", "a\\b", "x/./y", ""]
)
def test_an_unsafe_entry_is_refused(entry):
    document = base()
    document["entry"] = entry
    refused(document)


def test_exactly_one_of_entry_and_command():
    document = base()
    document["command"] = ["python", "x.py"]
    refused(document)
    del document["entry"]
    assert spec_mod.parse(encode_spec(document)).command == ["python", "x.py"]
    del document["command"]
    refused(document)


def test_an_entry_needs_the_bundle_that_holds_it_and_a_command_does_not():
    document = base()
    del document["bundle"]
    refused(document)
    del document["entry"]
    document["command"] = ["tool", "--in", "/data/nm000104"]
    assert spec_mod.parse(encode_spec(document)).bundle is None


def test_duplicate_dataset_ids_are_refused():
    document = base()
    document["datasets"] = [
        {"id": "nm000104", "version": "v1.0.2"},
        {"id": "nm000104", "version": "v1.0.3"},
    ]
    refused(document)


@pytest.mark.parametrize(
    "version",
    ["1.0.2", "v1.0", "V1.0.2", "latest2", "v1.0.2-rc1", "main", "1.0", "v1.0.x", "v1.0.2 "],
)
def test_a_dataset_version_that_is_not_a_data_plane_tag_is_refused(version):
    # The launch specification's version IS the data-plane tag, used verbatim: `latest` or `vN.N.N`.
    document = base()
    document["datasets"][0]["version"] = version
    refused(document)


def test_a_tag_is_at_most_sixty_four_characters():
    document = base()
    document["datasets"][0]["version"] = "v" + "1" * 59 + ".0.0"  # 64
    assert spec_mod.parse(encode_spec(document))
    document["datasets"][0]["version"] = "v" + "1" * 60 + ".0.0"  # 65
    refused(document)


def test_the_image_reference_must_end_with_the_image_digest():
    # NEMAR's encoder refuses a document that breaks this, so a launch specification never does; the
    # launcher records `image.uri` as the image's and runs the file the digest names.
    document = base()
    document["image"]["uri"] = "docker://ghcr.io/example/runtime@sha256:" + "c" * 64
    refused(document)
    document["image"]["uri"] = "docker://ghcr.io/example/runtime@sha256:" + "b" * 64
    assert spec_mod.parse(encode_spec(document))


@pytest.mark.parametrize("version", ["latest", "v1.0.2", "v10.20.30"])
def test_the_data_plane_tags_are_accepted(version):
    document = base()
    document["datasets"][0]["version"] = version
    assert spec_mod.parse(encode_spec(document)).datasets[0]["version"] == version


@pytest.mark.parametrize(
    "sif",
    [
        "runtime.sif",
        "c" * 64 + ".sif",
        "b" * 64 + ".SIF",
        "b" * 64,
        "sub/" + "b" * 64 + ".sif",
        "B" * 64 + ".sif",
    ],
)
def test_the_image_file_must_be_named_by_the_digest(sif):
    # `image.sif` is the basename `<64 hex of image.digest>.sif`, relative to NEMAR_SIF_ROOT.
    document = base()
    document["image"]["sif"] = sif
    refused(document)


@pytest.mark.parametrize(
    "api_base",
    ["http://api.example.test", "http://10.0.0.1/", "http://127.0.0.1.evil.test", "http://[::2]/"],
)
def test_a_plain_http_api_base_off_loopback_is_refused(api_base):
    document = base()
    document["api_base"] = api_base
    refused(document)


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.example.test",
        "http://127.0.0.1:8787",
        "http://localhost",
        "http://[::1]:8787/x",
    ],
)
def test_https_and_loopback_http_api_bases_are_accepted(api_base):
    document = base()
    document["api_base"] = api_base
    assert spec_mod.parse(encode_spec(document)).api_base == api_base


def test_a_port_out_of_range_in_the_api_base_is_refused():
    document = base()
    document["api_base"] = "https://api.example.test:99999"
    refused(document)


def test_the_image_file_named_by_the_digest_is_accepted():
    assert spec_mod.parse(encode_spec(base())).image["sif"] == "b" * 64 + ".sif"


def test_a_version_in_the_bare_form_is_refused_through_the_entry_point(rig):
    spec = rig.spec(command=["true"], datasets=[{"id": "nm000104", "version": "1.0.2"}])
    launch = rig.launch(spec)
    assert launch.exit == 13
    assert launch.result["detail"] == "invalid_spec"
    assert rig.server.requests == []


def test_non_ascii_bytes_are_refused_but_the_escape_is_accepted():
    text = spec_text(dict(base(), args=["caf\u00e9"]))
    assert b"\\u00e9" in text  # the Worker writes the escape, never the character
    assert spec_mod.parse(wire_encode(text)).args == ["caf\u00e9"]
    refused(wire_encode(text.replace(b"\\u00e9", "\u00e9".encode())))  # UTF-8 bytes in the text
    refused(wire_encode(text.replace(b"\\u00e9", b"\xe9")))  # a Latin-1 byte in the text
    # and the same bytes as the raw text, with no encoding at all, are not a value
    refused(text.replace(b"\\u00e9", b"\xe9"))
    # `parse_text` is a door of its own: non-ASCII text is refused there too, not only by the wire
    for bad in (text.replace(b"\\u00e9", "\u00e9".encode()), text.replace(b"\\u00e9", b"\xe9")):
        with pytest.raises(spec_mod.SpecError) as info:
            spec_mod.parse_text(bad)
        assert info.value.detail == "invalid_spec"


def test_a_duplicate_key_is_refused():
    text = spec_text(base())
    duplicated = text[:-1] + b',"job_id":"job_ffffffffffffffffffffffff"}'
    refused(wire_encode(duplicated))


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b"[]",
        b"null",
        b"{",
        b'{"job_id": NaN}',
        b"\x00",
        b'{"a":1} trailing',
        b"[" * 5000,
        b"[" * 30_000,  # RecursionError on every Python from 3.9 to 3.12 (5000 is one only on 3.9)
    ],
)
def test_text_that_is_not_one_json_object_is_refused(text):
    refused(wire_encode(text))  # as an environment value
    with pytest.raises(spec_mod.SpecError):
        spec_mod.parse_text(text)  # and as the text itself


def test_a_float_or_a_boolean_is_not_an_integer():
    for patch in (
        lambda d: d["limits"].update(max_files=100.0),
        lambda d: d["resources"].update(gpus=True),
        lambda d: d["bundle"].update(size=1.5),
    ):
        document = base()
        patch(document)
        refused(document)


# ---- responses are open, requests and documents are closed ---------------------------------------


def defn(name: str) -> dict:
    return spec_mod.schema_def(name)


def test_the_bundle_response_ignores_unknown_keys():
    good = {"url": "https://r2.example.test/b?sig=1", "expires_at": "2026-11-04T12:00:00Z"}
    assert spec_mod.validate(good, defn("bundle_response")) == []
    assert spec_mod.validate(dict(good, later="x"), defn("bundle_response")) == []
    assert spec_mod.validate({"url": good["url"]}, defn("bundle_response")) != []
    assert spec_mod.validate(dict(good, url="ftp://x"), defn("bundle_response")) != []


def test_the_outputs_response_and_one_upload_item_ignore_unknown_keys():
    upload = {"path": "outputs/a.txt", "url": "https://r2.example.test/a?sig=1"}
    good = {"uploads": [upload], "expires_at": "2026-11-04T12:00:00Z"}
    assert spec_mod.validate(good, defn("outputs_response")) == []
    assert spec_mod.validate(dict(good, later=1), defn("outputs_response")) == []
    extra_item = dict(good, uploads=[dict(upload, later=True)])
    assert spec_mod.validate(extra_item, defn("outputs_response")) == []
    bad_path = dict(good, uploads=[dict(upload, path="outputs/../x")])
    assert spec_mod.validate(bad_path, defn("outputs_response")) != []


OUTPUTS_REQUEST = {
    "outputs": [{"path": "a/b.txt", "size": 3, "sha256": "c" * 64}],
    "launcher": [
        {"name": "result.json", "size": 1},
        {"name": "provenance.json", "size": 1},
        {"name": "manifest.json", "size": 1},
        {"name": "launcher.log", "size": 1},
    ],
}
RESULT = {
    "job_id": JOB_ID,
    "failure_code": None,
    "detail": None,
    "exit_number": 0,
    "entry_exit_code": 0,
}
MANIFEST = {"job_id": JOB_ID, "files": [{"path": "a", "size": 1, "sha256": "d" * 64}]}
PROVENANCE = {
    "job_id": JOB_ID,
    "launch_spec_digest": "e" * 64,
    "bundle_digest": None,
    "image": {"uri": "docker://ghcr.io/x/y@sha256:" + "b" * 64, "digest": "sha256:" + "b" * 64},
    "runtime_version": "apptainer 1; python 3.9",
    "staging": [{"id": "nm000104", "version": "v1.0.2", "mode": "bind", "files": 1, "bytes": 2}],
    "timings": {"run": 1.5},
    "slurm_job_id": None,
    "entry_exit_code": 0,
}


@pytest.mark.parametrize(
    ("name", "document", "nested"),
    [
        ("outputs_request", OUTPUTS_REQUEST, ()),
        ("outputs_request", OUTPUTS_REQUEST, ("outputs", 0)),
        ("outputs_request", OUTPUTS_REQUEST, ("launcher", 0)),
        ("result", RESULT, ()),
        ("manifest", MANIFEST, ()),
        ("manifest", MANIFEST, ("files", 0)),
        ("provenance", PROVENANCE, ()),
        ("provenance", PROVENANCE, ("image",)),
        ("provenance", PROVENANCE, ("staging", 0)),
    ],
)
def test_every_request_and_document_is_closed(name, document, nested):
    assert spec_mod.validate(document, defn(name)) == []
    changed = copy.deepcopy(document)
    node = changed
    for step in nested:
        node = node[step]
    node["surprise"] = 1
    assert spec_mod.validate(changed, defn(name)) != []


# What the launcher writes since L3 (nemarOrg/nemar-process#40): the device block comes from
# `Device.record`, the same call `__main__` makes, so the schema is held to the producer's own output.
CUDA_RECORD = Device(
    "cuda", "gpu_idle", "GPU-3a23c669-1f69-c64e-cf85-44e04bf4c3d4", 1, 12288
).record()
CPU_RECORD = Device("cpu", "gpu_busy").record()


def holds(document: dict, name: str) -> bool:
    """Whether ``document`` is valid, after checking the launcher's validator and the reference agree."""
    ours = spec_mod.validate(document, defn(name)) == []
    reference = Draft202012Validator(defn(name)).is_valid(document)
    assert ours == reference
    return ours


def test_a_provenance_with_a_cuda_device_validates():
    assert "GPU-" not in json.dumps(CUDA_RECORD)
    assert holds(dict(PROVENANCE, device=CUDA_RECORD), "provenance")


@pytest.mark.parametrize("reason", DEVICE_REASONS_CPU)
def test_a_provenance_with_a_cpu_device_validates(reason):
    assert holds(dict(PROVENANCE, device=Device("cpu", reason).record()), "provenance")


def test_a_provenance_without_a_device_still_validates():
    assert "device" not in PROVENANCE
    assert holds(PROVENANCE, "provenance")


def cuda(index: int = 1, memory_mb: int = 12288) -> dict:
    return Device("cuda", "gpu_idle", "GPU-0", index, memory_mb).record()


# Each refused device beside its twin, the same device without the one bad change, which passes: the
# refusal is then the device branch's own rule, not a schema that refuses any device at all.
@pytest.mark.parametrize(
    ("good", "bad"),
    [
        (CUDA_RECORD, dict(CUDA_RECORD, gpu_id="GPU-0")),  # the identifier the record leaves out
        (CPU_RECORD, dict(CPU_RECORD, surprise=1)),
        (CUDA_RECORD, dict(CUDA_RECORD, reason="gpu_busy")),  # a cpu reason on a cuda decision
        (CPU_RECORD, dict(CPU_RECORD, reason="gpu_idle")),  # the cuda reason on a cpu decision
        (CPU_RECORD, dict(CPU_RECORD, gpu_index=0)),
        (CPU_RECORD, dict(CPU_RECORD, memory_mb=1024)),
        (cuda(index=0), dict(cuda(index=0), gpu_index=None)),
        (cuda(index=999), cuda(index=1000)),
        (cuda(index=0), cuda(index=-1)),
        (cuda(memory_mb=1), cuda(memory_mb=0)),
        (cuda(memory_mb=999_999_999), cuda(memory_mb=1_000_000_000)),
        (CUDA_RECORD, dict(CUDA_RECORD, device="gpu")),
        (CUDA_RECORD, {k: v for k, v in CUDA_RECORD.items() if k != "memory_mb"}),
    ],
)
def test_a_provenance_with_an_invalid_device_is_refused(good, bad):
    assert holds(dict(PROVENANCE, device=good), "provenance")
    assert not holds(dict(PROVENANCE, device=bad), "provenance")


def test_the_result_document_ties_each_code_to_its_exit_number():
    for code, number in (("runtime_error", 13), ("time_limit", 15)):
        good = dict(RESULT, failure_code=code, exit_number=number)
        assert spec_mod.validate(good, defn("result")) == []
        assert spec_mod.validate(dict(good, exit_number=number + 1), defn("result")) != []


def test_errors_never_carry_the_value_that_failed():
    errors = spec_mod.validate(dict(base(), job_token="short secret"), SCHEMA)
    assert errors
    assert all("short secret" not in e for e in errors)


# ---- the validator agrees with the reference implementation --------------------------------------


REPLACEMENTS = (None, 1, -1, 0, "x", "", [], {}, True, [None], {"k": 1}, "a" * 600, "a" * 3000)


def walk(document, path=()):
    yield path, document
    if isinstance(document, dict):
        for key, value in document.items():
            yield from walk(value, (*path, key))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            yield from walk(value, (*path, index))


def with_value(document, path, value):
    changed = copy.deepcopy(document)
    node = changed
    for step in path[:-1]:
        node = node[step]
    node[path[-1]] = value
    return changed


def without(document, path):
    changed = copy.deepcopy(document)
    node = changed
    for step in path[:-1]:
        node = node[step]
    del node[path[-1]]
    return changed


def variants(document):
    """The document, then each node dropped, replaced by an odd value, or tweaked in place."""
    yield document
    yield dict(document, added_key=1)
    for path, node in walk(document):
        if not path:
            continue
        yield without(document, path)
        for replacement in REPLACEMENTS:
            yield with_value(document, path, replacement)
        if isinstance(node, dict):
            yield with_value(document, path, dict(node, added_key=1))
        if isinstance(node, list):
            yield with_value(document, path, node + node[:1] * 70)
            yield with_value(document, path, node + node)
        if isinstance(node, str):
            for tweaked in (node + "\n", node.upper(), node[:-1], " " + node, node + "/"):
                yield with_value(document, path, tweaked)


def corpus():
    yield from variants(base())
    command_job = base()
    del command_job["entry"]
    del command_job["bundle"]
    command_job["command"] = ["tool", "-x"]
    yield from variants(command_job)


def test_the_validator_agrees_with_jsonschema_on_a_corpus_of_mutations():
    checked = 0
    disagreements = []
    for variant in corpus():
        expected = ROOT.is_valid(variant)
        got = spec_mod.validate(variant, SCHEMA) == []
        checked += 1
        if expected != got:
            disagreements.append(json.dumps(variant)[:200])
    assert checked > 400
    assert disagreements == []


def test_the_validator_refuses_a_keyword_it_does_not_implement():
    with pytest.raises(spec_mod.SchemaError):
        spec_mod.validate(4, {"type": "integer", "multipleOf": 2})
    with pytest.raises(spec_mod.SchemaError):
        spec_mod.check_schema_keywords({"properties": {"a": {"$ref": "#/$defs/b"}}})


def test_the_shipped_schema_uses_only_keywords_the_validator_implements():
    spec_mod.check_schema_keywords(SCHEMA)
