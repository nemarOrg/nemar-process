"""The ``.bzx`` packer reproduces nemar-cli's vectors byte for byte (nemar-cli ADR 0176 decision 6).

The vectors and their fixtures are nemar-cli's, copied by digest into ``tests/contract/`` (the
``bzx_pack`` entry of ``tests/contract/nemar-cli-progress-pin.json``). Each fixture is packed from memory and
from a directory on disk (the streamed path a recording's signal takes), in more than one input order,
and must give the vector's bytes, digest, entries, offsets and comment; each header vector, with sizes
and offsets above 4 GiB, must give its record's bytes exactly. Python's own ``zipfile`` then reads
every packed file back, so the rule's bytes are a ZIP archive a general reader opens.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
from nemar_process.common import bzx

CONTRACT = Path(__file__).resolve().parents[1] / "contract"
VECTORS = json.loads((CONTRACT / "bzx-pack-vectors.json").read_text(encoding="utf-8"))
NAMES = [vector["name"] for vector in VECTORS["vectors"]]


def fixture_entries(vector: dict) -> dict[str, bytes]:
    """The store a vector names, as path to bytes, after checking the fixture's digest."""
    path = CONTRACT / vector["fixture"]
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == vector["fixture_sha256"]
    fixture = json.loads(data)
    assert fixture["format"] == "nemar.bzx-pack-fixture.v1"
    entries = {}
    for entry in fixture["entries"]:
        assert ("text" in entry) != ("base64" in entry)
        entries[entry["path"]] = (
            entry["text"].encode("utf-8")
            if "text" in entry
            else base64.b64decode(entry["base64"], validate=True)
        )
    return entries


def written(directory: Path, entries: dict[str, bytes]) -> Path:
    store = directory / "store"
    for name, data in entries.items():
        target = store / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return store


def test_the_vectors_are_nemar_clis_rule():
    assert VECTORS["format"] == "nemar.bzx-pack-vectors.v1"
    assert VECTORS["rule"] == "ADR 0176 decision 6"
    assert VECTORS["media_type"] == bzx.MEDIA_TYPE
    assert len(VECTORS["vectors"]) == 5
    assert {h["record"] for h in VECTORS["header_vectors"]} == {"local", "central", "end"}


@pytest.mark.parametrize("vector", VECTORS["vectors"], ids=NAMES)
def test_every_vector_packs_to_its_bytes_from_memory_in_any_order(vector):
    entries = fixture_entries(vector)
    for order in (list(entries), list(reversed(entries)), sorted(entries)):
        packed = bzx.pack({name: entries[name] for name in order})
        assert len(packed) == vector["bzx_size"]
        assert hashlib.sha256(packed).hexdigest() == vector["bzx_sha256"]


@pytest.mark.parametrize("vector", VECTORS["vectors"], ids=NAMES)
def test_every_vector_packs_to_its_bytes_streamed_from_a_directory(vector, tmp_path):
    entries = fixture_entries(vector)
    found = bzx.layout_directory(written(tmp_path, entries))
    plan = found.layout
    assert plan.comment == vector["comment"]
    assert plan.central_directory_offset == vector["central_directory_offset"]
    assert plan.central_directory_size == vector["central_directory_size"]
    assert plan.length == vector["bzx_size"]
    assert [
        {
            "name": entry.name,
            "size": entry.size,
            "crc32": entry.crc32,
            "local_header_offset": entry.local_header_offset,
            "data_offset": entry.data_offset,
        }
        for entry in plan.entries
    ] == vector["entries"]
    out = tmp_path / "store.bzx"
    with out.open("wb") as stream:
        assert bzx.write_directory(found, stream) == vector["bzx_size"]
    assert hashlib.sha256(out.read_bytes()).hexdigest() == vector["bzx_sha256"]


@pytest.mark.parametrize("vector", VECTORS["vectors"], ids=NAMES)
def test_a_general_zip_reader_reads_every_entry_at_its_data_offset(vector):
    entries = fixture_entries(vector)
    packed = bzx.pack(entries)
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        assert archive.comment.decode("utf-8") == vector["comment"]
        infos = archive.infolist()
        assert [info.filename for info in infos] == [e["name"] for e in vector["entries"]]
        for info, stated in zip(infos, vector["entries"], strict=True):
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert archive.read(info) == entries[info.filename]
            start = stated["data_offset"]
            assert packed[start : start + stated["size"]] == entries[info.filename]


@pytest.mark.parametrize("header", VECTORS["header_vectors"], ids=lambda h: h["name"])
def test_every_header_vector_is_its_records_bytes(header):
    if header["record"] == "local":
        made = bzx.local_header(header["path"], header["size"], header["crc32"])
    elif header["record"] == "central":
        made = bzx.central_record(header["path"], header["size"], header["crc32"], header["offset"])
    else:
        made = bzx.end_records(
            header["count"], header["central_size"], header["central_offset"], header["comment"]
        )
    assert made.hex() == header["hex"]


def test_an_integral_float_version_is_written_as_an_integer():
    (vector,) = [v for v in VECTORS["vectors"] if v["fixture"].endswith("version-float.json")]
    root = fixture_entries(vector)["zarr.json"]
    assert b'"format_version": 2.0' in root
    assert bzx.comment(root) == '{"biosig-zarr":{"format":"biosigio-zarr","format_version":2}}'


ROOT_JSON = '{{"zarr_format": 3, "node_type": "group", "attributes": {{{}}}}}'


@pytest.mark.parametrize(
    "attributes",
    [
        '"format_version": 2',
        '"format": "", "format_version": 2',
        '"format": 7, "format_version": 2',
        '"format": "biosigio-zarr"',
        '"format": "biosigio-zarr", "format_version": 2.5',
        '"format": "biosigio-zarr", "format_version": -1',
        '"format": "biosigio-zarr", "format_version": true',
        '"format": "biosigio-zarr", "format_version": "2"',
        '"format": "biosigio-zarr", "format_version": 9007199254740992',
        '"format": "a", "format": "b", "format_version": 2',
    ],
)
def test_a_root_that_states_no_format_and_integral_version_is_refused(attributes):
    with pytest.raises(bzx.BzxError) as refused:
        bzx.comment(ROOT_JSON.format(attributes).encode("utf-8"))
    assert refused.value.refusal == "root_format"


def test_the_comment_escapes_text_as_json_stringify_does():
    root = ROOT_JSON.format('"format": "a\\"b\\u0001\\u00e9", "format_version": 3').encode("utf-8")
    assert bzx.comment(root) == '{"biosig-zarr":{"format":"a\\"b\\u0001é","format_version":3}}'


@pytest.mark.parametrize(
    ("entries", "refusal"),
    [
        ({"eeg/zarr.json": b"{}"}, "no_root"),
        ({"zarr.json": None}, "bytes"),
        ({"zarr.json": b"", "/x": b""}, "path"),
        ({"zarr.json": b"", "x/": b""}, "path"),
        ({"zarr.json": b"", "a/../b": b""}, "path"),
        ({"zarr.json": b"", "a\\b": b""}, "path"),
        ({"zarr.json": b"", "a\x7fb": b""}, "path"),
        ({"zarr.json": b"", "a\ud800": b""}, "path"),
        ({"zarr.json": b"", "a": b"", "a/b": b""}, "path_conflict"),
    ],
)
def test_a_store_the_rule_cannot_name_is_refused(entries, refusal):
    minimal = fixture_entries(VECTORS["vectors"][0])["zarr.json"]
    given = {
        name: (minimal if name == "zarr.json" and data == b"" else data)
        for name, data in entries.items()
    }
    with pytest.raises(bzx.BzxError) as refused:
        bzx.pack(given)
    assert refused.value.refusal == refusal


def test_two_entries_with_one_path_are_refused_by_the_layout():
    info = bzx.EntryInfo("zarr.json", 1, 0)
    with pytest.raises(bzx.BzxError) as refused:
        bzx.layout([info, info], '{"biosig-zarr":{"format":"x","format_version":2}}')
    assert refused.value.refusal == "duplicate_path"


@pytest.mark.parametrize(
    "text",
    [
        '{"biosig-zarr":{"format":"x","format_version":2.0}}',
        '{"biosig-zarr": {"format":"x","format_version":2}}',
        '{"biosig-zarr":{"format_version":2,"format":"x"}}',
        '{"other":{"format":"x","format_version":2}}',
    ],
)
def test_a_comment_that_is_not_the_rules_canonical_text_is_refused(text):
    with pytest.raises(bzx.BzxError) as refused:
        bzx.layout([bzx.EntryInfo("zarr.json", 1, 0)], text)
    assert refused.value.refusal == "comment"


@pytest.mark.parametrize(
    ("size", "refusal"),
    [(-1, "bytes"), (True, "bytes"), (1.0, "bytes"), (2**53, "too_large")],
)
def test_a_size_that_is_not_a_safe_count_is_refused(size, refusal):
    with pytest.raises(bzx.BzxError) as refused:
        bzx.local_header("zarr.json", size, 0)
    assert refused.value.refusal == refusal


def test_a_crc_that_is_not_unsigned_32_bits_is_refused():
    with pytest.raises(bzx.BzxError) as refused:
        bzx.central_record("zarr.json", 1, 2**32, 0)
    assert refused.value.refusal == "bytes"


def test_a_symbolic_link_in_a_store_is_refused(tmp_path):
    store = written(tmp_path, fixture_entries(VECTORS["vectors"][0]))
    (store / "link").symlink_to(store / "zarr.json")
    with pytest.raises(bzx.BzxError) as refused:
        bzx.layout_directory(store)
    assert refused.value.refusal == "path"


def test_a_store_that_changes_while_it_is_packed_is_refused(tmp_path):
    store = written(tmp_path, fixture_entries(VECTORS["vectors"][0]))
    found = bzx.layout_directory(store)
    chunk = next(entry.name for entry in found.layout.entries if "/c/" in entry.name)
    (store / chunk).write_bytes(b"other bytes")
    with pytest.raises(bzx.BzxError) as refused, io.BytesIO() as out:
        bzx.write_directory(found, out)
    assert refused.value.refusal == "bytes"


def test_writing_streams_each_object_and_holds_no_whole_file(tmp_path, monkeypatch):
    """Every write is a header, a block of one object, or the tail: never the whole file at once."""
    entries = fixture_entries(VECTORS["vectors"][0])
    found = bzx.layout_directory(written(tmp_path, entries))
    monkeypatch.setattr(bzx, "BLOCK_BYTES", 64)
    sizes: list[int] = []

    class Out(io.BytesIO):
        def write(self, data):  # type: ignore[override]
            sizes.append(len(data))
            return super().write(data)

    with Out() as out:
        bzx.write_directory(found, out)
        assert hashlib.sha256(out.getvalue()).hexdigest() == VECTORS["vectors"][0]["bzx_sha256"]
    assert max(sizes) < found.layout.length / 2
    assert max(sizes) <= max(64, len(bzx.tail(found.layout)), bzx.LOCAL_HEADER_BYTES + 64)


# nemar-cli's packer reads a root zarr.json with its I-JSON reader (``readIJson``): each text below is
# one it refuses, so the port refuses it too. A refusal always matches nemar-cli's; the word is
# guaranteed to be nemar-cli's only for a text with a single fault, as each text here has
# (``bzx.read_i_json``).
ROOT_WITH = '{{"zarr_format": 3, "node_type": "group", "attributes": {{"format": "biosigio-zarr", "format_version": 2, "x": {}}}}}'


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("NaN", "not_json"),
        ("Infinity", "not_json"),
        ("-Infinity", "not_json"),
        ("1e400", "not_finite"),
        ("-1e400", "not_finite"),
        ("1" + "0" * 309, "not_finite"),
        ("1" + "0" * 400, "not_finite"),
        ('"\\ud800"', "lone_surrogate"),
        ('"\\udc00x"', "lone_surrogate"),
        ('"\\ufdd0"', "noncharacter"),
        ('"\\uffff"', "noncharacter"),
        ('"\\ud83f\\udffe"', "noncharacter"),  # U+1FFFE, a pair
        ('{"\\ud800": 1}', "lone_surrogate"),
        ('{"\\ufffe": 1}', "noncharacter"),
        ('{"a": 1, "\\u0061": 2}', "duplicate_member"),
        ("[" * 63 + "]" * 63, "too_deep"),
    ],
)
def test_a_root_nemar_clis_reader_refuses_is_refused_with_its_word(value, reason):
    with pytest.raises(bzx.BzxError) as refused:
        bzx.comment(ROOT_WITH.format(value).encode("utf-8"))
    assert refused.value.refusal == "root_format"
    assert "({})".format(reason) in str(refused.value)


def test_the_depth_bound_is_nemar_clis():
    # the root, its attributes and 62 arrays are 64 levels: the bound; one more is past it
    assert bzx.comment(ROOT_WITH.format("[" * 62 + "]" * 62).encode("utf-8")).startswith("{")
    bzx.read_i_json("[" * 64 + "]" * 64)
    with pytest.raises(bzx.IJsonError) as refused:
        bzx.read_i_json("[" * 65 + "]" * 65)
    assert refused.value.reason == "too_deep"


def test_safe_and_unsafe_integers_and_escaped_text_are_read():
    assert bzx.read_i_json('{"a": 9007199254740993, "b": "\\ud83d\\ude00", "c": -0.0}') == {
        "a": 9007199254740993,
        "b": "\U0001f600",
        "c": -0.0,
    }


@pytest.mark.parametrize(
    ("name", "reason"),
    [("a﷐", "noncharacter"), ("a\U0010ffff", "noncharacter"), ("a\udfff", "lone_surrogate")],
)
def test_a_format_name_with_a_noncharacter_or_lone_surrogate_is_refused(name, reason):
    with pytest.raises(bzx.BzxError) as refused:
        bzx.comment_text(name, 2)
    assert refused.value.refusal == "root_format"
    assert reason in str(refused.value)


def test_a_text_nested_far_past_the_bound_is_too_deep_and_never_recursed_into():
    for text in ("[" * 100_000 + "]" * 100_000, '{"a":' * 100_000 + "1" + "}" * 100_000):
        with pytest.raises(bzx.IJsonError) as refused:
            bzx.read_i_json(text)
        assert refused.value.reason == "too_deep"
    with pytest.raises(bzx.BzxError) as packed:
        bzx.comment(ROOT_WITH.format("[" * 100_000 + "]" * 100_000).encode("utf-8"))
    assert "(too_deep)" in str(packed.value)


def test_brackets_inside_strings_are_not_nesting():
    # an escaped quote does not end the string: the brackets after it are still inside it
    text = "[{" * 200 + '"' + "[" * 200
    assert bzx.read_i_json(json.dumps([text])) == [text]


# nemar-cli's view-digest refusal vectors (neuroschema's ``nemar.view-digest.v1``, vendored by nemar-cli in
# ``shared/contract/neuroschema/views/vectors/view-digest.v1.json`` and copied here by digest under the
# progress pin, which ``tests/contract/test_progress_drift.py`` holds to nemar-cli's file at that pin's
# commit). Every refusal there is a text nemar-cli's ``readIJson`` refuses, with one fault each, except
# ``not_an_object``: a declaration's own rule, which the reader accepts and the packer refuses as a root
# with no attributes object. The word each vector's one fault earns:
VIEW_DIGEST = json.loads(
    (CONTRACT / "neuroschema-views" / "view-digest.v1.json").read_text(encoding="utf-8")
)
REFUSAL_WORDS = {
    "lone_surrogate": "lone_surrogate",
    "lone_surrogate_in_key": "lone_surrogate",
    "not_finite": "not_finite",
    "integer_beyond_binary64": "not_finite",
    "duplicate_member_name": "duplicate_member",
    "nan_literal": "not_json",
    "noncharacter": "noncharacter",
    "noncharacter_in_key": "noncharacter",
    "noncharacter_astral": "noncharacter",
    "noncharacter_raw": "noncharacter",
    "escaped_duplicate_member_name": "duplicate_member",
    "escaped_duplicate_nested": "duplicate_member",
    "nested_65": "too_deep",
}
NOT_READER_REFUSALS = {"not_an_object"}


def test_every_view_digest_refusal_is_classified():
    names = {vector["name"] for vector in VIEW_DIGEST["refusals"]}
    assert names == set(REFUSAL_WORDS) | NOT_READER_REFUSALS


@pytest.mark.parametrize(
    "vector",
    [v for v in VIEW_DIGEST["refusals"] if v["name"] in REFUSAL_WORDS],
    ids=lambda v: v["name"],
)
def test_every_view_digest_refusal_is_refused_with_its_word(vector):
    with pytest.raises(bzx.IJsonError) as refused:
        bzx.read_i_json(vector["json"])
    assert refused.value.reason == REFUSAL_WORDS[vector["name"]]
    assert refused.value.reason in bzx.I_JSON_REFUSALS


def test_a_root_that_is_not_an_object_is_refused_by_the_packer():
    (vector,) = [v for v in VIEW_DIGEST["refusals"] if v["name"] == "not_an_object"]
    assert bzx.read_i_json(vector["json"]) == [1, 2]
    with pytest.raises(bzx.BzxError) as refused:
        bzx.comment(vector["json"].encode("utf-8"))
    assert refused.value.refusal == "root_format"


@pytest.mark.parametrize("case", VIEW_DIGEST["cases"], ids=lambda c: c["name"])
def test_every_view_digest_case_is_read(case):
    text = json.dumps(case["declaration"], ensure_ascii=False)
    assert bzx.read_i_json(text) == case["declaration"]
