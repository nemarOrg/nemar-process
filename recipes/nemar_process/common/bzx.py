"""NEMAR's one packing rule for a biosig-zarr store as a ``.bzx`` (nemar-cli ADR 0176 decision 6).

A ``.bzx`` is a ZIP archive that holds exactly one directory-form store, every entry stored
uncompressed, so a reader reaches any chunk with HTTP ``Range`` requests after reading the central
directory. Every byte is fixed by the rule, so the same store always packs to the same bytes in every
writer. nemar-cli writes the rule once (``shared/contract/bzx-pack.ts``) with its vectors
(``shared/contract/bzx-pack-vectors.json``); this module is a port that reproduces every vector byte
for byte (``tests/contract/bzx-pack-vectors.json``, a copy pinned by digest in
``tests/contract/nemar-cli-progress-pin.json``; ``tests/recipes/test_bzx_pack.py`` replays them).

- Entries: the store's objects only, no directory entries, each named by its store-relative path in
  UTF-8 with general-purpose flag bit 11 set and no other flag bit; no entry has a file comment.
- Order: the root ``zarr.json``, then every other ``zarr.json`` by depth and then by the UTF-8 bytes
  of its path, then every other object by the UTF-8 bytes of its path.
- Fixed fields: method 0 (stored), the CRC-32, no data descriptor, version ``0x002D`` needed and made
  by, attributes 0, disk number 0, date ``0x0021`` and time ``0x0000`` (1980-01-01 00:00:00), no
  extended timestamp.
- ZIP64 everywhere: every local header has ``0xFFFFFFFF`` sizes and exactly the 20-byte ZIP64 field,
  so an entry's data begins at its local header's offset plus 50 plus its name's length; every
  central record has ``0xFFFFFFFF`` sizes and offset and exactly the 28-byte ZIP64 field; the ZIP64
  end record (no extensible data) and its locator are always written; the classic end record holds
  disk numbers 0, ``0xFFFF`` for both counts and ``0xFFFFFFFF`` for the directory's size and offset.
- The comment: the RFC 8785 canonical JSON ``{"biosig-zarr":{"format":F,"format_version":V}}`` with
  ``F`` and ``V`` as the store's root ``zarr.json`` states them (an integral ``2.0`` is written ``2``).

``pack`` answers the bytes of a small store held in memory. A recording's store is packed from its
directory by ``layout_directory`` and ``write_directory``: the layout is computed from each object's
size and CRC-32 alone, read a block at a time, and the file is written by streaming each local header
and then the object's bytes from disk, so no whole ``.bzx`` is ever held in memory.

Standard library only; no clock, no environment. The packer changes no byte of an entry and never
adds itself to ``generated_by``.
"""

from __future__ import annotations

import json
import math
import os
import struct
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

MEDIA_TYPE = "application/zip"
# The rule and the SHA-256 of the vectors that pin it (nemar-cli's ``bzx-pack-vectors.json``, copied
# here by that digest): what a record states as the packing rule's version.
RULE = "nemar-cli ADR 0176 decision 6"
VECTORS_SHA256 = "fb40d2b075fde0cdc195d4daaa984a4dc049c32d6bf3023290b41629b719d9f9"

ZIP_VERSION = 0x002D  # 4.5, host system 0: needed and made by
LOCAL_HEADER_BYTES = 50  # an entry's data begins this far after its local header, plus its name
LOCAL_FIXED = 30
CENTRAL_FIXED = 46
LOCAL_ZIP64_EXTRA = 20
CENTRAL_ZIP64_EXTRA = 28
ZIP64_END_BYTES = 56
ZIP64_LOCATOR_BYTES = 20
END_FIXED = 22
MAX16 = 0xFFFF
MAX32 = 0xFFFFFFFF
# The largest count or offset a JavaScript reader holds exactly (2^53 - 1): nemar-cli's bound.
MAX_SAFE = 2**53 - 1

SIG_LOCAL = 0x04034B50
SIG_CENTRAL = 0x02014B50
SIG_ZIP64_END = 0x06064B50
SIG_ZIP64_LOCATOR = 0x07064B50
SIG_END = 0x06054B50
FLAG_UTF8 = 0x0800
DOS_DATE = 0x0021
DOS_TIME = 0x0000
ZIP64_TAG = 0x0001

ROOT = "zarr.json"
# Bytes read or copied at a time: a store's objects are hashed and copied in blocks of this size.
BLOCK_BYTES = 8 * 1024 * 1024

REFUSALS = (
    "path",
    "path_conflict",
    "duplicate_path",
    "bytes",
    "no_root",
    "root_format",
    "too_large",
    "comment",
)


class Writable(Protocol):
    """Where a ``.bzx`` is written: anything with a binary ``write``."""

    def write(self, data: bytes, /) -> int: ...


class BzxError(ValueError):
    """A store the rule cannot pack; ``refusal`` is one of ``REFUSALS`` (nemar-cli's words)."""

    def __init__(self, refusal: str, detail: str) -> None:
        if refusal not in REFUSALS:
            raise ValueError("{} is not a refusal of the rule".format(refusal))
        self.refusal = refusal
        super().__init__("{}: {}".format(refusal, detail))


@dataclass(frozen=True)
class EntryInfo:
    """One object as the layout needs it: its store-relative path, its size and its CRC-32."""

    path: str
    size: int
    crc32: int


@dataclass(frozen=True)
class Entry:
    """One entry as the central directory states it."""

    name: str
    size: int
    crc32: int
    local_header_offset: int
    # local_header_offset + 50 + the UTF-8 length of name
    data_offset: int


@dataclass(frozen=True)
class Layout:
    """Where every entry of a ``.bzx`` lies, before a byte is written."""

    entries: tuple[Entry, ...]  # in packing order
    comment: str
    central_directory_offset: int
    central_directory_size: int
    length: int  # the whole file's


def path_problem(path: str) -> str | None:
    """Why a path cannot name a store object, or None.

    A name is a store-relative path with ``/`` separators: not empty, no leading or trailing ``/``
    (so no directory entry), no empty, ``.`` or ``..`` segment, no backslash, no control character
    (U+0000 to U+001F and U+007F), no lone surrogate (UTF-8 cannot hold one), and at most 65535 UTF-8
    bytes (the name field is 16 bits).
    """
    if not isinstance(path, str) or not path:
        return "is empty"
    if path.startswith("/") or path.endswith("/"):
        return "starts or ends with /"
    if "\\" in path:
        return "holds a backslash"
    if any(segment in ("", ".", "..") for segment in path.split("/")):
        return "has an empty, . or .. segment"
    if any(ord(character) <= 0x1F or ord(character) == 0x7F for character in path):
        return "holds a control character"
    try:
        encoded = path.encode("utf-8")
    except UnicodeEncodeError:
        return "holds a lone surrogate"
    if len(encoded) > MAX16:
        return "is longer than 65535 UTF-8 bytes"
    return None


def name_bytes(path: str) -> bytes:
    problem = path_problem(path)
    if problem is not None:
        raise BzxError("path", "{} {}".format(json.dumps(path), problem))
    return path.encode("utf-8")


def conflict_of(paths: Iterable[str]) -> str | None:
    """A path that is also the parent directory of another path (``a`` beside ``a/b``), or None."""
    held = set(paths)
    for path in sorted(held):
        at = path.find("/")
        while at != -1:
            if path[:at] in held:
                return path[:at]
            at = path.find("/", at + 1)
    return None


def _count(value: Any, what: str) -> int:
    """A byte count or offset: a non-negative integer, at most 2^53 - 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BzxError("bytes", "{} is not a non-negative integer".format(what))
    if value > MAX_SAFE:
        raise BzxError("too_large", "{} is above 2^53 - 1".format(what))
    return value


def _crc(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX32:
        raise BzxError("bytes", "a CRC-32 is not an unsigned 32-bit integer")
    return value


def _rank(path: str) -> int:
    """0 for the root ``zarr.json``, 1 for every other ``zarr.json``, 2 for every other object."""
    if path == ROOT:
        return 0
    return 1 if path.endswith("/" + ROOT) else 2


def order_key(path: str) -> tuple[int, int, bytes]:
    """The rule's order: the rank, the depth among the ``zarr.json`` files, then the UTF-8 bytes."""
    rank = _rank(path)
    return rank, path.count("/") if rank == 1 else 0, name_bytes(path)


def _whole(value: Any) -> int | None:
    """A JSON number as the non-negative integer it is (``2.0`` is ``2``), or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        return None
    return number if 0 <= number <= MAX_SAFE else None


def comment_text(format_name: Any, version: Any, refusal: str = "root_format") -> str:
    """The canonical comment for a store's ``format`` and ``format_version``.

    RFC 8785 writes the object's members in code-unit order (``format`` before ``format_version``), a
    string as ECMAScript's ``JSON.stringify`` does (the six short escapes, every other control
    character as lower-case ``\\u00XX``, nothing else escaped) and an integral number without a
    fraction, so ``2.0`` is written ``2``.
    """
    if not isinstance(format_name, str) or not format_name:
        raise BzxError(refusal, "format is not a non-empty text")
    number = _whole(version)
    if number is None:
        raise BzxError(refusal, "format_version is not a non-negative integer")
    problem = string_problem(format_name)
    if problem is not None:
        raise BzxError(refusal, "format is not canonical JSON text ({})".format(problem))
    # json.dumps escapes exactly what JSON.stringify does once ensure_ascii is off: the quote, the
    # backslash, \b \f \n \r \t, and every other control character as lower-case \u00XX
    text = '{{"biosig-zarr":{{"format":{},"format_version":{}}}}}'.format(
        json.dumps(format_name, ensure_ascii=False), number
    )
    if len(text.encode("utf-8")) > MAX16:
        raise BzxError(refusal, "the comment is longer than 65535 UTF-8 bytes")
    return text


# nemar-cli's I-JSON reader (``readIJson`` and ``canonicalJson`` of ``shared/contract/view-digest.ts``):
# its nesting bound and its words for a text it refuses.
I_JSON_MAX_DEPTH = 64
I_JSON_REFUSALS = (
    "not_json",
    "duplicate_member",
    "lone_surrogate",
    "noncharacter",
    "too_deep",
    "not_finite",
)
# A JSON integer of more digits than this is past binary64's range (about 1.8e308), so not finite.
LONGEST_FINITE_INTEGER = 309


class IJsonError(ValueError):
    """A text that is not I-JSON as nemar-cli reads it; ``reason`` is one of ``I_JSON_REFUSALS``."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def is_noncharacter(code_point: int) -> bool:
    """Whether a code point is one of Unicode's 66 noncharacters."""
    return 0xFDD0 <= code_point <= 0xFDEF or (code_point & 0xFFFE) == 0xFFFE


def string_problem(text: str) -> str | None:
    """``lone_surrogate`` or ``noncharacter`` for a string that holds one (written or escaped), else
    None: nemar-cli's ``stringProblem``. A Python string holds a surrogate pair as two code points only
    when it was decoded from an escape of each half, so either half alone is a lone surrogate."""
    for character in text:
        code_point = ord(character)
        if 0xD800 <= code_point <= 0xDFFF:
            return "lone_surrogate"
        if is_noncharacter(code_point):
            return "noncharacter"
    return None


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise IJsonError("duplicate_member")
        found[key] = value
    return found


def _constant(token: str) -> Any:
    raise IJsonError("not_json")  # NaN, Infinity and -Infinity are not JSON


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise IJsonError("not_finite")
    return value


def _finite_int(text: str) -> int:
    """An integer literal; one past binary64's range is not finite to a reader of binary64."""
    if len(text.lstrip("-")) > LONGEST_FINITE_INTEGER:
        raise IJsonError("not_finite")
    value = int(text)
    try:
        float(value)
    except OverflowError as error:
        raise IJsonError("not_finite") from error
    return value


def _checked(value: Any, depth: int) -> None:
    """Refuse a string or member name nemar-cli's reader refuses, and nesting past its bound."""
    if isinstance(value, str):
        problem = string_problem(value)
        if problem is not None:
            raise IJsonError(problem)
    elif isinstance(value, (dict, list)):
        if depth + 1 > I_JSON_MAX_DEPTH:
            raise IJsonError("too_deep")
        for key in value if isinstance(value, dict) else ():
            _checked(key, depth)
        for item in value.values() if isinstance(value, dict) else value:
            _checked(item, depth + 1)


def nesting_problem(text: str) -> str | None:
    """``too_deep`` when a text opens more than ``I_JSON_MAX_DEPTH`` arrays and objects inside one
    another, counting ``[`` and ``{`` outside strings, else None. A loop with no stack, so a text nested
    100,000 deep is refused with nemar-cli's word before any parser recurses into it."""
    depth = 0
    inside = False
    escaped = False
    for character in text:
        if inside:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                inside = False
        elif character == '"':
            inside = True
        elif character in "[{":
            depth += 1
            if depth > I_JSON_MAX_DEPTH:
                return "too_deep"
        elif character in "]}":
            depth -= 1
    return None


def read_i_json(text: str) -> Any:
    """One JSON text read as nemar-cli's ``readIJson`` reads it: the JSON grammar with no byte order
    mark, no ``NaN`` or ``Infinity``, no number that is not finite as a binary64, no two members of one
    object with one name however they are escaped, no lone surrogate or noncharacter in a string or a
    member name, and nothing nested more than ``I_JSON_MAX_DEPTH`` deep (``nesting_problem``, before
    the parser runs). ``IJsonError`` otherwise.

    A text is refused here exactly when nemar-cli refuses it, but the word is guaranteed to be
    nemar-cli's only for a text with a single fault: nemar-cli names the first fault its parser meets,
    and this reader checks the nesting first, then what Python's parser meets, then the strings."""
    if text.startswith("\ufeff"):
        raise IJsonError("not_json")
    problem = nesting_problem(text)
    if problem is not None:
        raise IJsonError(problem)
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_constant,
            parse_float=_finite_float,
            parse_int=_finite_int,
        )
    except IJsonError:
        raise
    except ValueError as error:
        raise IJsonError("not_json") from error
    _checked(value, 0)
    return value


def comment(root_zarr_json: bytes) -> str:
    """The archive comment for a store's root ``zarr.json`` (``comment_text`` of its ``format`` and
    ``format_version`` attributes). The root is read as Internet JSON (RFC 7493) the way nemar-cli's
    packer reads it (``read_i_json``): strict UTF-8, and anything it refuses is refused here
    (``root_format``), never resolved."""
    try:
        text = bytes(root_zarr_json).decode("utf-8")
    except UnicodeDecodeError as error:
        raise BzxError("root_format", "the root zarr.json is not UTF-8") from error
    try:
        root = read_i_json(text)
    except IJsonError as error:
        raise BzxError(
            "root_format", "the root zarr.json is not I-JSON ({})".format(error.reason)
        ) from error
    attributes = root.get("attributes") if isinstance(root, dict) else None
    if not isinstance(attributes, dict):
        raise BzxError("root_format", "the root zarr.json has no attributes object")
    return comment_text(attributes.get("format"), attributes.get("format_version"))


def local_header(name: str, size: int, crc: int) -> bytes:
    """An entry's local header: 30 fixed bytes, the name, and the 20-byte ZIP64 field with both
    sizes."""
    encoded = name_bytes(name)
    size, crc = _count(size, "a size"), _crc(crc)
    fixed = struct.pack(
        "<IHHHHHIIIHH",
        SIG_LOCAL,
        ZIP_VERSION,
        FLAG_UTF8,
        0,
        DOS_TIME,
        DOS_DATE,
        crc,
        MAX32,
        MAX32,
        len(encoded),
        LOCAL_ZIP64_EXTRA,
    )
    return fixed + encoded + struct.pack("<HHQQ", ZIP64_TAG, 16, size, size)


def central_record(name: str, size: int, crc: int, offset: int) -> bytes:
    """An entry's central directory record: 46 fixed bytes, the name, and the 28-byte ZIP64 field."""
    encoded = name_bytes(name)
    size, offset, crc = _count(size, "a size"), _count(offset, "an offset"), _crc(crc)
    fixed = struct.pack(
        "<IHHHHHHIIIHHHHHII",
        SIG_CENTRAL,
        ZIP_VERSION,
        ZIP_VERSION,
        FLAG_UTF8,
        0,
        DOS_TIME,
        DOS_DATE,
        crc,
        MAX32,
        MAX32,
        len(encoded),
        CENTRAL_ZIP64_EXTRA,
        0,  # comment length
        0,  # disk number
        0,  # internal attributes
        0,  # external attributes
        MAX32,
    )
    return fixed + encoded + struct.pack("<HHQQQ", ZIP64_TAG, 24, size, size, offset)


def end_records(count: int, central_size: int, central_offset: int, text: str) -> bytes:
    """The ZIP64 end record, its locator and the end record with the comment, for a directory of
    ``count`` entries."""
    count = _count(count, "the entry count")
    central_size = _count(central_size, "the central directory's size")
    central_offset = _count(central_offset, "the central directory's offset")
    zip64_end = _count(central_offset + central_size, "the ZIP64 end record's offset")
    encoded = text.encode("utf-8")
    if len(encoded) > MAX16:
        raise BzxError("comment", "the comment is longer than 65535 bytes")
    return (
        struct.pack(
            "<IQHHIIQQQQ",
            SIG_ZIP64_END,
            ZIP64_END_BYTES - 12,
            ZIP_VERSION,
            ZIP_VERSION,
            0,
            0,
            count,
            count,
            central_size,
            central_offset,
        )
        + struct.pack("<IIQI", SIG_ZIP64_LOCATOR, 0, zip64_end, 1)
        + struct.pack("<IHHHHIIH", SIG_END, 0, 0, MAX16, MAX16, MAX32, MAX32, len(encoded))
        + encoded
    )


def layout(infos: Iterable[EntryInfo], text: str) -> Layout:
    """Where every entry of a store's ``.bzx`` lies, from each object's path, size and CRC-32 and the
    comment ``comment`` answers for its root, in any input order.

    ``BzxError`` for a path the rule cannot name, a path that is another's parent directory, two
    entries with one path, a size or CRC-32 that is not one, no root ``zarr.json``, a comment that is
    not the rule's, or a file longer than 2^53 - 1 bytes.
    """
    items: dict[str, tuple[tuple[int, int, bytes], int, int]] = {}
    for info in infos:
        key = order_key(info.path)
        size = _count(info.size, "the size of {}".format(json.dumps(info.path)))
        crc = _crc(info.crc32)
        if info.path in items:
            raise BzxError("duplicate_path", "{} is given twice".format(json.dumps(info.path)))
        items[info.path] = (key, size, crc)
    if ROOT not in items:
        raise BzxError("no_root", "the store has no root zarr.json")
    conflict = conflict_of(items)
    if conflict is not None:
        raise BzxError(
            "path_conflict", "{} is an object and a directory".format(json.dumps(conflict))
        )
    _comment_fields(text)
    entries: list[Entry] = []
    at = 0
    central_size = 0
    for path, (key, size, crc) in sorted(items.items(), key=lambda item: item[1][0]):
        name_length = len(key[2])
        data_offset = at + LOCAL_HEADER_BYTES + name_length
        entries.append(Entry(path, size, crc, at, data_offset))
        at = data_offset + size
        central_size += CENTRAL_FIXED + name_length + CENTRAL_ZIP64_EXTRA
    length = (
        at
        + central_size
        + ZIP64_END_BYTES
        + ZIP64_LOCATOR_BYTES
        + END_FIXED
        + len(text.encode("utf-8"))
    )
    if length > MAX_SAFE:
        raise BzxError("too_large", "the file is above 2^53 - 1 bytes")
    return Layout(tuple(entries), text, at, central_size, length)


def _comment_fields(text: str) -> None:
    """Refuse a comment that is not exactly the rule's canonical text for its own fields."""
    try:
        outer = read_i_json(text)
    except IJsonError as error:
        raise BzxError("comment", "the comment is not a biosig-zarr object") from error
    inner = outer.get("biosig-zarr") if isinstance(outer, dict) else None
    if not isinstance(inner, dict):
        raise BzxError("comment", "the comment is not a biosig-zarr object")
    if comment_text(inner.get("format"), inner.get("format_version"), "comment") != text:
        raise BzxError("comment", "the comment is not the rule's canonical text")


def tail(plan: Layout) -> bytes:
    """The bytes after the last entry: the central directory, the ZIP64 end record and locator, and
    the end record."""
    records = b"".join(
        central_record(entry.name, entry.size, entry.crc32, entry.local_header_offset)
        for entry in plan.entries
    )
    return records + end_records(
        len(plan.entries),
        plan.central_directory_size,
        plan.central_directory_offset,
        plan.comment,
    )


def pack(entries: Mapping[str, bytes]) -> bytes:
    """The ``.bzx`` bytes of a small store held in memory (store-relative path to bytes). A
    recording's store is packed from its directory (``write_directory``), never this way."""
    if ROOT not in entries:
        raise BzxError("no_root", "the store has no root zarr.json")
    for path, data in entries.items():
        if not isinstance(data, (bytes, bytearray)):
            raise BzxError("bytes", "{} has no bytes".format(json.dumps(path)))
    plan = layout(
        (EntryInfo(path, len(data), zlib.crc32(data)) for path, data in entries.items()),
        comment(entries[ROOT]),
    )
    pieces: list[bytes] = []
    for entry in plan.entries:
        pieces.append(local_header(entry.name, entry.size, entry.crc32))
        pieces.append(bytes(entries[entry.name]))
    pieces.append(tail(plan))
    return b"".join(pieces)


# ---- a store on disk, streamed -------------------------------------------------------------------


def _relative(store: Path, path: Path) -> str:
    return "/".join(path.relative_to(store).parts)


def _objects(store: Path) -> list[tuple[str, Path]]:
    """Every regular file under ``store`` with its store-relative path; a symbolic link, or anything
    that is neither a file nor a directory, is refused (it is no object of a store)."""
    found: list[tuple[str, Path]] = []
    for directory, folders, names in os.walk(store, followlinks=False):
        base = Path(directory)
        for folder in folders:
            if (base / folder).is_symlink():
                raise BzxError("path", "{} is a symbolic link".format(json.dumps(folder)))
        for name in names:
            path = base / name
            if path.is_symlink() or not path.is_file():
                raise BzxError("path", "{} is not a regular file".format(json.dumps(name)))
            found.append((_relative(store, path), path))
    return found


def _size_and_crc(path: Path) -> tuple[int, int]:
    size, crc = 0, 0
    with path.open("rb") as stream:
        while block := stream.read(BLOCK_BYTES):
            size += len(block)
            crc = zlib.crc32(block, crc)
    return size, crc


@dataclass(frozen=True)
class Directory:
    """A store on disk and its ``.bzx`` layout, computed from the objects' sizes and CRC-32s."""

    store: Path
    layout: Layout
    paths: Mapping[str, Path]


def layout_directory(store: Path) -> Directory:
    """The layout of the store under ``store`` (a directory-form store), read a block at a time:
    nothing is written, and no object is held whole in memory."""
    objects = _objects(store)
    paths = dict(objects)
    if ROOT not in paths:
        raise BzxError("no_root", "the store has no root zarr.json")
    infos = []
    for path, file in objects:
        size, crc = _size_and_crc(file)
        infos.append(EntryInfo(path, size, crc))
    plan = layout(infos, comment(paths[ROOT].read_bytes()))
    return Directory(store, plan, paths)


def write_directory(found: Directory, out: Writable) -> int:
    """Write the ``.bzx`` of ``found`` to ``out``: each entry's local header and then its bytes,
    copied from disk a block at a time, then the tail. Every object is read again and must be the
    size and CRC-32 its layout states (``BzxError`` ``bytes`` otherwise: the store changed under the
    packer). Returns the bytes written, which is ``found.layout.length``."""
    written = 0
    for entry in found.layout.entries:
        header = local_header(entry.name, entry.size, entry.crc32)
        out.write(header)
        written += len(header)
        size, crc = 0, 0
        with found.paths[entry.name].open("rb") as stream:
            while block := stream.read(BLOCK_BYTES):
                size += len(block)
                crc = zlib.crc32(block, crc)
                out.write(block)
        if (size, crc) != (entry.size, entry.crc32):
            raise BzxError("bytes", "{} changed while it was packed".format(json.dumps(entry.name)))
        written += size
    ending = tail(found.layout)
    out.write(ending)
    written += len(ending)
    if written != found.layout.length:
        raise BzxError("bytes", "the file is not the length its layout states")
    return written
