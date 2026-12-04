"""A store that cannot be digested, a dataset whose records have nothing to name, and the group.

A unit or a label with a line feed or a carriage return cannot be a line of the content digest's
header, so the store is a failed recording (``convert_failed``, ``undigestable_metadata``) and not a
digest of a guess; it is also a store whose content the dataset record cannot name. A record names
the channel group that was read, whatever the group is called, and lists the stores it did not read
in path order, not in the order the index has them. The stand-in is the same one the other Zarr tests
use (real stores, real HTTP, the recipe's own transport and reader); only stores that differ in these
ways are added to its index.
"""

from __future__ import annotations

import contextlib
import hashlib
import io as stdlib_io
import json

import pytest
import zarr
import zarr_support as z
from nemar_process import cli as command
from nemar_process.common import zarr_hosts, zarr_input
from zarr.storage import LocalStore
from zarr_support import served  # noqa: F401  fixture

LINE_FEED = "sub-10/eeg/sub-10_task-rest_eeg.edf"  # a unit with a line feed in it
CARRIAGE_RETURN = "sub-11/eeg/sub-11_task-rest_eeg.edf"  # and one with a carriage return
OTHER_GROUP = "sub-12/eeg/sub-12_task-rest_eeg.edf"  # whose channel group is not named eeg_250hz
EARLY_MISSING = "sub-00/eeg/sub-00_task-rest_eeg.edf"  # in the index after the others, no store
GROUP = "eeg"  # the name the vectors of the platform's definition use
PARTLY_LABELED = "sub-13/eeg/sub-13_task-rest_eeg.edf"  # one channel has no label
MIXED_UNITS = "sub-14/eeg/sub-14_task-rest_eeg.edf"  # one channel is in another unit than the rest
EMPTY_UNIT = "sub-15/eeg/sub-15_task-rest_eeg.edf"  # every channel states an empty unit
NO_DIRECTORY = "sub-16_task-rest_eeg.edf"  # an EEG store whose products cannot be named
EMPTY_V2_DIGEST = "sha256:" + hashlib.sha256(b"nemar.input-digest.v2\n").hexdigest()


def v3_text(read: dict[str, tuple[str, str, str]], unread: dict[str, tuple[str, str]]) -> str:
    """The text of ``nemar.input-digest.v3``, written out from the definition alone: ``read`` maps a
    path to its group, content digest and locations digest, ``unread`` a path to its group and code."""
    lines = {path: "{}\t{}\t{}\t{}\n".format(path, *fields) for path, fields in read.items()}
    for path, (group, code) in unread.items():
        lines[path] = "{}\t{}\tunread\t{}\n".format(path, group, code)
    return "nemar.input-digest.v3\n" + "".join(lines[path] for path in sorted(lines))


def sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


ARGS = [
    "--zarr-base",
    z.ORIGIN,
    "--dataset-id",
    z.DATASET,
    "--dataset-version",
    z.VERSION,
    "--source-commit",
    z.SOURCE_COMMIT,
    "--image-digest",
    "sha256:" + "0" * 64,
]


@pytest.fixture(scope="module")
def extended(served):  # noqa: F811
    """The stand-in with more EEG stores in its index: two whose units cannot be a line, one whose
    channel group has another name, one that is listed after the others and has a path before them
    all (and no store behind it), and three whose labels or units the two rules of the digest decide
    (one channel without a label, one in another unit, every unit empty)."""
    base = served.root / z.DATASET / "zarr"
    z._store(base, LINE_FEED, {"eeg_250hz": ("EEG", "u\nV", z._signal(10))})
    z._store(base, CARRIAGE_RETURN, {"eeg_250hz": ("EEG", "u\rV", z._signal(11))})
    z._store(base, OTHER_GROUP, {GROUP: ("EEG", "uV", z._signal(12))})
    for path, seed, unit, labels, units in (
        (PARTLY_LABELED, 13, "uV", ("", *z.LABELS[1:]), None),
        (MIXED_UNITS, 14, "uV", None, ("uV",) * (z.N_CHANNELS - 1) + ("mV",)),
        (EMPTY_UNIT, 15, "", None, None),
    ):
        root = zarr.create_group(store=LocalStore(base / z.zarr_name(path)), overwrite=True)
        data = z._signal(seed)
        z.write_group(
            root, "eeg_250hz", modality="EEG", unit=unit, data=data, labels=labels, units=units
        )
    document = z.index_document()
    eeg = z.group_entry("eeg_250hz", "EEG", z.RATE, z.N_CHANNELS, z.N_SAMPLES)
    named = z.group_entry(GROUP, "EEG", z.RATE, z.N_CHANNELS, z.N_SAMPLES)
    for path, group in (
        (LINE_FEED, eeg),
        (CARRIAGE_RETURN, eeg),
        (OTHER_GROUP, named),
        (EARLY_MISSING, eeg),
        (PARTLY_LABELED, eeg),
        (MIXED_UNITS, eeg),
        (EMPTY_UNIT, eeg),
        (NO_DIRECTORY, eeg),
    ):
        document["stores"].append({"path": path, "zarr": z.zarr_name(path), "groups": [group]})
    document["store_count"] = len(document["stores"])
    body = z.index_bytes(document)
    (base / "index.json").write_bytes(body)
    served.index_bytes = body
    served.index_sha256 = hashlib.sha256(body).hexdigest()
    return served


def run(extended, out, *recordings):
    stand_in = z.StandIn(extended.port)
    extended.requested.clear()
    extended.policy = z.default_policy
    patch = pytest.MonkeyPatch()
    patch.setattr(zarr_input, "fetch_https", stand_in.fetch)
    patch.setattr(zarr_hosts, "fence", contextlib.nullcontext)
    arguments = [a for path in recordings for a in ("--recording", path)]
    captured = stdlib_io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            code = command.main(
                ["run", "nemar-floor", "--input", "zarr", "--out", str(out), *ARGS, *arguments]
            )
    finally:
        patch.undo()
    rows = (out / "desc-nemarfloor_recordings.tsv").read_text().splitlines()
    names = rows[0].split("\t")
    table = {r.split("\t")[0]: dict(zip(names, r.split("\t"), strict=True)) for r in rows[1:]}
    return code, z.dataset_input(out, "nemarfloor"), table


def test_a_unit_that_cannot_be_a_line_fails_the_store_and_is_never_guessed(extended, tmp_path):
    code, nemar, table = run(
        extended, tmp_path / "o", LINE_FEED, CARRIAGE_RETURN, z.MISSING, EARLY_MISSING
    )
    assert code == 4  # none succeeded; the record is written
    for path in (LINE_FEED, CARRIAGE_RETURN):
        row = table[path]
        assert (row["status"], row["code"], row["step"], row["detail"]) == (
            "failed",
            "convert_failed",
            "load",
            "undigestable_metadata",
        )
    # nothing was digested, so no store has a content row: each is an unread row with its group and
    # the code of its row, and the digest is of those rows alone
    assert nemar["stores_content"] == []
    assert nemar["stores_unread_rows"] == [
        {"path": EARLY_MISSING, "group": "eeg_250hz", "code": "read_failed"},
        {"path": z.MISSING, "group": "eeg_250hz", "code": "read_failed"},
        {"path": LINE_FEED, "group": "eeg_250hz", "code": "convert_failed"},
        {"path": CARRIAGE_RETURN, "group": "eeg_250hz", "code": "convert_failed"},
    ]
    # the group is the index's (every one of these is eeg_250hz) and the code is the table's
    unread = {
        path: ("eeg_250hz", table[path]["code"])
        for path in (LINE_FEED, CARRIAGE_RETURN, z.MISSING, EARLY_MISSING)
    }
    assert nemar["input_digest"] == sha(v3_text({}, unread))
    assert nemar["input_digest"] != EMPTY_V2_DIGEST


def test_the_stores_not_read_are_listed_in_path_order_and_not_in_the_indexs(extended, tmp_path):
    _, nemar, _ = run(
        extended, tmp_path / "o", LINE_FEED, CARRIAGE_RETURN, z.MISSING, EARLY_MISSING
    )
    # the scope is in the index's order, which lists the store with the first path last, so the order
    # of `stores_unread` is the sorting's and not the index's
    assert nemar["stores"] == [z.MISSING, LINE_FEED, CARRIAGE_RETURN, EARLY_MISSING]
    assert nemar["stores_unread"] == [EARLY_MISSING, z.MISSING, LINE_FEED, CARRIAGE_RETURN]
    assert nemar["stores_unread"] == sorted(nemar["stores_unread"])


def test_the_stores_that_can_be_digested_still_are_beside_one_that_cannot(extended, tmp_path):
    code, nemar, table = run(extended, tmp_path / "o", z.EEG_ONE, LINE_FEED, z.BAD_UNIT)
    assert code == 0
    assert table[z.EEG_ONE]["status"] == "succeeded"
    assert table[LINE_FEED]["detail"] == "undigestable_metadata"
    # a store the floor could not use is still a store that was read in full
    assert [row["path"] for row in nemar["stores_content"]] == [z.EEG_ONE, z.BAD_UNIT]
    assert nemar["stores_unread"] == [LINE_FEED]
    assert nemar["stores_unread_rows"] == [
        {"path": LINE_FEED, "group": "eeg_250hz", "code": "convert_failed"}
    ]
    read = {
        row["path"]: (row["group"], row["content_sha256"], row["locations"])
        for row in nemar["stores_content"]
    }
    assert nemar["input_digest"] == sha(v3_text(read, {LINE_FEED: ("eeg_250hz", "convert_failed")}))
    assert nemar["input_digest"] == zarr_input.input_digest_v3(
        nemar["stores_content"], nemar["stores_unread_rows"]
    )


def test_a_record_names_the_group_that_was_read_whatever_it_is_called(extended, tmp_path):
    out = tmp_path / "o"
    code, nemar, table = run(extended, out, OTHER_GROUP, z.EEG_ONE)
    assert code == 0
    assert (table[OTHER_GROUP]["status"], table[z.EEG_ONE]["status"]) == ("succeeded", "succeeded")
    content = {row["path"]: row for row in nemar["stores_content"]}
    digest = z.reference_content_sha256(12, "uV")
    assert content[OTHER_GROUP] == {
        "path": OTHER_GROUP,
        "group": GROUP,
        "content_sha256": digest,
        "locations": z.reference_locations_sha256(),
    }
    assert content[z.EEG_ONE]["group"] == "eeg_250hz"  # and a store beside it keeps its own name
    # the group is a field of the input digest's line, so it is part of what a derivative is keyed on
    bare = z.reference_locations_sha256()
    rows = v3_text(
        {
            path: (row["group"], row["content_sha256"], row["locations"])
            for path, row in content.items()
        },
        {},
    )
    assert nemar["stores_unread_rows"] == []
    assert nemar["input_digest"] == sha(rows)
    assert "{}\t{}\t{}\t{}\n".format(OTHER_GROUP, GROUP, digest, bare) in rows
    record = json.loads(
        (out / "sub-12/eeg/sub-12_task-rest_desc-nemarfloor_signalJourney.json").read_text()
    )
    mine = record["extensions"]["nemar"]["input"]
    assert (mine["group"], mine["content_sha256"]) == (GROUP, digest)
    assert mine["locations"] == z.reference_locations_sha256()


def test_a_store_that_states_labels_or_units_for_some_channels_only_is_digested_by_the_two_rules(
    extended, tmp_path
):
    """Labels are all or none and the unit is shared or none, as the recipe reads them through
    eegprep-lean: a store with one channel unlabeled has bare ``label`` lines whatever the others are
    called, one with two units has no unit, and an empty unit is no unit and not ``unit`` and a space."""
    _, nemar, _ = run(extended, tmp_path / "o", PARTLY_LABELED, MIXED_UNITS, EMPTY_UNIT)
    content = {row["path"]: row["content_sha256"] for row in nemar["stores_content"]}
    assert content == {
        PARTLY_LABELED: z.reference_content_sha256(13, "uV", labels=None),
        MIXED_UNITS: z.reference_content_sha256(14, None),
        EMPTY_UNIT: z.reference_content_sha256(15, None),
    }
    # and each is another digest than the one the same values would have with the text left in
    assert content[PARTLY_LABELED] != z.reference_content_sha256(13, "uV")
    assert content[MIXED_UNITS] != z.reference_content_sha256(14, "uV")
    assert content[EMPTY_UNIT] != z.reference_content_sha256(15, "")  # `unit ` and a space


def test_a_store_whose_products_cannot_be_named_is_an_unsupported_format_unread_row(
    extended, tmp_path
):
    """An EEG store with no directory in its path is a skipped row (``unsupported_format``) and is
    never loaded: its unread row takes its code from the table and its group from the index."""
    code, nemar, table = run(extended, tmp_path / "o", z.EEG_ONE, NO_DIRECTORY)
    assert code == 0
    assert (table[NO_DIRECTORY]["status"], table[NO_DIRECTORY]["code"]) == (
        "skipped",
        "unsupported_format",
    )
    assert nemar["stores_unread_rows"] == [
        {"path": NO_DIRECTORY, "group": "eeg_250hz", "code": "unsupported_format"}
    ]
    (row,) = nemar["stores_content"]
    read = {row["path"]: (row["group"], row["content_sha256"], row["locations"])}
    unread = {NO_DIRECTORY: ("eeg_250hz", "unsupported_format")}
    assert nemar["input_digest"] == sha(v3_text(read, unread))
