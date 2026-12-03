"""The stored derivative files the Worker staged (``derivative_inputs`` of ``nemar.launch-spec.v3``,
nemar-cli ADR 0148).

The real launcher, end to end against the stand-in compute routes and the stand-in runtime: for each
entry it asks the derivative input route with the job token and ``{sha256}``, downloads the presigned
address, checks the size and SHA-256 the specification names, places the file read-only in read-only
directories and binds them read-only at ``/data/derived``, where the job reads each file at
``/data/derived/<recipe>/<path>``, the path the Worker wrote in the arguments. Any failure ends the job
``dataset_fetch_failed`` before the container runs, with a fixed word; two entries naming one file are
refused before anything is fetched.
"""

from __future__ import annotations

import json

import pytest
from harness import JOB_ID, TOKEN, encode_spec, make_bundle, sha256_hex
from nemar_launch import codes, derivative_input, run, serving_index, spec, stage
from nemar_launch.provenance import Log
from test_golden import GOLDEN_SHA256, GOLDEN_TEXT
from test_serving_index import INDEX
from test_serving_index import staged as staged_index

FLOOR = "nemar-floor"
NAME = "desc-nemarfloor_decisions.json"
KEY = "c" * 64
DECISIONS = (
    json.dumps({"format": "nemar.floor-decisions.v1", "recordings": [{"path": "sub-01"}]}, indent=2)
    + "\n"
).encode("ascii")
PATH = "/data/derived/{}/{}".format(FLOOR, NAME)
FLAG = "--floor-decisions"
ROUTE = "/compute/jobs/{}/derivative-input".format(JOB_ID)

# The job copies the file to its outputs, and then tries to change it in place and to add a file beside
# it and beside its recipe's directory: all three must fail, because the copy and both directories are
# read-only.
COPY = (
    'cat "$2" > "$NEMAR_OUT/decisions.copy"\n'
    'if echo x >> "$2" 2>/dev/null; then echo writable > "$NEMAR_OUT/file.state"; '
    'else echo read-only > "$NEMAR_OUT/file.state"; fi\n'
    'if touch "$(dirname "$2")/new" 2>/dev/null; then echo writable > "$NEMAR_OUT/dir.state"; '
    'else echo read-only > "$NEMAR_OUT/dir.state"; fi\n'
    'if touch "$(dirname "$(dirname "$2")")/new" 2>/dev/null; then '
    'echo writable > "$NEMAR_OUT/root.state"; else echo read-only > "$NEMAR_OUT/root.state"; fi\n'
)


def entry(rig, data: bytes = DECISIONS, **override) -> dict:
    """One ``derivative_inputs`` entry whose staged copy (served under the entry's SHA-256) is ``data``."""
    item = {"recipe": FLOOR, "key": KEY, "path": NAME, "sha256": sha256_hex(DECISIONS)}
    item["size"] = len(DECISIONS)
    item.update(override)
    rig.callbacks.derivative_inputs[item["sha256"]] = data
    return item


def derived_spec(rig, script: str = COPY, **overrides):
    overrides.setdefault("args", [FLAG, PATH])
    return rig.script_spec(script, **overrides)


def bind_arguments(rig) -> list:
    argv = rig.runtime_calls()[0]["argv"]
    return [argv[i + 1] for i, item in enumerate(argv) if item == "--bind"]


def test_the_constants_are_the_contract_path_and_bound():
    assert codes.CONTAINER_DERIVED == "/data/derived"
    assert derivative_input.container_path({"recipe": FLOOR, "path": NAME}) == PATH
    member = spec.load_schema()["properties"]["derivative_inputs"]
    assert member["items"]["properties"]["size"]["maximum"] == codes.DERIVATIVE_INPUT_MAX_BYTES
    assert codes.DERIVATIVE_INPUT_MAX_BYTES == 256 * 1024 * 1024
    assert (member["minItems"], member["maxItems"]) == (1, 4)


def test_the_staged_file_is_fetched_with_the_token_checked_and_read_only_at_its_path(rig):
    item = entry(rig)
    launch = rig.launch(derived_spec(rig, derivative_inputs=[item]))
    assert launch.exit == 0, launch.log
    posts = [r for r in rig.server.requests if r.path == ROUTE]
    assert [r.method for r in posts] == ["POST"]
    assert posts[0].headers["x-compute-job-token"] == TOKEN
    assert posts[0].json() == {
        "sha256": item["sha256"]
    }  # the closed request: the digest, nothing else
    assert not spec.validate(posts[0].json(), spec.schema_def("derivative_input_request"))
    gets = [r for r in rig.server.requests if r.path.startswith("/s3/derivative-input/")]
    assert len(gets) == 1
    assert "x-compute-job-token" not in gets[0].headers
    outputs = rig.out / "work" / "outputs"
    assert (outputs / "decisions.copy").read_bytes() == DECISIONS
    assert (outputs / "file.state").read_text() == "read-only\n"
    assert (outputs / "dir.state").read_text() == "read-only\n"
    assert (outputs / "root.state").read_text() == "read-only\n"
    assert (
        "derivative input {}/{}: {} bytes, sha256 verified".format(FLOOR, NAME, len(DECISIONS))
        in launch.log
    )


def test_the_launcher_passes_the_specifications_arguments_and_invents_none(rig):
    """The Worker writes ``--floor-decisions <path>`` in ``args``; the launcher adds nothing of its
    own, so a specification that names the file in no argument runs with exactly its arguments."""
    launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig)]))
    assert launch.exit == 0, launch.log
    argv = rig.runtime_calls()[0]["argv"]
    assert argv[-4:] == ["sh", "/code/run.sh", FLAG, PATH]
    assert argv.count(FLAG) == 1
    rig.reset_out()
    plain = derived_spec(rig, script='echo ok > "$NEMAR_OUT/ok"\n', args=["--other"])
    plain["derivative_inputs"] = [entry(rig)]
    launch = rig.launch(plain)
    assert launch.exit == 0, launch.log
    argv = rig.runtime_calls()[-1]["argv"]
    assert FLAG not in argv
    assert argv[-1] == "--other"
    assert not any("/data/derived/" in a for a in argv if not a.endswith(":/data/derived:ro"))


def test_two_files_are_each_fetched_by_their_own_digest_and_placed_at_their_own_path(rig):
    other = b'{"other": true}\n'
    first = entry(rig)
    second = entry(rig, data=other, path="desc-nemarfloor_extra.json", sha256=sha256_hex(other))
    second["size"] = len(other)
    script = 'cat "$1" > "$NEMAR_OUT/one"\ncat "$2" > "$NEMAR_OUT/two"\n'
    paths = [derivative_input.container_path(e) for e in (first, second)]
    launch = rig.launch(derived_spec(rig, script, derivative_inputs=[first, second], args=paths))
    assert launch.exit == 0, launch.log
    bodies = [r.json() for r in rig.server.requests if r.path == ROUTE]
    assert bodies == [{"sha256": first["sha256"]}, {"sha256": second["sha256"]}]
    outputs = rig.out / "work" / "outputs"
    assert (outputs / "one").read_bytes() == DECISIONS
    assert (outputs / "two").read_bytes() == other
    assert len([b for b in bind_arguments(rig) if b.endswith(":/data/derived:ro")]) == 1


def test_the_directory_is_bound_read_only_once_after_the_serving_index(rig):
    launch = rig.launch(
        derived_spec(rig, serving_index=staged_index(rig), derivative_inputs=[entry(rig)])
    )
    assert launch.exit == 0, launch.log
    binds = bind_arguments(rig)
    derived = [b for b in binds if b.split(":")[1] == codes.CONTAINER_DERIVED]
    assert len(derived) == 1
    source, dest, mode = derived[0].split(":")
    assert (dest, mode) == ("/data/derived", "ro")
    assert source.startswith(str(rig.scratch))  # node-local scratch, never the archived directory
    assert str(rig.out) not in source
    index = [b for b in binds if b.split(":")[1] == codes.CONTAINER_SERVING_INDEX]
    # the last directory bind; only the host's resolver file follows it (test_resolv_bind.py)
    assert binds[-3:] == [index[0], derived[0], "/etc/resolv.conf:/etc/resolv.conf:ro"]
    events = [
        e for e in rig.callbacks.events if e in ("bundle", "serving-index", "derivative-input")
    ]
    assert events == ["bundle", "serving-index", "derivative-input"]


def test_the_bind_table_is_exactly_this(rig):
    """The golden bind table with every optional directory (``run.build_binds``), for a parsed
    specification with two datasets."""
    datasets = [{"id": "nm000104", "version": "v1.0.2"}, {"id": "nm000105", "version": "latest"}]
    job = spec.parse_text(json.dumps(rig.spec(command=["true"], datasets=datasets)).encode("ascii"))
    staged = [stage.Staged({}, "/scratch/d1"), stage.Staged({}, "/scratch/d2")]
    binds = run.build_binds(
        job,
        "/out/work",
        "/scratch/tmp",
        "/scratch/code",
        staged,
        "/scratch/serving-index",
        "/scratch/derived",
    )
    assert binds == [
        run.Bind("/out/work", "/work", False),
        run.Bind("/scratch/tmp", "/tmp", False),
        run.Bind("/scratch/code", "/code", True),
        run.Bind("/scratch/d1", "/data/nm000104", True),
        run.Bind("/scratch/d2", "/data/nm000105", True),
        run.Bind("/scratch/serving-index", "/data/serving-index", True),
        run.Bind("/scratch/derived", "/data/derived", True),
    ]
    assert run.build_binds(job, "/out/work", "/scratch/tmp", None, [], None, None) == binds[:2]


def test_a_specification_without_the_member_asks_nothing_and_binds_nothing(rig):
    launch = rig.launch(derived_spec(rig, script='echo ok > "$NEMAR_OUT/ok"\n', args=[]))
    assert launch.exit == 0, launch.log
    assert not [r for r in rig.server.requests if "derivative-input" in r.path]
    assert not any("/data/derived" in b for b in bind_arguments(rig))


def test_a_digest_mismatch_fails_closed_before_the_container_runs(rig):
    other = DECISIONS.replace(b"sub-01", b"sub-02")
    assert len(other) == len(DECISIONS)
    launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig, data=other)]))
    assert launch.exit == 11
    assert launch.result["failure_code"] == "dataset_fetch_failed"
    assert launch.result["detail"] == "derivative_input_mismatch"
    assert rig.runtime_calls() == []


def test_a_size_mismatch_fails_closed(rig):
    for size in (len(DECISIONS) - 1, len(DECISIONS) + 1):
        rig.reset_out()
        launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig, size=size)]))
        assert launch.exit == 11, size
        assert launch.result["detail"] == "derivative_input_mismatch"
    assert rig.runtime_calls() == []


def test_a_mismatch_of_the_second_file_still_fails_the_job(rig):
    first = entry(rig)
    second = entry(rig, path="desc-nemarfloor_extra.json", sha256="d" * 64)
    launch = rig.launch(derived_spec(rig, derivative_inputs=[first, second]))
    assert (launch.exit, launch.result["detail"]) == (11, "derivative_input_mismatch")
    assert rig.runtime_calls() == []


def test_two_entries_naming_one_file_are_refused_before_anything_is_fetched(rig):
    item = entry(rig)
    twin = dict(item, key="e" * 64, sha256="f" * 64)  # another copy, the same recipe and path
    launch = rig.launch(derived_spec(rig, derivative_inputs=[item, twin]))
    assert (launch.exit, launch.result["failure_code"]) == (13, "runtime_error")
    assert launch.result["detail"] == "invalid_spec"
    assert not [r for r in rig.server.requests if "derivative-input" in r.path]
    assert rig.runtime_calls() == []


def test_the_reader_rule_is_the_recipe_and_the_path_together(rig):
    item = {"recipe": FLOOR, "key": KEY, "path": NAME, "sha256": "a" * 64, "size": 1}
    document = rig.spec(command=["true"], derivative_inputs=[item, dict(item)])
    assert not spec.validate(document, spec.load_schema())  # the schema cannot state the rule
    with pytest.raises(spec.SpecError) as refused:
        spec.parse_text(json.dumps(document).encode("ascii"))
    assert refused.value.detail == "invalid_spec"
    # one path under two recipes, or two paths under one recipe, are two places
    other_recipe = dict(item, recipe="nemar-other")
    other_path = dict(item, path="other.json")
    for pair in ([item, other_recipe], [item, other_path]):
        parsed = spec.parse_text(json.dumps(dict(document, derivative_inputs=pair)).encode("ascii"))
        assert parsed.derivative_inputs == pair
    assert derivative_input.repeated([item, other_recipe, other_path]) == -1
    assert derivative_input.repeated([item, other_recipe, dict(item)]) == 2


def test_a_route_refusal_fails_closed_and_is_not_retried(rig):
    rig.callbacks.derivative_input_refusal = (404, "derivative_input_not_found")
    launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig)]))
    assert launch.exit == 11
    assert launch.result["failure_code"] == "dataset_fetch_failed"
    assert launch.result["detail"] == "fetch_failed"
    assert "derivative_input_not_found" in launch.log
    assert rig.server.count("POST", ROUTE) == 1
    assert rig.server.count("GET", "/s3/derivative-input/") == 0
    assert rig.runtime_calls() == []


def test_an_expired_address_fails_closed(rig):
    rig.callbacks.derivative_input_get_status = 403  # what object storage answers once it expired
    launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig)]))
    assert launch.exit == 11
    assert launch.result["failure_code"] == "dataset_fetch_failed"
    assert launch.result["detail"] == "fetch_failed"
    assert "http_403" in launch.log
    assert rig.runtime_calls() == []


def test_an_address_that_is_gone_fails_closed(rig):
    item = entry(rig)
    rig.callbacks.derivative_inputs.clear()  # the route signs, the object is not there
    rig.callbacks.derivative_inputs[item["sha256"]] = DECISIONS
    rig.callbacks.derivative_input_response_override = {
        "url": "{}/s3/derivative-input/{}?x=1".format(rig.server.base_url, "0" * 64),
        "expires_at": "2026-12-01T12:00:00Z",
    }
    launch = rig.launch(derived_spec(rig, derivative_inputs=[item]))
    assert (launch.exit, launch.result["detail"]) == (11, "fetch_failed")
    assert rig.runtime_calls() == []


def test_an_answer_of_the_wrong_shape_or_a_plain_address_fails_closed(rig):
    for answer in (
        {"url": 7, "expires_at": "2026-12-01T12:00:00Z"},
        {"expires_at": "2026-12-01T12:00:00Z"},
        {"url": "ftp://example.test/d.json", "expires_at": "2026-12-01T12:00:00Z"},
        {"url": "http://example.test/d.json", "expires_at": "2026-12-01T12:00:00Z"},
    ):
        rig.reset_out()
        rig.callbacks.derivative_input_response_override = answer
        launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig)]))
        assert launch.exit == 11, answer
        assert launch.result["detail"] == "bad_response", answer
    assert rig.runtime_calls() == []


def test_the_token_and_the_address_never_reach_the_launcher_files(rig):
    launch = rig.launch(derived_spec(rig, derivative_inputs=[entry(rig)]))
    assert launch.exit == 0, launch.log
    text = launch.launcher_text()
    assert TOKEN not in text
    assert "X-Amz-Signature" not in text


def test_the_detail_is_declared_and_the_platforms():
    assert "derivative_input_mismatch" in codes.LAUNCHER_DETAILS["dataset_fetch_failed"]
    assert "derivative_input_mismatch" in codes.PLATFORM_LAUNCHER_DETAILS


@pytest.mark.parametrize(
    "bad",
    [
        {"path": "sub/x.json"},  # one segment at the root of the product
        {"path": ".."},
        {"path": ".hidden"},
        {"recipe": "Nemar-Floor"},
        {"key": "C" * 64},
        {"size": 0},
        {"size": 256 * 1024 * 1024 + 1},
        {"extra": 1},  # each entry is closed
    ],
)
def test_an_entry_the_schema_refuses_is_invalid_spec(rig, bad):
    item = {"recipe": FLOOR, "key": KEY, "path": NAME, "sha256": "a" * 64, "size": 1}
    item.update(bad)
    document = rig.spec(command=["true"], derivative_inputs=[item])
    with pytest.raises(spec.SpecError) as refused:
        spec.parse_text(json.dumps(document).encode("ascii"))
    assert refused.value.detail == "invalid_spec"


def test_at_most_four_entries_and_never_an_empty_list(rig):
    def item(i: int) -> dict:
        return {"recipe": FLOOR, "key": KEY, "path": "f{}.json".format(i), "sha256": "a" * 64}

    four = [dict(item(i), size=1) for i in range(4)]
    document = rig.spec(command=["true"], derivative_inputs=four)
    assert spec.parse_text(json.dumps(document).encode("ascii")).derivative_inputs == four
    for entries in ([], [*four, dict(item(4), size=1)]):
        document = rig.spec(command=["true"], derivative_inputs=entries)
        with pytest.raises(spec.SpecError):
            spec.parse_text(json.dumps(document).encode("ascii"))


def test_a_version_2_document_is_read_unchanged():
    """Every version 2 document is a version 3 document with the same bytes: the golden text parses,
    its digest is the same, and it has no derivative inputs."""
    parsed = spec.parse_text(GOLDEN_TEXT.encode("ascii"))
    assert parsed.digest == GOLDEN_SHA256 == sha256_hex(GOLDEN_TEXT.encode("ascii"))
    assert parsed.derivative_inputs == []
    assert parsed.serving_index is None


def test_a_version_2_document_with_a_serving_index_runs_as_before(rig):
    document = rig.spec(
        command=["true"], serving_index={"sha256": sha256_hex(INDEX), "size": len(INDEX)}
    )
    rig.callbacks.serving_index_bytes = INDEX
    parsed = spec.parse(encode_spec(document))
    assert parsed.derivative_inputs == []
    launch = rig.launch(document)
    assert launch.exit == 0, launch.log
    assert not [r for r in rig.server.requests if "derivative-input" in r.path]


def test_a_bundle_job_fetches_its_bundle_then_the_index_then_the_files(rig):
    bundle = rig.set_bundle(make_bundle({"run.sh": "#!/bin/sh\n" + COPY}, ("run.sh",)))
    document = rig.spec(
        command=["sh", "/code/run.sh"],
        bundle=bundle,
        args=[FLAG, PATH],
        serving_index=staged_index(rig),
        derivative_inputs=[entry(rig)],
    )
    launch = rig.launch(document)
    assert launch.exit == 0, launch.log
    events = [
        e for e in rig.callbacks.events if e in ("bundle", "serving-index", "derivative-input")
    ]
    assert events == ["bundle", "serving-index", "derivative-input"]


@pytest.mark.apptainer
def test_under_a_real_runtime_the_job_reads_the_copy_and_cannot_change_it(real_rig):
    """The bind under Apptainer itself (skipped where there is none; required in CI)."""
    launch = real_rig.launch(derived_spec(real_rig, derivative_inputs=[entry(real_rig)]))
    assert launch.exit == 0, launch.log
    outputs = real_rig.out / "work" / "outputs"
    assert (outputs / "decisions.copy").read_bytes() == DECISIONS
    assert (outputs / "file.state").read_text() == "read-only\n"
    assert (outputs / "dir.state").read_text() == "read-only\n"
    assert (outputs / "root.state").read_text() == "read-only\n"


# ---- what a refusal leaves in scratch, and the path rules again ---------------------------------------


def parsed(rig, **overrides) -> spec.Spec:
    return spec.parse_text(json.dumps(rig.spec(command=["true"], **overrides)).encode("ascii"))


def no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
def scratch(tmp_path):
    """An empty scratch directory of its own (the rig keeps its files in ``tmp_path``)."""
    made = tmp_path / "staging-scratch"
    made.mkdir()
    return made


def test_a_route_refusal_creates_no_directory_for_either_staged_file(rig, scratch):
    """The directory is made only once the route answered with an https address (v0.1.5's order for
    the serving index, kept, and the same for the derivative files)."""
    job = parsed(rig, serving_index=staged_index(rig), derivative_inputs=[entry(rig)])
    rig.callbacks.serving_index_refusal = (404, "job_not_found")
    rig.callbacks.derivative_input_refusal = (404, "derivative_input_not_found")
    for fetch, name in (
        (serving_index.fetch, codes.SERVING_INDEX_DIR_NAME),
        (derivative_input.fetch, codes.DERIVATIVE_INPUT_DIR_NAME),
    ):
        with pytest.raises(codes.Failure) as refused:
            fetch(job, str(scratch), sleep=no_sleep, log=Log(None))
        assert (refused.value.code, refused.value.detail) == (
            "dataset_fetch_failed",
            "fetch_failed",
        )
        assert not (scratch / name).exists(), name
    rig.callbacks.serving_index_refusal = rig.callbacks.derivative_input_refusal = None
    rig.callbacks.serving_index_response_override = {"url": "ftp://x/y", "expires_at": "x"}
    rig.callbacks.derivative_input_response_override = {
        "url": "http://example.test/d.json",
        "expires_at": "2026-12-01T12:00:00Z",
    }
    for fetch, name in (
        (serving_index.fetch, codes.SERVING_INDEX_DIR_NAME),
        (derivative_input.fetch, codes.DERIVATIVE_INPUT_DIR_NAME),
    ):
        with pytest.raises(codes.Failure) as refused:
            fetch(job, str(scratch), sleep=no_sleep, log=Log(None))
        assert refused.value.detail == "bad_response"
        assert not (scratch / name).exists(), name


def test_a_mismatch_of_the_second_file_leaves_the_first_in_place_and_no_third_directory(
    rig, scratch
):
    first = entry(rig)
    second = entry(rig, recipe="nemar-other", sha256="d" * 64)
    job = parsed(rig, derivative_inputs=[first, second])
    with pytest.raises(codes.Failure) as refused:
        derivative_input.fetch(job, str(scratch), sleep=no_sleep, log=Log(None))
    assert refused.value.detail == "derivative_input_mismatch"
    root = scratch / codes.DERIVATIVE_INPUT_DIR_NAME
    assert (root / FLOOR / NAME).read_bytes() == DECISIONS
    assert sorted(p.name for p in root.iterdir()) == [FLOOR, "nemar-other"]
    assert not (root / "nemar-other" / NAME).exists()  # a failed download leaves no partial file


@pytest.mark.parametrize(
    "bad",
    [{"recipe": ".."}, {"recipe": "a/b"}, {"path": ".."}, {"path": "a/b"}, {"path": "x\n"}],
)
def test_a_name_that_bypassed_the_parser_is_refused_before_any_path_is_joined(rig, scratch, bad):
    job = parsed(rig, derivative_inputs=[entry(rig)])
    job.derivative_inputs[0].update(bad)  # as a caller that skipped spec.parse_text could
    with pytest.raises(codes.Failure) as refused:
        derivative_input.fetch(job, str(scratch), sleep=no_sleep, log=Log(None))
    assert (refused.value.code, refused.value.detail) == ("runtime_error", "invalid_spec")
    assert list(scratch.iterdir()) == []
    assert not [r for r in rig.server.requests if "derivative-input" in r.path]


def test_the_rechecked_patterns_are_the_schemas():
    item = spec.load_schema()["properties"]["derivative_inputs"]["items"]["properties"]
    for name, pattern in (("recipe", derivative_input._RECIPE), ("path", derivative_input._PATH)):
        schema = item[name]["pattern"]
        assert schema.startswith("^")
        assert schema.endswith(r"(?![\s\S])")
        assert pattern.pattern == schema[1 : -len(r"(?![\s\S])")] + r"\Z"
