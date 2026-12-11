"""Test 12: the upload, against the compute-routes and object-storage stand-in."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
from callbacks import CHECKSUM_HEADER, PRESIGN_SIGNATURE, checksum_value
from harness import JOB_ID, TOKEN, wire_encode
from jsonschema import Draft202012Validator
from nemar_launch import __version__, net, upload
from nemar_launch import spec as spec_mod

WRITE = (
    'mkdir -p "$NEMAR_OUT/a/b"\n'
    'printf hello > "$NEMAR_OUT/a/b/c.txt"\n'
    'printf world > "$NEMAR_OUT/d.txt"\n'
    ': > "$NEMAR_OUT/empty"\n'
)
LAUNCHER_KEYS = [
    "launcher/launcher.log",
    "launcher/manifest.json",
    "launcher/provenance.json",
    "launcher/result.json",
]


def uploaded_outputs(rig):
    return {k: v for k, v in rig.callbacks.objects.items() if k.startswith("outputs/")}


def requests_to(rig, suffix):
    return [r for r in rig.server.requests if r.method == "POST" and r.path.endswith(suffix)]


def test_files_arrive_with_the_token_and_complete_is_called_once_and_last(rig):
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert uploaded_outputs(rig) == {
        "outputs/a/b/c.txt": b"hello",
        "outputs/d.txt": b"world",
        "outputs/empty": b"",
    }
    assert sorted(k for k in rig.callbacks.objects if k.startswith("launcher/")) == LAUNCHER_KEYS
    for suffix in ("/bundle", "/outputs", "/outputs/complete"):
        for request in requests_to(rig, suffix):
            assert request.headers["x-compute-job-token"] == TOKEN
    for request in rig.server.requests:
        if request.method == "PUT":
            assert "x-compute-job-token" not in request.headers
    assert len(requests_to(rig, "/outputs/complete")) == 1
    events = rig.callbacks.events
    assert events[-1] == "complete"
    assert events.count("complete") == 1
    puts = [e for e in events if e.startswith("put:")]
    assert puts[-1] == "put:launcher/result.json"
    first_launcher = min(i for i, e in enumerate(puts) if e.startswith("put:launcher/"))
    assert all(e.startswith("put:outputs/") for e in puts[:first_launcher])


def test_the_outputs_request_is_the_schemas_and_its_sizes_are_what_arrives(rig):
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    (body,) = rig.callbacks.outputs_requests
    assert Draft202012Validator(spec_mod.schema_def("outputs_request")).is_valid(body)
    assert body["outputs"] == [
        {"path": p, "size": len(d), "sha256": hashlib.sha256(d).hexdigest()}
        for p, d in (("a/b/c.txt", b"hello"), ("d.txt", b"world"), ("empty", b""))
    ]
    declared = {f["name"]: f["size"] for f in body["launcher"]}
    assert set(declared) == {"result.json", "provenance.json", "manifest.json", "launcher.log"}
    for name, size in declared.items():
        assert len(rig.callbacks.objects["launcher/" + name]) == size
    assert (
        rig.callbacks.objects["launcher/manifest.json"]
        == (launch.out / "launcher" / "manifest.json").read_bytes()
    )


def test_the_log_is_uploaded_as_it_was_when_the_sizes_were_declared(rig):
    launch = rig.launch(rig.script_spec(WRITE))
    uploaded = rig.callbacks.objects["launcher/launcher.log"]
    on_disk = (launch.out / "launcher" / "launcher.log").read_bytes()
    assert on_disk.startswith(uploaded)
    assert len(on_disk) > len(uploaded)  # the upload's own lines came after the declaration


def test_an_expired_address_is_requested_once_more_and_then_works(rig):
    rig.callbacks.expire_urls_once = True
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    first, second = requests_to(rig, "/outputs")
    assert first.body == second.body  # the request is encoded once and sent again as it was
    assert any(e.startswith("put-403:") for e in rig.callbacks.events)
    assert len(uploaded_outputs(rig)) == 3
    assert rig.callbacks.events[-1] == "complete"


def test_an_object_whose_address_expires_twice_is_requested_again_twice_and_succeeds(rig):
    rig.callbacks.put_statuses["outputs/d.txt"] = [403, 403]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert rig.callbacks.objects["outputs/d.txt"] == b"world"
    assert len(requests_to(rig, "/outputs")) == 3  # the plan, and two re-requests
    assert rig.callbacks.events[-1] == "complete"


def test_the_third_expiry_of_one_object_fails_it(rig):
    # An address lives an hour and a large upload can outlive it, so a re-request is allowed per
    # object (twice), not once per run; a third expiry of the same object is the end of it.
    rig.callbacks.put_statuses["outputs/d.txt"] = [403, 403, 403]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert launch.result["detail"] == "upload_failed"
    assert rig.callbacks.events.count("put-403:outputs/d.txt") == 3
    full = [b for b in rig.callbacks.outputs_requests if b["outputs"]]
    assert len(full) == 3  # the plan and two re-requests, never a third
    assert "complete" not in rig.callbacks.events
    assert sorted(k for k in rig.callbacks.objects if k.startswith("launcher/")) == LAUNCHER_KEYS


def test_when_every_put_answers_403_the_run_is_bounded(rig):
    rig.callbacks.put_always[""] = 403  # every key, outputs and launcher files alike
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["detail"] == "upload_failed"
    posts = len(requests_to(rig, "/outputs"))
    # The full upload: the plan plus at most 2 re-requests for the object that fails first; then the
    # launcher-only upload: its own plan plus at most 2. Nothing is uploaded, nothing completes.
    assert posts <= 1 + 2 + 1 + 2
    assert rig.callbacks.objects == {}
    assert "complete" not in rig.callbacks.events
    for key in ("outputs/a/b/c.txt", "outputs/d.txt", "outputs/empty"):
        assert rig.callbacks.events.count("put-403:" + key) <= 3


def test_an_upload_address_that_is_not_https_is_refused_before_any_put(rig):
    # 0.0.0.0 is refused at once by a connecting client too, so a missing check cannot hang here.
    rig.callbacks.upload_url_base = "http://0.0.0.0:1"
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert launch.result["detail"] == "bad_response"
    assert rig.callbacks.objects == {}
    assert "not https" in launch.log


def test_a_cap_refusal_still_uploads_the_launcher_files_then_fails(rig):
    rig.callbacks.outputs_refusal = (413, "results_too_large")
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert launch.result["detail"] == "results_too_large"
    assert uploaded_outputs(rig) == {}
    assert sorted(k for k in rig.callbacks.objects if k.startswith("launcher/")) == LAUNCHER_KEYS
    assert "complete" not in rig.callbacks.events
    first, second = rig.callbacks.outputs_requests
    assert first["outputs"]
    assert second["outputs"] == []
    uploaded_result = rig.callbacks.objects["launcher/result.json"]
    assert b'"result_upload_failed"' in uploaded_result
    assert b'"results_too_large"' in uploaded_result
    assert len(uploaded_result) == {f["name"]: f["size"] for f in second["launcher"]}["result.json"]


def test_a_quota_refusal_carries_its_own_word_as_the_detail(rig):
    rig.callbacks.outputs_refusal = (409, "results_quota_exceeded")
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["detail"] == "results_quota_exceeded"


def test_a_put_5xx_past_the_retries_exits_16_after_three_attempts(rig):
    rig.callbacks.put_always["outputs/d.txt"] = 503
    delays = []
    launch = rig.launch(rig.script_spec(WRITE), sleep=delays.append)
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert rig.callbacks.events.count("put-503:outputs/d.txt") == 3
    assert "complete" not in rig.callbacks.events
    assert sorted(k for k in rig.callbacks.objects if k.startswith("launcher/")) == LAUNCHER_KEYS
    assert all(0 <= d <= 30 for d in delays)


def test_a_put_that_fails_twice_then_works_is_retried(rig):
    rig.callbacks.put_statuses["outputs/d.txt"] = [500, 502]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert rig.callbacks.objects["outputs/d.txt"] == b"world"


def test_an_earlier_runtime_error_stays_when_the_upload_fails_too(rig):
    rig.callbacks.put_always["outputs/d.txt"] = 503
    launch = rig.launch(rig.script_spec(WRITE + "exit 3\n"))
    assert launch.exit == 13
    assert launch.result["failure_code"] == "runtime_error"
    assert launch.result["entry_exit_code"] == 3
    assert "complete" not in rig.callbacks.events
    assert b'"runtime_error"' in rig.callbacks.objects["launcher/result.json"]


def test_a_failed_run_still_uploads_what_it_made_and_completes(rig):
    launch = rig.launch(rig.script_spec(WRITE + "exit 3\n"))
    assert launch.exit == 13
    assert len(uploaded_outputs(rig)) == 3
    assert rig.callbacks.events[-1] == "complete"
    assert b'"runtime_error"' in rig.callbacks.objects["launcher/result.json"]


def test_a_failure_before_the_run_uploads_the_launcher_files(rig):
    spec = rig.script_spec(WRITE)
    spec["bundle"]["sha256"] = "0" * 64
    launch = rig.launch(spec)
    assert launch.exit == 10
    assert sorted(k for k in rig.callbacks.objects if k.startswith("launcher/")) == LAUNCHER_KEYS
    assert b'"code_fetch_failed"' in rig.callbacks.objects["launcher/result.json"]


def test_a_put_redirect_is_not_followed(rig):
    rig.callbacks.put_redirect_to = "/elsewhere"
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert not [r for r in rig.server.requests if r.path == "/elsewhere"]


def test_an_address_missing_from_the_plan_fails_the_upload(rig):
    rig.callbacks.omit_from_plan.add("outputs/d.txt")
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["detail"] == "incomplete_plan"
    assert "complete" not in rig.callbacks.events


def test_a_refused_complete_is_an_upload_failure_with_the_refusals_word(rig):
    rig.callbacks.complete_status = 409
    rig.callbacks.complete_refusal_code = "bad_state"
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["detail"] == "complete_refused"


def test_the_outputs_route_retries_a_503(rig):
    rig.callbacks.outputs_route_statuses = [503]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert len(requests_to(rig, "/outputs")) == 2


def test_an_invalid_specification_makes_no_upload_attempt(rig):
    launch = rig.launch(spec_bytes=wire_encode(b"{}"))  # decodes, and is not a specification
    assert launch.exit == 13
    assert rig.server.requests == []
    assert (launch.out / "launcher" / "result.json").is_file()


def test_the_token_header_is_the_job_token_and_the_path_has_the_job_id(rig):
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0
    assert all(JOB_ID in r.path for r in rig.server.requests if r.path.startswith("/compute/"))
    assert PRESIGN_SIGNATURE not in launch.launcher_text()


# ---- complete may be seen twice -------------------------------------------------------------------


def test_complete_is_retried_on_a_409_results_incomplete(rig):
    rig.callbacks.complete_queue = [(409, "results_incomplete"), (409, "results_incomplete")]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert rig.callbacks.events.count("complete") == 3
    assert rig.callbacks.events[-1] == "complete"


def test_complete_gives_up_after_three_results_incomplete_answers(rig):
    rig.callbacks.complete_queue = [(409, "results_incomplete")] * 3
    delays = []
    launch = rig.launch(rig.script_spec(WRITE), sleep=delays.append)
    assert launch.exit == 16
    assert launch.result["detail"] == "complete_refused"
    assert "results_incomplete" in launch.log
    assert rig.callbacks.events.count("complete") == 3
    assert len(delays) == 2  # backoff between the three attempts
    assert all(0 <= d <= 30 for d in delays)


def test_an_ambiguous_complete_is_retried_so_nemar_may_see_it_twice(rig):
    # The Worker records the call, and the answer never arrives: the launcher cannot know whether
    # `complete` took effect, so it asks again. `complete` is idempotent on NEMAR's side.
    rig.callbacks.complete_queue = [("drop",)]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert rig.callbacks.events.count("complete") == 2


def test_a_503_from_complete_is_retried(rig):
    rig.callbacks.complete_queue = [(503, "bad_state")]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert rig.callbacks.events.count("complete") == 2


def test_other_refusals_of_complete_are_not_retried(rig):
    rig.callbacks.complete_status = 409
    rig.callbacks.complete_refusal_code = "bad_state"
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["detail"] == "complete_refused"
    assert rig.callbacks.events.count("complete") == 1


# ---- the outputs answer is read up to a bound, never cut short -----------------------------------


def outputs_url(rig):
    return "{}/compute/jobs/{}/outputs".format(rig.server.base_url, JOB_ID)


def test_post_json_reads_an_answer_of_exactly_its_limit_and_refuses_one_byte_more(rig):
    answer = b'{"uploads":[]}'
    rig.callbacks.outputs_raw = answer + b" " * 100
    status, parsed = net.post_json(outputs_url(rig), b"{}", TOKEN, response_limit=len(answer) + 100)
    assert (status, parsed) == (200, {"uploads": []})
    with pytest.raises(net.HttpFailure) as info:
        net.post_json(outputs_url(rig), b"{}", TOKEN, response_limit=len(answer) + 99)
    assert (info.value.word, info.value.status, info.value.retryable) == ("too_large", 200, False)


def test_the_outputs_answers_bound_grows_with_the_files():
    assert upload.outputs_response_limit(0) == net.MAX_JSON_RESPONSE
    assert upload.outputs_response_limit(100_004) == net.MAX_JSON_RESPONSE + 100_004 * 8192


def test_an_outputs_answer_over_its_bound_fails_the_upload_as_too_large(rig):
    # Three outputs and the four launcher files: the answer may take 64 MiB and 7 x 8 KiB.
    over = upload.outputs_response_limit(7) + 1
    rig.callbacks.outputs_raw = b'{"uploads":[]}' + b" " * (over - 14)
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert launch.result["detail"] == "fetch_failed"
    assert "too_large" in launch.log
    assert (
        len(requests_to(rig, "/outputs")) == 2
    )  # not retried: the outputs request, then the launcher's own


# ---- the launcher's version and the headers an address signs (card NP3) -------------------------


def checksum_puts(rig):
    """Each PUT's key with the checksum header it carried (None for none), in the order sent."""
    return [
        (key, sent.get(CHECKSUM_HEADER))
        for key, each in rig.callbacks.put_headers.items()
        for sent in each
    ]


def test_every_outputs_request_states_the_launchers_own_version(rig):
    rig.callbacks.outputs_refusal = (
        413,
        "results_too_large",
    )  # the full request, then the launcher's
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    bodies = rig.callbacks.outputs_requests
    assert len(bodies) == 2
    for body in bodies:
        assert body["launcher_version"] == __version__
        assert Draft202012Validator(spec_mod.schema_def("outputs_request")).is_valid(body)


def test_an_answer_that_names_the_checksum_makes_each_put_carry_it(rig):
    rig.callbacks.checksum_from_version = __version__
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert uploaded_outputs(rig) == {
        "outputs/a/b/c.txt": b"hello",
        "outputs/d.txt": b"world",
        "outputs/empty": b"",
    }
    sent = dict(checksum_puts(rig))
    for key, data in uploaded_outputs(rig).items():
        assert sent[key] == checksum_value(hashlib.sha256(data).hexdigest())
    for key in LAUNCHER_KEYS:  # their items named no header, so none is sent
        assert sent[key] is None
    assert rig.callbacks.events[-1] == "complete"


def test_an_answer_that_names_no_header_sends_none(rig):
    # The stand-in offers a checksum only from a version above this launcher's, as the Worker does
    # until CHECKSUM_RUNNER_VERSION is set: the launcher never computes one it was not handed.
    rig.callbacks.checksum_from_version = "999.0.0"
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    puts = checksum_puts(rig)
    assert len(puts) == 7
    assert all(value is None for _key, value in puts)
    assert len(uploaded_outputs(rig)) == 3


def test_an_empty_headers_member_sends_none(rig):
    rig.callbacks.headers_override["outputs/d.txt"] = {}
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert rig.callbacks.put_headers["outputs/d.txt"][0].get(CHECKSUM_HEADER) is None


def test_a_renewed_plan_carries_the_headers_of_its_own_answer(rig):
    # The first answer signs one value for d.txt and its address expires (403); the renewed answer
    # signs another. Each address accepts only what it signed, so the PUT after the 403 must carry
    # the second answer's value: a launcher that kept the first answer's headers is refused again.
    stale = checksum_value(hashlib.sha256(b"stale").hexdigest())
    fresh = checksum_value(hashlib.sha256(b"world").hexdigest())
    rig.callbacks.checksum_from_version = __version__
    rig.callbacks.checksum_override_first["outputs/d.txt"] = hashlib.sha256(b"stale").hexdigest()
    rig.callbacks.put_statuses["outputs/d.txt"] = [403]
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 0, launch.log
    assert len(requests_to(rig, "/outputs")) == 2
    sent = [each.get(CHECKSUM_HEADER) for each in rig.callbacks.put_headers["outputs/d.txt"]]
    assert sent == [stale, fresh]
    assert rig.callbacks.objects["outputs/d.txt"] == b"world"
    assert rig.callbacks.events[-1] == "complete"


def test_a_body_the_signed_checksum_refuses_is_a_failed_file_and_the_upload_fails(rig):
    # The address signs a digest the body does not have: the store enforcing the header answers
    # 400 BadDigest, which fails the file (a 4xx is not retried), so the upload fails as for any
    # failed file, the launcher's own files are still sent and `complete` is never called.
    rig.callbacks.checksum_from_version = __version__
    rig.callbacks.checksum_override["outputs/d.txt"] = hashlib.sha256(b"other").hexdigest()
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert launch.result["detail"] == "upload_failed"
    assert rig.callbacks.events.count("put-400:outputs/d.txt") == 1
    assert "outputs/d.txt" not in rig.callbacks.objects
    assert rig.callbacks.put_headers["outputs/d.txt"][0][CHECKSUM_HEADER] == checksum_value(
        hashlib.sha256(b"other").hexdigest()
    )
    assert "complete" not in rig.callbacks.events
    assert sorted(k for k in rig.callbacks.objects if k.startswith("launcher/")) == LAUNCHER_KEYS


@pytest.mark.parametrize(
    "headers",
    [
        {CHECKSUM_HEADER: "abc\r\nX-Injected: 1"},  # would split the request
        {CHECKSUM_HEADER: ""},
        {CHECKSUM_HEADER: " padded"},
        {"x amz": "value"},  # not a header name
        {"Content-Length": "1"},  # would replace the launcher's own
        {"content-type": "text/plain"},
        {"Host": "elsewhere.example"},
        # hop-by-hop and framing headers would change how the request is carried
        {"Transfer-Encoding": "chunked"},
        {"Connection": "close"},
        {"Keep-Alive": "timeout=5"},
        {"TE": "trailers"},
        {"Trailer": "x-amz-checksum-sha256"},
        {"Upgrade": "h2c"},
        {"Expect": "100-continue"},
        {"Proxy-Authorization": "Basic eA=="},
        {"proxy-connection": "keep-alive"},
        {CHECKSUM_HEADER: "a", CHECKSUM_HEADER.upper(): "b"},  # the same header twice
    ],
)
def test_a_header_the_launcher_cannot_send_as_named_fails_the_answer(rig, headers):
    rig.callbacks.headers_override["outputs/d.txt"] = headers
    launch = rig.launch(rig.script_spec(WRITE))
    assert launch.exit == 16
    assert launch.result["failure_code"] == "result_upload_failed"
    assert launch.result["detail"] == "bad_response"
    assert uploaded_outputs(rig) == {}
    assert not any(k.startswith("outputs/") for k in rig.callbacks.put_headers)
    assert "complete" not in rig.callbacks.events


def test_signed_headers_reads_an_item_as_named():
    value = checksum_value("ab" * 32)
    assert upload.signed_headers({"path": "outputs/x", "url": "u"}) == {}
    assert upload.signed_headers({"headers": {}}) == {}
    assert upload.signed_headers({"headers": {CHECKSUM_HEADER: value}}) == {CHECKSUM_HEADER: value}
    assert upload.signed_headers({"headers": {CHECKSUM_HEADER: "a b"}}) == {CHECKSUM_HEADER: "a b"}
    assert upload.signed_headers({"headers": {"User-Agent": "x"}}) is None
    assert upload.signed_headers({"headers": {CHECKSUM_HEADER: "x" * 1025}}) is None
    assert upload.signed_headers({"headers": {CHECKSUM_HEADER: "x" * 1024}}) is not None


def test_the_launcher_states_at_least_the_version_the_docs_name_as_the_checksum_floor():
    # nemar-cli's CHECKSUM_RUNNER_VERSION is compared with the launcher_version an outputs request
    # states, which is nemar_launch.__version__. The docs name the first launcher that sends the
    # header, the value the constant is set to; every later launcher states at least that.
    docs = (Path(__file__).resolve().parents[2] / "docs" / "launcher.md").read_text(
        encoding="utf-8"
    )
    floor = re.search(r"Launcher (\d+\.\d+\.\d+) is the first that states", docs)
    assert floor is not None, "docs/launcher.md names no checksum floor"
    stated = re.match(r"(\d+)\.(\d+)\.(\d+)", __version__)  # the numeric core; a suffix is ignored
    assert stated is not None
    core = tuple(int(part) for part in stated.groups())
    assert core >= tuple(int(part) for part in floor.group(1).split("."))


# ---- the stand-in refuses what S3 refuses (the oracle of the tests above) -----------------------


def standin_plan(rig, sha256_hex):
    """One outputs answer from the stand-in, offered a checksum, for one output ``f``."""
    rig.callbacks.checksum_from_version = __version__
    body = {
        "launcher_version": __version__,
        "outputs": [{"path": "f", "size": 5, "sha256": sha256_hex}],
        "launcher": [{"name": n, "size": 0} for n in sorted(upload.LAUNCHER_FILES)],
    }
    _status, answer = net.post_json(outputs_url(rig), body, TOKEN)
    (item,) = [u for u in answer["uploads"] if u["path"] == "outputs/f"]
    return item


@pytest.mark.parametrize(
    "case",
    ["unsigned x-amz header", "signed header missing", "signed header changed", "unknown address"],
)
def test_the_standin_refuses_a_put_whose_headers_its_address_did_not_sign(rig, case):
    item = standin_plan(rig, hashlib.sha256(b"hello").hexdigest())
    url, headers = item["url"], dict(item["headers"])
    if case == "unsigned x-amz header":
        headers["x-amz-meta-extra"] = "1"
    elif case == "signed header missing":
        headers = {}
    elif case == "signed header changed":
        headers[CHECKSUM_HEADER] = checksum_value("00" * 32)
    else:
        url = url.replace("nonce=1", "nonce=9")
    with pytest.raises(net.HttpFailure) as info:
        net.put_bytes(url, b"hello", headers)
    assert info.value.status == 403
    assert "outputs/f" not in rig.callbacks.objects
    net.put_bytes(item["url"], b"hello", item["headers"])  # what the address signed is accepted
    assert rig.callbacks.objects["outputs/f"] == b"hello"


def test_the_standin_refuses_a_body_of_another_digest_with_bad_digest(rig):
    item = standin_plan(rig, hashlib.sha256(b"hello").hexdigest())
    with pytest.raises(net.HttpFailure) as info:
        net.put_bytes(item["url"], b"HELLO", item["headers"])
    assert (info.value.status, info.value.retryable) == (400, False)
