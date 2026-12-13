"""A stand-in for NEMAR's compute routes and for object storage, as the launcher uses them.

Routes (the shapes of ``shared/contract/compute-launch.schema.json``, ``$defs`` of the bundle
response, the outputs request and response):

``POST /compute/jobs/<id>/bundle``
    header ``X-Compute-Job-Token`` required; answers ``{url, expires_at}``, a presigned-style GET
    of the job's archive, with an extra key a reader must ignore.
``GET  /s3/bundle/<id>.tar.gz``
    the archive bytes the test supplied, with ``Range`` support.
``POST /compute/jobs/<id>/serving-index``
    header required; answers ``{url, expires_at}``, a presigned-style GET of the serving index the
    test supplied (``serving_index_bytes``), with an extra key a reader must ignore.
``GET  /s3/serving-index/<id>.json``
    those bytes, with ``Range`` support.
``POST /compute/jobs/<id>/derivative-input``
    header required; the body must be the closed ``derivative_input_request`` (``{sha256}``) naming one
    of the staged copies the test supplied (``derivative_inputs``, by SHA-256), else 404
    ``derivative_input_not_found``; answers ``{url, expires_at}``, a presigned-style GET of that copy,
    with an extra key a reader must ignore. The bodies received are kept in ``derivative_input_requests``.
``GET  /s3/derivative-input/<sha256>``
    those bytes, with ``Range`` support; ``derivative_input_get_status`` answers every GET with that
    status instead (403: an address that expired).
``POST /compute/jobs/<id>/outputs``
    header required; the body is the outputs request; answers ``{uploads, expires_at}`` with one
    presigned-style PUT address per requested file, each carrying a signature in its query string.
    With ``checksum_from_version`` set, a request whose ``launcher_version`` is at or above it is
    answered as nemar-cli's Worker answers one (card D2): every output's address signs
    ``x-amz-checksum-sha256``, the base64 of the SHA-256 the request declared (or of
    ``checksum_override``'s digest for that key), and its item names it in ``headers``.
    ``checksum_override_first`` does the same for the first answer only, so a renewed plan signs
    another value. ``headers_override`` replaces an item's ``headers`` member as it is. Each
    answer's addresses carry that answer's own ``nonce`` in their query, and what each address
    signs is recorded by address, as a presigned address fixes what it signs.
``PUT  /s3/jobs/<id>/<outputs|launcher>/<path>``
    stores the body (kept in ``objects``), checks the declared length against the bytes received.
    It checks the signed headers as S3 does: an ``x-amz-`` header the address did not sign, a
    signed one that is missing or has another value, or an address no answer gave is 403
    ``SignatureDoesNotMatch``; then a body whose SHA-256 is not the signed checksum is 400
    ``BadDigest``. An injected status (``put_statuses``, ``expire_urls_once``) is answered before
    either check, as an expired address is. Every PUT's headers are kept in ``put_headers``.
``POST /compute/jobs/<id>/outputs/complete``
    header required; records the call.
``POST /compute/jobs/<id>/progress``
    header required (``job_not_found`` otherwise, as the Worker answers); the body must be the closed
    ``nemar.progress.v1`` object of the pinned schema copy (``invalid_spec`` otherwise); a report sooner
    than ``progress_floor`` seconds after the last accepted one is 429 ``report_too_soon`` with
    ``Retry-After``; ``progress_queue`` answers statuses in order first. Accepted bodies and their
    times are kept in ``progress_reports``.

No response here was recorded from NEMAR's Worker (it does not exist yet); the shapes come from the
contract file. Failure modes are configured on the attributes below. ``events`` is the ordered log
of the meaningful steps, so a test can assert that ``complete`` came last.
"""

from __future__ import annotations

import base64
import hashlib
import threading
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, unquote

from server import Request, Response, StandinServer, parse_range

TOKEN_HEADER = "x-compute-job-token"
# Distinctive strings so a test can grep every log and provenance file for a leak.
PRESIGN_SIGNATURE = "SIGNATURESECRET0123456789abcdef"
PRESIGN_QUERY = "X-Amz-Signature=" + PRESIGN_SIGNATURE + "&X-Amz-Expires=3600"


def _progress_problems(body) -> list:
    """What the pinned progress schema copy refuses in ``body`` (jsonschema: the test oracle)."""
    import json
    from pathlib import Path

    import jsonschema

    root = Path(__file__).resolve().parents[2] / "launcher" / "schema" / "compute-progress.v1.json"
    schema = json.loads(root.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator({**schema, "$ref": "#/$defs/Progress"})
    return [error.message for error in validator.iter_errors(body)]


def _too_soon(headers: dict) -> Response:
    answer = Response.json_body(429, {"error": "too soon", "code": "report_too_soon"})
    answer.headers.update(headers)
    return answer


CHECKSUM_HEADER = "x-amz-checksum-sha256"


def _version_core(version: str) -> tuple[int, ...]:
    """The numbers of a Semantic Versioning version's core, for an at-or-above comparison."""
    return tuple(int(part) for part in version.split("+")[0].split("-")[0].split("."))


def checksum_value(sha256_hex: str) -> str:
    """The value of ``x-amz-checksum-sha256`` for a SHA-256 given as 64 hex digits."""
    return base64.b64encode(bytes.fromhex(sha256_hex)).decode("ascii")


def _expires() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")


class Callbacks:
    def __init__(self, job_id: str, token: str) -> None:
        self.job_id = job_id
        self.token = token
        self.server: StandinServer | None = None
        self.bundle_bytes: bytes = b""
        self.serving_index_bytes: bytes = b""
        self.serving_index_refusal: tuple[int, str] | None = None
        self.serving_index_response_override: dict | None = None
        # the staged derivative copies, by the SHA-256 the request names (the bytes need not match it)
        self.derivative_inputs: dict[str, bytes] = {}
        self.derivative_input_refusal: tuple[int, str] | None = None
        self.derivative_input_response_override: dict | None = None
        self.derivative_input_get_status: int | None = None
        self.derivative_input_requests: list = []
        # failure modes -------------------------------------------------------------------------
        self.bundle_route_statuses: list[int] = []  # answered in order before success
        self.bundle_refusal: tuple[int, str] | None = None
        self.bundle_redirect: str | None = None  # answer 302 to this path on the same server
        self.bundle_response_override: dict | None = None
        self.echo_secrets_in_errors = False  # a hostile route that puts the token in its errors
        self.put_redirect_to: str | None = None  # answer every PUT with a 307 to this path
        self.bundle_get_statuses: list[int] = []
        self.bundle_get_truncate_once = False
        self.bundle_get_redirect: str | None = None  # 302 the presigned GET here (storage)
        self.outputs_refusal: tuple[int, str] | None = None  # refuses a non-empty outputs list
        self.outputs_route_statuses: list[int] = []
        self.put_statuses: dict[str, list[int]] = {}  # key -> statuses answered in order
        self.put_always: dict[str, int] = {}  # key prefix -> status, every time
        self.complete_status: int = 200
        self.complete_refusal_code: str | None = None
        # answered in order before the normal answer: ("drop",) closes the connection after the
        # request was recorded (an ambiguous outcome), (409, "results_incomplete") refuses
        self.complete_queue: list[tuple] = []
        # seconds every PUT takes, so a test can signal the launcher mid-upload
        self.put_delay = 0.0
        self.puts_in_flight = 0
        self.omit_from_plan: set[str] = set()
        self.upload_url_base: str | None = None  # give every upload address this base instead
        self.outputs_raw: bytes | None = None  # answer the outputs route with exactly these bytes
        self.expire_urls_once = False  # first PUT of the run answers 403
        # signed checksums (card D2): offered to a launcher_version at or above this one
        self.checksum_from_version: str | None = None
        self.checksum_override: dict[str, str] = {}  # key -> the hex digest signed instead
        self.checksum_override_first: dict[str, str] = {}  # the same, in the first answer only
        self.headers_override: dict[str, object] = {}  # key -> the item's `headers`, as it is
        # the live progress route (ADR 0134)
        self.progress_floor = 0.0  # seconds after an accepted report before another is accepted
        self.progress_retry_after: str | None = "1"  # the Retry-After header of a 429
        self.progress_queue: list[tuple] = []  # (status, code or exact bytes) answered first
        self.progress_reports: list[tuple[float, dict]] = []  # accepted: (time, body)
        self.progress_requests: list[float] = []  # every request's time
        # records -------------------------------------------------------------------------------
        self.objects: dict[str, bytes] = {}
        self.events: list[str] = []
        self.outputs_requests: list[dict] = []
        self.put_headers: dict[str, list[dict[str, str]]] = {}  # key -> each PUT's headers
        # (key, nonce) -> the headers that address signs, lower-cased; nonce counts the answers
        self._signed: dict[tuple[str, str], dict[str, str]] = {}
        self._answers = 0
        self._lock = threading.Lock()
        self._expired = False

    def attach(self, server: StandinServer) -> None:
        self.server = server

    def _token_ok(self, request: Request) -> bool:
        return request.headers.get(TOKEN_HEADER) == self.token

    def _event(self, text: str) -> None:
        with self._lock:
            self.events.append(text)

    def handle(self, request: Request) -> Response | None:
        assert self.server is not None
        base = "/compute/jobs/{}/".format(self.job_id)
        if request.method == "POST" and request.path == base + "bundle":
            return self._bundle(request)
        if request.method == "POST" and request.path == base + "serving-index":
            return self._serving_index(request)
        if request.method == "GET" and request.path == "/s3/serving-index/{}.json".format(
            self.job_id
        ):
            return self._ranged(request, self.serving_index_bytes)
        if request.method == "POST" and request.path == base + "derivative-input":
            return self._derivative_input(request)
        if request.method == "GET" and request.path.startswith("/s3/derivative-input/"):
            return self._derivative_input_get(request)
        if request.method == "POST" and request.path == base + "outputs":
            return self._outputs(request)
        if request.method == "POST" and request.path == base + "outputs/complete":
            return self._complete(request)
        if request.method == "POST" and request.path == base + "progress":
            return self._progress(request)
        if request.method == "GET" and request.path == "/s3/bundle/{}.tar.gz".format(self.job_id):
            if self.bundle_get_redirect is not None:
                return Response(status=302, headers={"Location": self.bundle_get_redirect})
            return self._bundle_get(request)
        if request.method == "GET" and request.path == "/s3/stored/{}.tar.gz".format(self.job_id):
            return self._bundle_get(request)
        if request.method == "PUT" and request.path.startswith("/s3/jobs/{}/".format(self.job_id)):
            return self._put(request)
        return None

    # ---- routes -----------------------------------------------------------------------------

    def _refuse(self, status: int, code: str) -> Response:
        payload = {"error": "refused: " + code, "code": code}
        if self.echo_secrets_in_errors:
            payload["echo"] = "token={} url=https://example.test/x?{}".format(
                self.token, PRESIGN_QUERY
            )
        return Response.json_body(status, payload)

    def _progress(self, request: Request) -> Response:
        now = time.monotonic()
        with self._lock:
            self.progress_requests.append(now)
        if not self._token_ok(request):
            return self._refuse(404, "job_not_found")
        with self._lock:
            if self.progress_queue:
                status, code = self.progress_queue.pop(0)
                if status == 429:
                    headers = {}
                    if self.progress_retry_after is not None:
                        headers["Retry-After"] = self.progress_retry_after
                    return _too_soon(headers)
                if isinstance(code, bytes):  # exactly these bytes as the answer
                    return Response(
                        status=status, body=code, headers={"Content-Type": "application/json"}
                    )
                if code is None:  # a proxy's answer: a page, not the route's JSON
                    return Response(
                        status=status,
                        body=b"<html>ok</html>",
                        headers={"Content-Type": "text/html"},
                    )
                return self._refuse(status, code)
        try:
            body = request.json()
        except ValueError:
            return self._refuse(400, "invalid_spec")
        if _progress_problems(body):
            return self._refuse(400, "invalid_spec")
        with self._lock:
            last = self.progress_reports[-1][0] if self.progress_reports else None
            if last is not None and now - last < self.progress_floor:
                headers = {}
                if self.progress_retry_after is not None:
                    headers["Retry-After"] = self.progress_retry_after
                return _too_soon(headers)
            self.progress_reports.append((now, body))
        self._event("progress")
        return Response.json_body(200, {"ok": True, "a_key_added_later": 1})

    def _bundle(self, request: Request) -> Response:
        self._event("bundle")
        if not self._token_ok(request):
            return self._refuse(404, "job_not_found")
        with self._lock:
            if self.bundle_route_statuses:
                return Response.json_body(
                    self.bundle_route_statuses.pop(0), {"error": "try again later"}
                )
        if self.bundle_refusal is not None:
            return self._refuse(*self.bundle_refusal)
        if self.bundle_redirect is not None:
            return Response(status=302, headers={"Location": self.bundle_redirect})
        if self.bundle_response_override is not None:
            return Response.json_body(200, self.bundle_response_override)
        assert self.server is not None
        url = "{}/s3/bundle/{}.tar.gz?{}".format(self.server.base_url, self.job_id, PRESIGN_QUERY)
        return Response.json_body(
            200, {"url": url, "expires_at": _expires(), "a_key_added_later": {"x": 1}}
        )

    def _serving_index(self, request: Request) -> Response:
        self._event("serving-index")
        if not self._token_ok(request):
            return self._refuse(404, "job_not_found")
        if self.serving_index_refusal is not None:
            return self._refuse(*self.serving_index_refusal)
        if self.serving_index_response_override is not None:
            return Response.json_body(200, self.serving_index_response_override)
        assert self.server is not None
        url = "{}/s3/serving-index/{}.json?{}".format(
            self.server.base_url, self.job_id, PRESIGN_QUERY
        )
        return Response.json_body(
            200, {"url": url, "expires_at": _expires(), "a_key_added_later": {"x": 1}}
        )

    def _derivative_input(self, request: Request) -> Response:
        self._event("derivative-input")
        if not self._token_ok(request):
            return self._refuse(404, "job_not_found")
        try:
            body = request.json()
        except ValueError:
            body = None
        with self._lock:
            self.derivative_input_requests.append(body)
        if self.derivative_input_refusal is not None:
            return self._refuse(*self.derivative_input_refusal)
        if not isinstance(body, dict) or set(body) != {"sha256"}:
            return self._refuse(
                400, "invalid_spec"
            )  # the request is closed: {sha256} and nothing else
        if body["sha256"] not in self.derivative_inputs:
            return self._refuse(404, "derivative_input_not_found")
        if self.derivative_input_response_override is not None:
            return Response.json_body(200, self.derivative_input_response_override)
        assert self.server is not None
        url = "{}/s3/derivative-input/{}?{}".format(
            self.server.base_url, body["sha256"], PRESIGN_QUERY
        )
        return Response.json_body(
            200, {"url": url, "expires_at": _expires(), "a_key_added_later": {"x": 1}}
        )

    def _derivative_input_get(self, request: Request) -> Response:
        if self.derivative_input_get_status is not None:
            return Response(status=self.derivative_input_get_status, body=b"<Error>expired</Error>")
        data = self.derivative_inputs.get(request.path[len("/s3/derivative-input/") :])
        if data is None:
            return Response(status=404, body=b"<Error>NoSuchKey</Error>")
        return self._ranged(request, data)

    @staticmethod
    def _ranged(request: Request, data: bytes) -> Response:
        mode, start, end = parse_range(request.headers.get("range"), len(data))
        if mode == "unsatisfiable":
            return Response(status=416, headers={"Content-Range": f"bytes */{len(data)}"})
        if mode == "partial":
            return Response(
                status=206,
                body=data[start:end],
                headers={"Content-Range": f"bytes {start}-{end - 1}/{len(data)}"},
            )
        return Response(status=200, body=data)

    def _bundle_get(self, request: Request) -> Response:
        with self._lock:
            if self.bundle_get_statuses:
                return Response.json_body(self.bundle_get_statuses.pop(0), {"error": "injected"})
            truncate = self.bundle_get_truncate_once
            self.bundle_get_truncate_once = False
        self.bundle_get_redirect: str | None = None  # 302 the presigned GET here (storage)
        data = self.bundle_bytes
        if truncate:
            return Response(status=200, body=data, truncate_after=len(data) // 2)
        mode, start, end = parse_range(request.headers.get("range"), len(data))
        if mode == "unsatisfiable":
            return Response(status=416, headers={"Content-Range": f"bytes */{len(data)}"})
        if mode == "partial":
            return Response(
                status=206,
                body=data[start:end],
                headers={"Content-Range": f"bytes {start}-{end - 1}/{len(data)}"},
            )
        return Response(status=200, body=data)

    def _outputs(self, request: Request) -> Response:
        if not self._token_ok(request):
            return self._refuse(404, "job_not_found")
        body = request.json()
        with self._lock:
            self.outputs_requests.append(body)
            statuses = self.outputs_route_statuses
            if statuses:
                self.events.append("outputs")
                return Response.json_body(statuses.pop(0), {"error": "try again later"})
        self._event("outputs")
        if self.outputs_raw is not None:
            return Response(
                status=200, body=self.outputs_raw, headers={"Content-Type": "application/json"}
            )
        if self.outputs_refusal is not None and body.get("outputs"):
            return self._refuse(*self.outputs_refusal)
        assert self.server is not None
        wanted = ["outputs/" + o["path"] for o in body["outputs"]] + [
            "launcher/" + f["name"] for f in body["launcher"]
        ]
        stated = body.get("launcher_version")
        offered = (
            self.checksum_from_version is not None
            and isinstance(stated, str)
            and _version_core(stated) >= _version_core(self.checksum_from_version)
        )
        declared = {"outputs/" + o["path"]: o["sha256"] for o in body["outputs"]}
        with self._lock:
            self._answers += 1
            nonce = str(self._answers)
            overrides = dict(self.checksum_override)
            if self._answers == 1:
                overrides.update(self.checksum_override_first)
        uploads = []
        for key in wanted:
            if key in self.omit_from_plan:
                continue
            item: dict = {
                "path": key,
                "url": "{}/s3/jobs/{}/{}?{}&nonce={}".format(
                    self.upload_url_base or self.server.base_url,
                    self.job_id,
                    quote(key),
                    PRESIGN_QUERY,
                    nonce,
                ),
                "an_upload_key_added_later": True,
            }
            if offered and key in declared:
                item["headers"] = {
                    CHECKSUM_HEADER: checksum_value(overrides.get(key, declared[key]))
                }
            if key in self.headers_override:
                item["headers"] = self.headers_override[key]
            named = item.get("headers")
            signs = {str(k).lower(): v for k, v in named.items()} if isinstance(named, dict) else {}
            with self._lock:
                self._signed[(key, nonce)] = signs
            uploads.append(item)
        return Response.json_body(
            200, {"uploads": uploads, "expires_at": _expires(), "a_key_added_later": [1]}
        )

    def _put(self, request: Request) -> Response:
        key = unquote(request.path[len("/s3/jobs/{}/".format(self.job_id)) :])
        if self.put_delay:
            with self._lock:
                self.puts_in_flight += 1
            time.sleep(self.put_delay)
            with self._lock:
                self.puts_in_flight -= 1
        nonce = (request.query_params().get("nonce") or [""])[0]
        with self._lock:
            self.put_headers.setdefault(key, []).append(dict(request.headers))
            signed = self._signed.get((key, nonce))
        declared = request.headers.get("content-length")
        if declared is None or int(declared) != len(request.body):
            return Response.json_body(400, {"error": "length mismatch"})
        injected = self._injected(key)
        if injected is not None:
            return injected
        sent = {k: v for k, v in request.headers.items() if k.startswith("x-amz-")}
        if (
            signed is None
            or any(request.headers.get(k) != v for k, v in signed.items())
            or any(signed.get(k) != v for k, v in sent.items())
        ):
            self._event("put-403:" + key)
            return Response(status=403, body=b"<Error><Code>SignatureDoesNotMatch</Code></Error>")
        checksum = signed.get(CHECKSUM_HEADER)
        if (
            checksum is not None
            and checksum_value(hashlib.sha256(request.body).hexdigest()) != checksum
        ):
            self._event("put-400:" + key)
            return Response(status=400, body=b"<Error><Code>BadDigest</Code></Error>")
        if self.put_redirect_to is not None:
            self._event("put-307:" + key)
            return Response(status=307, headers={"Location": self.put_redirect_to})
        with self._lock:
            self.objects[key] = request.body
            self.events.append("put:" + key)
        return Response(status=200, headers={"ETag": '"stand-in"'})

    def _injected(self, key: str) -> Response | None:
        """A status a test injected for this PUT (an expired address, a fault), answered before the
        signature is checked, as storage refuses an expired address first."""
        with self._lock:
            if self.expire_urls_once and not self._expired:
                self._expired = True
                self.events.append("put-403:" + key)
                return Response(status=403, body=b"<Error>expired</Error>")
            queue = self.put_statuses.get(key)
            if queue:
                status = queue.pop(0)
                self.events.append(f"put-{status}:{key}")
                return Response(status=status, body=b"<Error>injected</Error>")
            for prefix, status in self.put_always.items():
                if key.startswith(prefix):
                    self.events.append(f"put-{status}:{key}")
                    return Response(status=status, body=b"<Error>injected</Error>")
        return None

    def _complete(self, request: Request) -> Response:
        if not self._token_ok(request):
            return self._refuse(404, "job_not_found")
        self._event("complete")
        with self._lock:
            queued = self.complete_queue.pop(0) if self.complete_queue else None
        if queued is not None:
            if queued[0] == "drop":
                return Response(drop=True)
            return self._refuse(*queued)
        if self.complete_status != 200:
            code = self.complete_refusal_code or "bad_state"
            return self._refuse(self.complete_status, code)
        return Response.json_body(200, {"ok": True})

    def serve(self) -> StandinServer:
        return StandinServer(self).start()
