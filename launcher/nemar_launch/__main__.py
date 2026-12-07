"""The launcher's entry point (``tapisjob_app.sh`` starts it with ``python -I -S``; a runner starts
it the same way with the ``NEMAR_*`` variables of ``settings`` instead of Tapis's and SLURM's).

One launch, in order: create the output directory's ``work`` and ``launcher`` (refusing to start if
either already exists), read and validate the specification, fetch the code bundle, check the
container runtime and the image, stage the datasets, run the entry in the container, read back what
it left, write ``provenance.json``, ``manifest.json`` and ``result.json``, then upload.

WHAT IS GUARANTEED. Once the specification names where to upload (it parsed), then however a phase
ends, including an unexpected error in the launcher itself:

* ``result.json`` is produced, naming the FIRST failure (or none), and so are ``provenance.json``
  and ``manifest.json``. They are kept in memory as well as written into ``launcher/``; if the
  directory cannot be written they are sent from memory;
* the four launcher files are uploaded, by the full upload when it can complete and otherwise by
  the launcher-only upload (no ``complete``), so NEMAR can read what happened;
* the exit number is 0, or 10 to 16 for the first failure.

What is NOT guaranteed: a specification that does not parse has no API address, so nothing is
uploaded (the three files are still written); if the output directory is refused
(``output_dir_not_empty``) nothing is written into it, and the files are uploaded from memory only;
a launcher killed by SIGKILL, or a node that dies, leaves what it had written and nothing else.

Exit number: 0, or 10 to 16 for the seven failure codes (``codes.exit_number``).
"""

from __future__ import annotations

import contextlib
import functools
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from . import (
    bundle,
    derivative_input,
    net,
    progress,
    provenance,
    run,
    runtime,
    serving_index,
    spec,
    stage,
    upload,
)
from .codes import (
    ENV_SLURM_JOB_ID,
    ENV_SPEC,
    MANIFEST_FILE,
    MAX_OUTPUT_FILE_BYTES,
    MAX_OUTPUT_FILES,
    PROVENANCE_FILE,
    RESULT_FILE,
    Env,
    Failure,
    Stopped,
    exit_number,
)
from .provenance import Documents, Log
from .settings import Device, Settings, check_device, read_settings

_SLURM_ID = re.compile(r"^[0-9A-Za-z_+.-]{1,64}$")


class Run:
    """The state of one launch: the first failure, the timings, the documents' inputs."""

    def __init__(self, out_dir: str, layout: run.Layout | None, log: Log, docs: Documents) -> None:
        self.out_dir = out_dir
        self.layout = layout
        self.log = log
        self.docs = docs
        self.failure: Failure | None = None
        self.entry_exit_code: int | None = None
        self.job_id = spec.PLACEHOLDER_JOB_ID
        self.digest = ""
        self.image: dict[str, str] | None = None
        self.bundle_digest: str | None = None
        self.staging: list[dict[str, Any]] = []
        self.timings: dict[str, float] = {}
        self.runtime_version = "unknown"
        self.slurm_job_id: str | None = None
        # What a runner decided for a GPU job, set only when the container is about to start
        self.device: Device | None = None
        self.files: list[dict[str, Any]] = []
        # True when no output may be uploaded: the full upload is skipped, the launcher files go
        # alone (an unreadable output, an over-limit result, a refused output directory).
        self.outputs_blocked = False
        # The runner's lease on the job, sent with its bundle, outputs and complete calls.
        self.lease: str | None = None
        # Where live progress is read from while the container runs (set when it is about to start).
        self.progress_source: progress.Source | None = None

    def fail(self, failure: Failure) -> None:
        """Record a failure unless one already stands: the first failure wins."""
        if self.failure is None:
            self.failure = failure
            self.log.error(
                "failed: {}{}".format(
                    failure.code, " ({})".format(failure.detail) if failure.detail else ""
                )
            )

    def phase(self, name: str, started: float) -> None:
        self.timings[name] = time.monotonic() - started

    def write_documents(self) -> None:
        self.docs.put(
            PROVENANCE_FILE,
            provenance.build_provenance(
                job_id=self.job_id,
                launch_spec_digest=self.digest,
                bundle_digest=self.bundle_digest,
                image=self.image,
                runtime_version=self.runtime_version,
                staging=self.staging,
                timings=self.timings,
                slurm_job_id=self.slurm_job_id,
                entry_exit_code=self.entry_exit_code,
                device=None if self.device is None else self.device.record(),
            ),
        )
        self.docs.put(MANIFEST_FILE, provenance.build_manifest(self.job_id, self.files))
        self.write_result()

    def write_result(self) -> None:
        code = self.failure.code if self.failure else None
        detail = self.failure.detail if self.failure else None
        self.docs.put(
            RESULT_FILE,
            provenance.build_result(
                self.job_id, code, detail, exit_number(code), self.entry_exit_code
            ),
        )


class Image:
    """How the job's image is made available, the service's way: under Apptainer the image file named
    by the digest under ``NEMAR_SIF_ROOT`` (``locate``, before the runtime is asked its version), and
    under an engine ``runtime.ensure_image``, which pulls a missing image (``acquire``, after the
    preflight and before anything is fetched). The standalone entry gives its own (``local.py``)."""

    def locate(self, job: spec.Job, env: Env, log: Log) -> str:
        return run.resolve_sif(job, env, log)

    def acquire(
        self,
        runtime_path: str,
        handle: runtime.Engine | None,
        job: spec.Job,
        reference: str,
        sif: str,
        env: Env,
        scratch: str,
        terminator: run.Terminator,
        log: Log,
    ) -> str:
        """The image file to run (``sif``, unchanged here); under an engine (``handle``, None under
        Apptainer) the image is present."""
        if handle is not None:
            runtime.ensure_image(handle, reference, env, terminator.stop, log)
        return sif

    def before_exec(self, sif: str) -> None:
        """Immediately before the runtime is started on ``sif`` (the PID probe, the job): nothing for
        the service; the standalone entry refuses an image file that changed since it was pinned."""


class Steps(NamedTuple):
    """What ``_do_work`` gets its inputs from, injected so the standalone entry (``local.py``) can give
    its own while the container phase stays one piece of code: the code (``scratch`` -> the code
    directory and the archive's SHA-256, or None and None without a bundle), the datasets (``scratch``
    -> the staged directories, in the order of ``job.data_names``), the image, where live progress is
    posted (None: only written to ``launcher/progress.json``), the reporter's cadence (None: the
    module's constants) and the engine's pull policy (``runtime.build_argv``: the standalone entry's
    is ``never``). ``service_steps`` gives the service's."""

    code: Callable[[str], tuple[str | None, str | None]]
    data: Callable[[str], list[stage.Staged]]
    image: Image
    post: Callable[[dict[str, Any]], None] | None
    first_seconds: float | None = None
    report_seconds: float | None = None
    engine_pull: str = "missing"
    # ``scratch`` -> the directory holding the staged serving index, or None (``serving_index.py``):
    # only a launch from NEMAR's service has one.
    serving_index: Callable[[str], str | None] = lambda _scratch: None
    # ``scratch`` -> the directory holding the staged derivative files, or None
    # (``derivative_input.py``): only a launch from NEMAR's service has them.
    derivative_inputs: Callable[[str], str | None] = lambda _scratch: None


def service_steps(
    state: Run, job: spec.Spec, env: Env, terminator: run.Terminator, sleep: net.Sleep
) -> Steps:
    """The service's inputs: the bundle from the Worker, the datasets from the data plane, the image
    as ``Image`` finds it, and on Tapis (no lease) live progress posted to the job-token route."""
    log = state.log

    def code(scratch: str) -> tuple[str | None, str | None]:
        if job.bundle is None:
            return None, None
        return bundle.fetch(
            job, scratch, sleep=sleep, log=log, stop=terminator.stop, lease=state.lease
        )

    def data(scratch: str) -> list[stage.Staged]:
        return stage.stage_all(job, env, scratch, sleep=sleep, log=log, stop=terminator.stop)

    def index(scratch: str) -> str | None:
        return serving_index.fetch(
            job, scratch, sleep=sleep, log=log, stop=terminator.stop, lease=state.lease
        )

    def derived(scratch: str) -> str | None:
        return derivative_input.fetch(
            job, scratch, sleep=sleep, log=log, stop=terminator.stop, lease=state.lease
        )

    post = (
        None
        if state.lease is not None
        else progress.poster(job.api_base, job.job_id, job.job_token)
    )
    return Steps(code, data, Image(), post, serving_index=index, derivative_inputs=derived)


def _secrets(job: spec.Job, env: Env, state: Run) -> tuple[str, ...]:
    """The values no line of the entry's standard error may carry into the log: the job token, the
    encoded launch specification and the lease (the standalone entry's job has no token)."""
    found = (getattr(job, "job_token", None), env.get(ENV_SPEC), state.lease)
    return tuple(value for value in found if isinstance(value, str) and value)


def _inside(child: str, parent: str) -> bool:
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return os.path.commonpath([child, parent]) == parent


def _do_work(
    state: Run,
    job: spec.Job,
    env: Env,
    settings: Settings,
    terminator: run.Terminator,
    steps: Steps,
) -> None:
    """Fetch, stage and run. Raises ``Failure`` (or ``Stopped``) at the first phase that fails.

    ``steps`` gives the code, the datasets, the image and where progress goes (``service_steps`` for
    NEMAR's service, ``local.py`` for the standalone entry); everything else is one path for both.

    Cheap refusals come first, so nothing is downloaded for a job that cannot run: the runtime and
    the image, then the bundle and the entry, then the PID namespace check, then the datasets.
    """
    log = state.log
    assert state.layout is not None
    # a GPU the specification did not allow is refused before anything is created, fetched or run
    check_device(settings.device, job.gpus)
    base = settings.scratch_base
    if _inside(base, state.out_dir):
        raise Failure(
            "runtime_error", "scratch_in_output", "scratch is inside the archived directory"
        )
    try:
        os.makedirs(base, exist_ok=True)
        scratch = tempfile.mkdtemp(prefix="nemar-launch-", dir=base)
    except OSError:
        raise Failure(
            "runtime_error", "scratch_unavailable", "scratch could not be created"
        ) from None
    try:
        tmp_dir = os.path.join(scratch, "tmp")
        os.mkdir(tmp_dir, 0o700)

        engine = runtime.selected(env, log)
        runtime.refuse_unsupported(engine, log)  # before any engine call, `--version` included
        runtime.refuse_podman_gpu(engine, job, settings.device, log)  # Podman hands over no GPU
        sif = ""
        handle: runtime.Engine | None = None
        if engine == runtime.APPTAINER:
            runtime_name, runtime_path = run.find_runtime(env)
            sif = steps.image.locate(job, env, log)
            state.runtime_version = run.runtime_version(
                runtime_path, env, platform.python_version()
            )
        else:  # Docker or Podman: the image comes from the registry, there is no image file
            runtime_name, runtime_path = run.find_runtime(env, (engine,))
            # Podman's configuration is shut out before its first call, `--version` included
            prevention = (
                runtime.prepare_prevention(scratch, env) if engine == runtime.PODMAN else None
            )
            handle = runtime.Engine(engine, runtime_path, prevention)
            state.runtime_version = run.runtime_version(
                runtime_path,
                env,
                platform.python_version(),
                handle.argv("--version"),
                handle.environment(env),
            )
        reference = runtime.image_reference(job)
        engine_found: runtime.Assessment | None = None
        if handle is not None:  # like the image file: before anything is fetched
            assert settings.limits is not None  # read_settings refuses a launch without them
            runtime.check_registry(reference, env, log)
            engine_found = runtime.preflight(handle, settings.limits, env, terminator.stop, log)
        sif = steps.image.acquire(
            runtime_path, handle, job, reference, sif, env, scratch, terminator, log
        )

        code_dir: str | None = None
        started = time.monotonic()
        try:
            code_dir, digest = steps.code(scratch)
            if digest is not None:
                state.bundle_digest = digest
        finally:
            state.phase("code_fetch", started)

        if job.entry is not None:
            assert code_dir is not None
            if not os.path.isfile(os.path.join(code_dir, *job.entry.split("/"))):
                raise Failure("entry_not_found", None, "the entry is not in the bundle")

        if engine == runtime.APPTAINER:
            steps.image.before_exec(sif)
            run.require_pid_namespace(runtime_path, sif, job, state.layout, tmp_dir, env, log)
        else:
            log.info("pid namespace: private, the engine is never given a host namespace flag")

        started = time.monotonic()
        try:
            staged = steps.data(scratch)
            state.staging = [item.record for item in staged if item.record]
            # The staged serving index, fetched like the bundle and before the container runs.
            index_dir = steps.serving_index(scratch)
            # The staged derivative files (ADR 0148 of nemar-cli), checked the same way.
            derived_dir = steps.derivative_inputs(scratch)
        finally:
            state.phase("staging", started)
        if terminator.stop.is_set():
            raise Stopped  # a cancel must not run the entry

        binds = run.build_binds(
            job, state.layout.work, tmp_dir, code_dir, staged, index_dir, derived_dir
        )
        container: str | None = None
        if handle is None:
            run.check_bind_sources(binds)
            argv = run.build_argv(
                runtime_path,
                job,
                sif,
                binds,
                run.cuda_visible_devices(job, env),
                limits=settings.limits,
                device=settings.device,
            )
        else:
            runtime.check_mount_sources(binds)
            assert settings.limits is not None  # read_settings refuses a launch without them
            assert settings.runner_label is not None
            assert engine_found is not None  # the preflight above ran for every engine
            container = runtime.container_name()
            log.info("container: named {}".format(container))
            argv = runtime.build_argv(
                handle,
                job,
                reference,
                container,
                binds,
                settings.limits,
                settings.runner_label,
                cpu_shares=engine_found.cpu_shares,
                device=settings.device,
                pull=steps.engine_pull,
            )
        oom_check = (
            None
            if handle is None or container is None
            else functools.partial(runtime.oom_killed, handle, container, env)
        )
        # live progress (ADR 0134) beside the container: written to launcher/progress.json, where a
        # runner reads it for its heartbeat, and on Tapis (no lease) posted to the job-token route.
        # It never touches the container and never fails the job.
        state.progress_source = progress.Source(state.layout.work)
        reporter: progress.Reporter | None = progress.Reporter(
            state.progress_source,
            state.layout.launcher,
            steps.post,
            log,
            first_seconds=steps.first_seconds,
            report_seconds=steps.report_seconds,
        )
        started = time.monotonic()
        try:
            reporter.start()
        except RuntimeError:  # no thread to be had: the job runs, without live progress
            log.warning("progress_reporter_not_started")
            reporter = None
        try:
            if engine == runtime.APPTAINER:
                steps.image.before_exec(sif)
            environment: dict[bytes, bytes] | None = None
            if handle is not None and handle.name == runtime.PODMAN:
                # create, init and the check of the OCI configuration the runtime was given, before
                # any user code runs; only then the attached start of that same configuration
                assert container is not None
                runtime.create_verified(handle, argv, container, binds, env, terminator.stop, log)
                argv = runtime.start_argv(handle, container)
                environment = handle.environment(env)
            if settings.device is not None:
                state.device = settings.device  # recorded only for a container about to start
                log.info("device: {} ({})".format(settings.device.device, settings.device.reason))
            outcome = run.run_container(
                argv,
                env,
                state.layout.work,
                terminator,
                log,
                oom_check=oom_check,
                # an engine's word on the kill is sometimes lost; the kernel's count is the second
                kernel_kills=None if oom_check is None else run.KernelOomKills(),
                environment=environment,
                secrets=_secrets(job, env, state),
            )
        finally:
            if reporter is not None:
                reporter.stop()
            state.phase("run", started)
            if handle is not None and container is not None:
                runtime.remove_container(handle, container, env)
        state.entry_exit_code = outcome.entry_exit_code
        if outcome.failure is not None:
            raise outcome.failure
        log.info("runtime {} finished the entry".format(runtime_name))
    finally:
        if not remove_scratch(scratch):
            log.warning("scratch could not be removed completely")


def remove_scratch(path: str) -> bool:
    """Remove the node-local scratch tree, whatever the entry did to it (it can reach the part bound
    at ``/tmp``): every directory is first made owner-readable, writable and searchable so a
    mode-000 or read-only directory does not leave its files behind on a shared node. True when
    nothing is left. Never raises."""
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            info = os.lstat(current)
            if stat.S_ISDIR(info.st_mode):
                os.chmod(current, stat.S_IMODE(info.st_mode) | 0o700)
                stack.extend(os.path.join(current, name) for name in os.listdir(current))
        except OSError:
            continue
    with contextlib.suppress(RecursionError):  # a tree nested deeper than the interpreter will walk
        shutil.rmtree(path, ignore_errors=True)
    return not os.path.lexists(path)


def _unexpected(code: str, error: Exception, log: Log) -> Failure:
    """A launcher bug as a failure: a fixed detail, and only the exception's class name in the log,
    never its message (which could hold a path or an address)."""
    log.error("unexpected {}".format(error.__class__.__name__))
    return Failure(code, "internal_error", "unexpected {}".format(error.__class__.__name__))


def _upload(
    state: Run, job: spec.Spec, sleep: net.Sleep, env: Env, terminator: run.Terminator
) -> None:
    log = state.log
    outputs = state.layout.outputs if state.layout is not None else None
    uploader = upload.Uploader(job, state.docs, log, sleep, terminator.stop, outputs, state.lease)
    started = time.monotonic()
    only = state.outputs_blocked
    try:
        if not only:
            uploader.upload_all(state.files)
    except upload.UploadFailed as problem:
        state.fail(
            Failure(
                "result_upload_failed",
                problem.detail,
                "the upload failed ({})".format(problem.detail),
            )
        )
        only = True
    except Stopped:
        state.fail(run.terminated_failure(terminator, env))
        only = True
    except Exception as error:  # noqa: BLE001 - the record must survive a launcher bug
        state.fail(_unexpected("result_upload_failed", error, log))
        only = True
    if only:
        state.write_result()
        try:
            uploader.upload_launcher_only()
        except Exception as error:  # noqa: BLE001
            log.error(
                "the launcher-only upload failed unexpectedly ({})".format(error.__class__.__name__)
            )
    log.info("upload took {:.1f}s".format(time.monotonic() - started))


def main(environ: Mapping[bytes, bytes] | None = None, *, sleep: net.Sleep = time.sleep) -> int:
    """Run one launch; return the exit number. ``environ`` defaults to the process environment."""
    os.umask(0o077)
    env = Env(environ)
    settings = read_settings(env)
    out_dir = settings.out_dir
    if not out_dir:
        sys.stderr.write("nemar-launch: _tapisExecSystemOutputDir or NEMAR_OUTPUT_DIR is not set\n")
        return exit_number("runtime_error")
    if settings.problem is not None:  # a fixed line, never the value, for a hand-run operator
        sys.stderr.write("nemar-launch: {}\n".format(settings.problem.message))
    refused: Failure | None = None
    layout: run.Layout | None = None
    try:
        os.makedirs(out_dir, exist_ok=True)
        layout = run.prepare_layout(out_dir)
    except Failure as failure:
        refused = failure
    except OSError:
        refused = Failure(
            "runtime_error", "output_dir_not_empty", "the output directory is unusable"
        )
    log = Log(layout.log_path if layout is not None else None)
    docs = Documents(layout.launcher if layout is not None else None, log)
    state = Run(out_dir, layout, log, docs)
    state.lease = settings.lease
    terminator = run.Terminator()
    terminator.install()
    job: spec.Spec | None = None
    try:
        if refused is not None:
            state.fail(refused)
            state.outputs_blocked = True
        if settings.problem is not None:
            # A malformed lease or limit: nothing runs, and nothing is sent (the lease is what
            # authorizes a runner's upload, and a malformed one cannot be sent), so the documents
            # stay in the launcher directory for the runner to read.
            state.fail(settings.problem)
        slurm_id = env.get(ENV_SLURM_JOB_ID)
        state.slurm_job_id = slurm_id if slurm_id and _SLURM_ID.match(slurm_id) else None
        raw = env.raw(ENV_SPEC)
        text: bytes | None = None
        try:
            # An unset variable is `None`, which is not bytes: refused by the first rule like any
            # other value that is not the value of a launch specification.
            text = spec.decode_wire(raw)
        except spec.SpecError as problem:
            # Which rule fired is a fixed word. The value, which holds the job token once decoded,
            # is never logged, nor is any part of it.
            what = "is not set" if raw is None else "value was refused"
            log.error("the launch specification {} ({})".format(what, problem.reason))
            state.fail(
                Failure("runtime_error", problem.detail, "the launch specification was refused")
            )
        # The digest is of the TEXT the value decodes to; with no text (the variable is not set, or
        # its value is not one) there are no bytes to hash.
        state.digest = spec.digest_of(b"" if text is None else text)
        if text is not None:
            try:
                job = spec.parse_text(text)
                state.job_id = job.job_id
                state.image = {"uri": job.image["uri"], "digest": job.image["digest"]}
            except spec.SpecError as problem:
                state.job_id = spec.recover_job_id(text)
                state.fail(
                    Failure("runtime_error", problem.detail, "the launch specification was refused")
                )
        if job is not None and refused is None and settings.problem is None:
            log.info("job {}: runtime {}".format(job.job_id, job.runtime))
            try:
                _do_work(
                    state,
                    job,
                    env,
                    settings,
                    terminator,
                    service_steps(state, job, env, terminator, sleep),
                )
            except Failure as failure:
                state.fail(failure)
            except Stopped:
                state.fail(run.terminated_failure(terminator, env))
            except Exception as error:  # noqa: BLE001 - a launcher bug must still leave a record
                state.fail(_unexpected("runtime_error", error, log))
        _finish(state, None if settings.problem else job, env, terminator, sleep)
    finally:
        terminator.restore()
        log.close()
    return exit_number(state.failure.code if state.failure else None)


def _finish(
    state: Run, job: spec.Spec | None, env: Env, terminator: run.Terminator, sleep: net.Sleep
) -> None:
    """Read back the outputs, write the documents, upload: each under its own error handling, so
    ``result.json`` is written and the launcher-only upload happens whatever goes wrong."""
    _finalize(state, env, terminator)
    if job is not None:
        _upload(state, job, sleep, env, terminator)


def _finalize(state: Run, env: Env, terminator: run.Terminator) -> None:
    """Read back the outputs and write the documents, each under its own error handling, so
    ``result.json`` is written whatever goes wrong. Never raises."""
    log = state.log
    if state.layout is not None:
        started = time.monotonic()
        try:
            finalized = run.finalize_outputs(
                state.layout.work,
                log,
                job_id=state.job_id,
                max_files=MAX_OUTPUT_FILES,
                max_file_bytes=MAX_OUTPUT_FILE_BYTES,
                stop=terminator.stop,
            )
            state.files = finalized.files
            if finalized.failure is not None:
                state.fail(finalized.failure)
                state.outputs_blocked = True
            if finalized.stopped:
                # A SIGTERM during finalization: nothing was hashed and no output goes, so the
                # record can be written and uploaded inside the scheduler's grace period. The
                # termination itself is recorded just below, from the signal.
                state.outputs_blocked = True
        except Exception as error:  # noqa: BLE001
            state.fail(_unexpected("runtime_error", error, log))
            state.files = []
            state.outputs_blocked = True
        state.phase("finalize", started)
    if terminator.received is not None:
        # A SIGTERM after the container exited still counts: the record never says success for a
        # job Slurm terminated.
        state.fail(run.terminated_failure(terminator, env))
    try:
        state.write_documents()
    except Exception as error:  # noqa: BLE001
        state.fail(_unexpected("runtime_error", error, log))
        try:
            state.write_result()
        except Exception:  # noqa: BLE001
            log.error("result.json could not be built")


if __name__ == "__main__":
    sys.exit(main())
