"""Stage a signed Apptainer image outside a job, or check it against its cached proof."""

from __future__ import annotations

import contextlib
import fcntl
import glob
import io
import os
import signal
import stat
import subprocess
import time
from functools import lru_cache
from typing import IO

from . import images, scratch, verify
from .config import Config, ConfigError, Tuning, load_config
from .contract import IMAGE_DIGEST_RE
from .logs import Log

_PULL_JOB = "image-pull"
_SCRATCH_PREFIX = ".image-pull-"
_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


def command(action: str, digest: str, path: str, output: IO[str], tuning: Tuning) -> int:
    if IMAGE_DIGEST_RE.fullmatch(digest) is None:
        output.write("image: refused reason=digest_invalid\n")
        return 2
    try:
        config = load_config(path)
    except ConfigError:
        output.write("image: refused reason=config_invalid\n")
        return 2
    if action == "pull" and not config.verify_images:
        output.write("image: refused reason=verification_off\n")
        return 2

    stopped = False

    def stopping(_signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = True

    def interrupted() -> str | None:
        return "interrupted" if stopped else None

    digest_hex = digest[len("sha256:") :]
    handlers = {signum: signal.signal(signum, stopping) for signum in _STOP_SIGNALS}
    try:
        with contextlib.closing(Log(None, stream=io.StringIO())) as log:
            if action == "check":
                code, line = _check(config, tuning, log, digest_hex, interrupted)
            else:
                code, line = _pull(config, tuning, log, digest_hex, interrupted)
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    output.write(line + "\n")
    return code


def _image_label(digest_hex: str, layer: str) -> str:
    return "image={} layer={}".format(digest_hex[:12], layer[len("sha256:") :][:12])


def _check(
    config: Config, tuning: Tuning, log: Log, digest_hex: str, interrupted: verify.Interrupt
) -> tuple[int, str]:
    path = images.sif_path(config, digest_hex)
    try:
        os.stat(config.sif_root)  # an uncreated image directory means the image is absent
        if images.dir_problem(config.sif_root) is not None:
            return 1, "image: unverified reason=sif_root_unsafe"
        if not stat.S_ISREG(os.stat(path).st_mode):
            return 1, "image: unverified reason=file_unreadable"
        if not config.verify_images:
            return 1, "image: unverified reason=verification_off"
        proof = verify.Verifier(config, tuning, log).cached_sif_proof(digest_hex)
        if proof is None:
            return 1, "image: unverified reason=proof_missing"
        images.check_layer(path, proof.layer, interrupted)
    except FileNotFoundError:
        return 1, "image: absent"
    except OSError:
        return 1, "image: unverified reason=io_error"
    except images.Unverified as error:
        return 1, "image: unverified reason=" + error.reason
    except images.Interrupted:
        return 1, "image: unverified reason=interrupted"
    return 0, "image: present " + _image_label(digest_hex, proof.layer)


def _reclaim_other_scratch(config: Config, digest_hex: str) -> None:
    pattern = os.path.join(glob.escape(config.root), _SCRATCH_PREFIX + "*")
    for work in glob.iglob(pattern):
        other = os.path.basename(work)[len(_SCRATCH_PREFIX) :]
        if other == digest_hex or IMAGE_DIGEST_RE.fullmatch("sha256:" + other) is None:
            continue
        lock = os.path.join(config.sif_root, ".{}.sif.lock".format(other))
        # A live pull or its surviving child can hold the lock. Never wait on another digest.
        with contextlib.suppress(OSError):
            fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                scratch.discard(work)
            finally:
                os.close(fd)


def _pull(
    config: Config, tuning: Tuning, log: Log, digest_hex: str, interrupted: verify.Interrupt
) -> tuple[int, str]:
    if config.runtime != "apptainer":
        return 1, "image: failed reason=runtime_not_apptainer"
    began = time.monotonic()
    pulled = False
    scratch_left = False
    verifier = verify.Verifier(config, tuning, log)
    prove = lru_cache(maxsize=1)(images.sif_prover(verifier, _PULL_JOB, digest_hex, interrupted))
    # Agent.prepare sweeps jobs/ on startup. Keep staging scratch outside that tree.
    work = os.path.join(config.root, _SCRATCH_PREFIX + digest_hex)
    try:
        with contextlib.suppress(FileExistsError):
            os.makedirs(config.sif_root, mode=0o700, exist_ok=True)
        if images.dir_problem(config.sif_root) is not None:
            return 1, "image: failed reason=sif_root_unsafe"
        _reclaim_other_scratch(config, digest_hex)
        with images.PullLocks().hold(config.sif_root, digest_hex, interrupted) as lock_fd:
            if not scratch.discard(work)[0]:
                scratch_left = True
                final = images.sif_path(config, digest_hex)
                if not os.path.isfile(final):
                    return 1, "image: failed reason=scratch_unremoved"
                layer = prove().layer
                images.check_layer(final, layer, interrupted)
                return 0, "image: present " + _image_label(digest_hex, layer) + " scratch=left"
            os.mkdir(work, 0o700)
            try:
                dirs = scratch.make_job_dirs(work, _PULL_JOB, "stage")

                def run_process(argv: list[str], env: dict[str, str], _label: str) -> int:
                    nonlocal pulled
                    pulled = True
                    return _run_pull(argv, env, dirs.job, tuning, interrupted, lock_fd)

                images.ensure_sif_locked(
                    config,
                    tuning,
                    log,
                    digest_hex,
                    _PULL_JOB,
                    dirs.scratch,
                    dirs.home,
                    run_process,
                    interrupted,
                    prove,
                )
            finally:
                scratch_left = not scratch.discard(work)[0]
    except (images.ImageError, images.Unverified) as error:
        code, line = 1, "image: failed reason=" + error.reason
    except images.Interrupted:
        code, line = 1, "image: failed reason=interrupted"
    except OSError:
        code, line = 1, "image: failed reason=io_error"
    else:
        code = 0
        label = _image_label(digest_hex, prove().layer)
        if pulled:
            line = "image: pulled {} seconds={}".format(label, int(time.monotonic() - began))
        else:
            line = "image: present " + label
    return code, line + (" scratch=left" if scratch_left else "")


def _run_pull(
    argv: list[str],
    env: dict[str, str],
    cwd: str,
    tuning: Tuning,
    interrupted: verify.Interrupt,
    lock_fd: int,
) -> int:
    deadline = time.monotonic() + tuning.pull_timeout_seconds
    reason = interrupted()
    if reason is not None:
        raise images.Interrupted(reason)
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        pass_fds=(lock_fd,),  # keep the scratch and part locked if the command itself is killed
    )
    try:
        while True:
            reason = interrupted()
            if reason is not None:
                raise images.Interrupted(reason)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 1
            try:
                return proc.wait(timeout=min(remaining, tuning.tick_seconds))
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
