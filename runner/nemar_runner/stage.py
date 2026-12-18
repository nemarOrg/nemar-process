"""Stage a signed Apptainer image outside a job, or check it against its cached proof."""

from __future__ import annotations

import contextlib
import io
import os
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import replace
from functools import lru_cache
from typing import IO

from . import images, scratch, verify
from .config import Config, ConfigError, Tuning, load_config
from .contract import IMAGE_DIGEST_RE
from .logs import Log

_PULL_JOB = "image-pull"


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
    int_handler = signal.signal(signal.SIGINT, stopping)
    term_handler = signal.signal(signal.SIGTERM, stopping)
    try:
        with contextlib.closing(Log(None, stream=io.StringIO())) as log:
            if action == "check":
                code, line = _check(config, tuning, log, digest_hex, interrupted)
            else:
                code, line = _pull(config, tuning, log, digest_hex, interrupted)
    finally:
        signal.signal(signal.SIGTERM, term_handler)
        signal.signal(signal.SIGINT, int_handler)
    output.write(line + "\n")
    return code


def _image_label(digest_hex: str, layer: str) -> str:
    return "image={} layer={}".format(digest_hex[:12], layer[len("sha256:") :][:12])


def _check(
    config: Config, tuning: Tuning, log: Log, digest_hex: str, interrupted: verify.Interrupt
) -> tuple[int, str]:
    path = images.sif_path(config, digest_hex)
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return 1, "image: unverified reason=file_unreadable"
        if images.dir_problem(config.sif_root) is not None:
            return 1, "image: unverified reason=file_unreadable"
        if not config.verify_images:
            return 1, "image: unverified reason=verification_off"
        # The same cache policy as sif_proof, without its fallback to cosign and cache writes.
        entry = verify.Verifier(config, tuning, log)._fresh(digest_hex, "sif")
        if entry is None:
            return 1, "image: unverified reason=proof_missing"
        layer = entry["sif_layer"]
        images.check_layer(path, layer, interrupted)
    except FileNotFoundError:
        return 1, "image: absent"
    except OSError:
        return 1, "image: unverified reason=file_unreadable"
    except images.Unverified as error:
        return 1, "image: unverified reason=" + error.reason
    except images.Interrupted:
        return 1, "image: unverified reason=interrupted"
    return 0, "image: present " + _image_label(digest_hex, layer)


def _pull(
    config: Config, tuning: Tuning, log: Log, digest_hex: str, interrupted: verify.Interrupt
) -> tuple[int, str]:
    if config.runtime != "apptainer":
        return 1, "image: failed reason=runtime_missing"
    config = replace(config, sif_pull=True)
    began = time.monotonic()
    pulled = False
    verifier = verify.Verifier(config, tuning, log)
    prove = lru_cache(maxsize=1)(images.sif_prover(verifier, _PULL_JOB, digest_hex, interrupted))
    try:
        os.makedirs(config.sif_root, mode=0o700, exist_ok=True)
        if images.dir_problem(config.sif_root) is not None:
            return 1, "image: failed reason=pull_failed"
        # Agent.prepare sweeps jobs/ on startup. Give this independent command its own temporary
        # state root so a service restart cannot delete the scratch of a live pull.
        work = tempfile.mkdtemp(prefix=".image-pull-", dir=config.root)
        try:
            dirs = scratch.make_job_dirs(work, _PULL_JOB, "stage")

            def run_process(argv: list[str], env: dict[str, str], _label: str) -> int:
                nonlocal pulled
                pulled = True
                return _run_pull(argv, env, dirs.job, tuning, interrupted)

            images.ensure_sif(
                config,
                tuning,
                log,
                images.PullLocks(),
                digest_hex,
                _PULL_JOB,
                dirs.scratch,
                dirs.home,
                run_process,
                interrupted,
                prove,
            )
        finally:
            if not scratch.discard(work)[0]:
                raise OSError("image pull scratch could not be removed")
    except (images.ImageError, images.Unverified) as error:
        return 1, "image: failed reason=" + error.reason
    except images.Interrupted:
        return 1, "image: failed reason=interrupted"
    except OSError:
        return 1, "image: failed reason=pull_failed"

    label = _image_label(digest_hex, prove().layer)
    if pulled:
        return 0, "image: pulled {} seconds={}".format(label, int(time.monotonic() - began))
    return 0, "image: present " + label


def _run_pull(
    argv: list[str],
    env: dict[str, str],
    cwd: str,
    tuning: Tuning,
    interrupted: verify.Interrupt,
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
        close_fds=True,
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
