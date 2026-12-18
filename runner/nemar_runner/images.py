"""The container image of a job, and what the runner can prove about the runtime.

Apptainer runs `<sif_root>/<hex>.sif`, named by the image digest (`docs/images.md`). With
`verify_images` on (the default) the file is used only if it hashes to the layer of the SIF artifact
whose signature `verify.py` checked, and a missing file is pulled (`sif_pull`, on by default) by the
digest of that signed artifact, never by a tag, into a hidden, per-process `.part` name, hashed, and then
renamed into place under a lock held across runner processes, so a half-written or unsigned image is
never run and two jobs for the same image never pull it twice. With `verify_images` off (a loopback
development stack only) the old rule stands: the pull is by the mutable tag and nothing is checked.
Docker and Podman pull by digest inside the launcher, after `verify.py` has checked that digest.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import hashlib
import json
import os
import stat
import subprocess
import threading
import time
from collections.abc import Generator
from functools import partial
from typing import TYPE_CHECKING, Callable, NamedTuple

from .config import Config, Tuning
from .logs import Log

if TYPE_CHECKING:
    from .verify import Verifier

SIF_REPOSITORY = "oras://ghcr.io/nemarorg/nemar-python-sif"

# The flags of the command the runner uses to prove cgroup delegation (docs/runner.md): a container
# that is given a memory and a CPU limit and prints the memory limits it is under (PROBE_COMMAND).
# The same isolation the launcher gives a job (`--containall --cleanenv --no-home --no-mount
# bind-paths`), so the image never runs with the host's home directory or environment.
PROBE_FLAGS = (
    "--containall",
    "--cleanenv",
    "--no-home",
    "--no-mount",
    "bind-paths",
    "--memory",
    "64M",
    "--cpus",
    "1",
)

PROBE_MEMORY_BYTES = 64 * 1024 * 1024
# What the probe container runs (with `/bin/sh -c`): every `memory.max` from its own control group up
# to the top of the hierarchy, read through the host's cgroup v2 tree at `/sys/fs/cgroup` (rootless
# Apptainer uses no control group namespace, so `/proc/self/cgroup` names the full host path). The
# limit is proven applied only when the lowest number printed is 64 MiB: an exit status of 0 is not
# enough, since the runtime can carry on without its control group. A container whose own group is
# not visible prints nothing, and the probe fails closed.
PROBE_SCRIPT = (
    'p=; while IFS= read -r l; do case "$l" in 0::*) p="${l#0::}";; esac; done </proc/self/cgroup; '
    'while [ -n "$p" ] && [ "$p" != / ]; do cat "/sys/fs/cgroup$p/memory.max" 2>/dev/null; '
    'p="${p%/*}"; done; exit 0'
)
PROBE_COMMAND = ("/bin/sh", "-c", PROBE_SCRIPT)


class ImageError(Exception):
    """The image cannot be made available; the message is a fixed phrase for the log."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class Interrupted(Exception):
    """The job was stopped (cancelled, lease lost, runner stopping) while the image was pulled."""


class Unverified(Exception):
    """The image cannot be shown to be the one the workflow signed. ``reason`` is one of the fixed words
    of the `image_unverified` log line (`verify.REASONS`); ``why`` is an optional second word for the
    log; ``stderr`` is what cosign said, for a test to show on failure, never logged."""

    def __init__(self, reason: str, why: str | None = None, stderr: bytes = b"") -> None:
        super().__init__(reason)
        self.reason = reason
        self.why = why
        self.stderr = stderr


class SifProof(NamedTuple):
    """What a verified signature of the SIF artifact gives the runner: the artifact's manifest digest
    (the one cosign named) and the digest of its one layer, the SIF file itself (both `sha256:<hex>`)."""

    manifest: str
    layer: str


def sif_prover(
    verifier: Verifier, job_id: str, digest_hex: str, interrupted: Callable[[], str | None]
) -> Callable[[], SifProof]:
    """Bind the signed SIF proof that a job or an explicit pull asks for."""
    return partial(verifier.sif_proof, job_id, digest_hex, interrupted)


_CHUNK_BYTES = 1024 * 1024


def file_sha256(path: str, interrupted: Callable[[], str | None]) -> str:
    """The SHA-256 of a file, as hex, read a megabyte at a time; ``Interrupted`` when the job is
    stopped while it reads (an image is hundreds of megabytes)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            reason = interrupted()
            if reason is not None:
                raise Interrupted(reason)
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def trusted_which(name: str, tuning: Tuning) -> tuple[str | None, str | None]:
    """``(path, None)`` for the first `name` on the launch PATH, or ``(None, why)``.

    Every directory of the launch PATH up to and including the one that holds `name` must be owned by
    the user or root and not writable by group or others (one that is would let someone put a program
    ahead of it), and so must the program (after links) and the directory it really lives in."""
    for directory in tuning.launch_path.split(os.pathsep):
        if not directory or not os.path.isdir(directory):
            continue
        problem = _unsafe_path(directory)
        if problem is not None:
            return None, "a launch PATH directory {}".format(problem)
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            real = os.path.realpath(candidate)
            for path in (real, os.path.dirname(real)):
                problem = _unsafe_path(path)
                if problem is not None:
                    return None, "{} {}".format(name, problem)
            return candidate, None
    return None, "no {} on the launch PATH".format(name)


def runtime_binary(config: Config, tuning: Tuning) -> str | None:
    """The runtime's executable on the launch PATH, or None (absent or not trusted). Apptainer also
    answers to `singularity`."""
    names = {"apptainer": ("apptainer", "singularity")}.get(config.runtime, (config.runtime,))
    for name in names:
        found, _why = trusted_which(name, tuning)
        if found:
            return found
    return None


def runtime_version(binary: str, tuning: Tuning, config: Config) -> str | None:
    """The first line of `<runtime> --version`, printable ASCII, at most 80 characters. Under Podman
    the call carries the prevention every runner call of Podman carries (`containers.engine_call`),
    and a Podman whose prevention cannot be had is not run (None)."""
    from . import containers  # it imports this module

    call = containers.engine_call(config, tuning)
    if call is None:
        return None
    try:
        done = subprocess.run(
            [binary, *call.flags, "--version"],
            capture_output=True,
            timeout=30,
            check=False,
            stdin=subprocess.DEVNULL,
            env=call.env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = done.stdout.decode("utf-8", "replace").strip().splitlines()
    if done.returncode != 0 or not lines:
        return None
    return "".join(c for c in lines[0] if " " <= c <= "~")[:80]


class PullLocks:
    """One lock per image file, held across jobs AND runner processes (an advisory `flock` on a file
    beside the image), so concurrent jobs for one image pull it once and one runner can never publish
    another's partial file. Waiting for it is interruptible."""

    @contextlib.contextmanager
    def hold(
        self, sif_root: str, digest_hex: str, interrupted: Callable[[], str | None]
    ) -> Generator[int, None, None]:
        path = os.path.join(sif_root, ".{}.sif.lock".format(digest_hex))
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    reason = interrupted()
                    if reason is not None:
                        raise Interrupted(reason) from None
                    time.sleep(0.05)
            yield fd
        finally:
            os.close(fd)  # closing the descriptor releases the lock


# A process runner: argv, environment, a label for the log -> exit status (raises Interrupted when
# the job is stopped, and kills the process it started before it does).
RunProcess = Callable[[list[str], dict[str, str], str], int]


def sif_path(config: Config, digest_hex: str) -> str:
    return os.path.join(config.sif_root, digest_hex + ".sif")


def _present(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _layer_hex(proof: SifProof) -> str:
    return proof.layer[len("sha256:") :]


def ensure_sif(
    config: Config,
    tuning: Tuning,
    log: Log,
    locks: PullLocks,
    digest_hex: str,
    job_id: str,
    scratch: str,
    home: str,
    run_process: RunProcess,
    interrupted: Callable[[], str | None],
    prove: Callable[[], SifProof] | None = None,
) -> str:
    """The path of the image file.

    ``prove`` is None when verification is off: the file is used as it is, and with `sif_pull` true a
    missing one is pulled by the mutable tag with no check (a loopback development stack only).

    With ``prove`` (verification on) it returns the proof of the signed SIF artifact (``verify.py``),
    and then a file that is already there is used only if it hashes to the proof's layer, and one that
    is not is refused as ``Unverified("layer_mismatch")`` and left alone: the runner never deletes or
    replaces an image it did not write. A missing file is pulled by the manifest digest the signature
    named, and renamed into place only if the part file hashes to that layer.

    With `sif_pull` false a missing file is an ``ImageError`` before anything is verified.
    ``Interrupted`` when the job is stopped while it waits, verifies, hashes or pulls."""
    final = sif_path(config, digest_hex)
    if _present(final):
        if prove is None:
            return final
        return check_layer(final, prove().layer, interrupted)
    if not config.sif_pull:
        raise ImageError("pull_disabled", "the image file is not in sif_root and sif_pull is off")
    with locks.hold(config.sif_root, digest_hex, interrupted):
        return ensure_sif_locked(
            config, tuning, log, digest_hex, job_id, scratch, home, run_process, interrupted, prove
        )


def ensure_sif_locked(
    config: Config,
    tuning: Tuning,
    log: Log,
    digest_hex: str,
    job_id: str,
    scratch: str,
    home: str,
    run_process: RunProcess,
    interrupted: Callable[[], str | None],
    prove: Callable[[], SifProof] | None,
) -> str:
    """Ensure a SIF while the caller holds its pull lock and allows an explicit pull."""
    final = sif_path(config, digest_hex)
    if _present(final):
        if prove is None:
            return final  # another job or runner pulled it while this one waited
        return check_layer(final, prove().layer, interrupted)
    binary = runtime_binary(config, tuning)
    if binary is None:
        raise ImageError("runtime_missing", "no container runtime on the launch PATH")
    # the signature comes first: nothing is pulled that was not signed
    proof = prove() if prove is not None else None
    # the lock is held, so any other part file of this image is a dead run's
    for stale in glob.glob(
        os.path.join(glob.escape(config.sif_root), ".{}.sif.*.part".format(digest_hex))
    ):
        _remove(stale)
    part = os.path.join(config.sif_root, ".{}.sif.{}.part".format(digest_hex, os.getpid()))
    if proof is not None:
        source = "{}@{}".format(SIF_REPOSITORY, proof.manifest)
    else:
        source = "{}:sha256-{}".format(SIF_REPOSITORY, digest_hex)
    argv = [binary, "pull", part, source]
    cache = os.path.join(scratch, "runtime-cache")
    temporary = os.path.join(scratch, "runtime-tmp")
    os.makedirs(cache, mode=0o700, exist_ok=True)
    os.makedirs(temporary, mode=0o700, exist_ok=True)
    env = {
        "PATH": tuning.launch_path,
        "LANG": "C.UTF-8",
        "HOME": home,
        "APPTAINER_CACHEDIR": cache,
        "APPTAINER_TMPDIR": temporary,
        "SINGULARITY_CACHEDIR": cache,
        "SINGULARITY_TMPDIR": temporary,
    }
    log.info("image_pull_started", job=job_id, image=digest_hex[:12])
    try:
        status = run_process(argv, env, "image_pull")
        if status != 0:
            raise ImageError("pull_failed", "the image pull failed")
        if not os.path.isfile(part) or os.path.getsize(part) == 0:
            raise ImageError("pull_empty", "the image pull wrote nothing")
        if proof is not None and file_sha256(part, interrupted) != _layer_hex(proof):
            raise Unverified("layer_mismatch", "pulled")
        os.replace(part, final)
    except BaseException:
        _remove(part)
        raise
    log.info("image_pull_finished", job=job_id, image=digest_hex[:12])
    return final


def check_layer(path: str, layer: str, interrupted: Callable[[], str | None]) -> str:
    """``path`` if it hashes to the proof's layer, else ``Unverified``."""
    if "sha256:" + file_sha256(path, interrupted) != layer:
        raise Unverified("layer_mismatch", "placed")
    return path


def _remove(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def first_sif(sif_root: str) -> str | None:
    try:
        names = sorted(
            n for n in os.listdir(sif_root) if n.endswith(".sif") and not n.startswith(".")
        )
    except OSError:
        return None
    return os.path.join(sif_root, names[0]) if names else None


# Why a probe said no, one word each (the `limits_probe_failed` log line, and doctor's note):
PROBE_NOT_RUN = "not_run"  # the runtime could not be started, or timed out
PROBE_NO_SHELL = "no_shell"  # the runtime failed and said the image's /bin/sh is missing
PROBE_EXIT = "runtime_failed"  # the runtime exited non-zero for another reason
# exit 0 and no number: no `cat`, or the container's group not visible
PROBE_NO_OUTPUT = "no_output"
PROBE_NOT_LIMITED = "not_limited"  # numbers, but the lowest is not the 64 MiB asked for


def probe_limits(binary: str, sif: str, tuning: Tuning, home: str) -> bool:
    """Whether the limits probe passes (`run_probe`)."""
    return run_probe(binary, sif, tuning, home) is None


def run_probe(binary: str, sif: str, tuning: Tuning, home: str) -> str | None:
    """None when `<runtime> exec <isolation flags> --memory 64M --cpus 1 <sif> /bin/sh -c <PROBE_SCRIPT>`
    exits 0 AND the container reports a memory limit of exactly 64 MiB (`limit_applied`): the proof
    that cgroup delegation lets the runtime apply a job's limits, and so that
    `NEMAR_ENFORCE_LIMITS=1` is honest; else the one word of why (`PROBE_*`). The environment is `PATH`, `LANG`, `HOME` and
    `containers.cgroup_environment()`: the user's checked `XDG_RUNTIME_DIR` and the session bus
    derived from it, over which rootless Apptainer reaches the user's systemd instance."""
    from . import containers  # it imports this module

    argv = [binary, "exec", *PROBE_FLAGS, sif, *PROBE_COMMAND]
    env = {"PATH": tuning.launch_path, "LANG": "C.UTF-8", "HOME": home}
    env.update(containers.cgroup_environment())
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            timeout=tuning.probe_timeout_seconds,
            check=False,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return PROBE_NOT_RUN
    if done.returncode != 0:
        return PROBE_NO_SHELL if _shell_missing(done.stderr) else PROBE_EXIT
    if limit_applied(done.stdout):
        return None
    return PROBE_NOT_LIMITED if _numbers(done.stdout) else PROBE_NO_OUTPUT


def _shell_missing(stderr: bytes) -> bool:
    """Whether the runtime's error says `/bin/sh` is missing: a line naming it together with "no such
    file" or "not found" (case-insensitive). A line that only echoes the command is not enough."""
    for line in stderr.decode("utf-8", "replace").lower().splitlines():
        if "/bin/sh" in line and ("no such file" in line or "not found" in line):
            return True
    return False


def _numbers(output: bytes) -> list[int]:
    return [int(line) for line in output.decode("ascii", "replace").split() if line.isdigit()]


def limit_applied(output: bytes) -> bool:
    """Whether the probe's output (one `memory.max` value a line) shows the 64 MiB limit applied: the
    lowest number in it is exactly `PROBE_MEMORY_BYTES`. `max` lines (no limit) are not numbers, and
    an output with no number at all is no."""
    numbers = _numbers(output)
    return bool(numbers) and min(numbers) == PROBE_MEMORY_BYTES


class Limits:
    """Whether the runtime's own limits can be asked for (`NEMAR_ENFORCE_LIMITS=1`).

    Proven once per process, by a real probe against the first image available; Docker and Podman
    are never claimed (docs/runner.md: the launcher owns their flags). A no is logged with its reason
    (`limits_probe_failed`). A yes holds only while the cgroup environment the probe was given
    (`containers.cgroup_environment`: the checked runtime directory and the session bus) is unchanged:
    it is re-read at each launch, and when it differs the launch runs unenforced
    (`limits_environment_changed`) and the next launch probes again. A no is re-probed at once when
    that environment differs from the one it was probed with (the bus appeared after start).
    """

    def __init__(self, config: Config, tuning: Tuning, log: Log) -> None:
        self._config = config
        self._tuning = tuning
        self._log = log
        self._lock = threading.Lock()
        self._answer: bool | None = None
        self._probed_with: dict[str, str] = {}

    def proven(self, sif: str, home: str) -> bool:
        from . import containers  # it imports this module

        if self._config.runtime != containers.APPTAINER:
            return False
        with self._lock:
            now = containers.cgroup_environment()
            if self._answer is not None and now != self._probed_with:
                # the runtime directory or the bus changed since the answer: after a yes, not proven
                # for this launch (the next one probes again); after a no, probe again now
                self._log.warn("limits_environment_changed", was=self._answer)
                was = self._answer
                self._answer = None
                if was:
                    return False
            if self._answer is None:
                binary = runtime_binary(self._config, self._tuning)
                why = (
                    PROBE_NOT_RUN if binary is None else run_probe(binary, sif, self._tuning, home)
                )
                self._answer = why is None
                self._probed_with = now
                if why is not None:
                    self._log.warn("limits_probe_failed", reason=why)
                self._log.info("limits_probed", enforced=self._answer)
            return self._answer


# The launcher's engine preflight (nemar-process PR #21, DM-10): `nemar_launch.runtime.engine_preflight(
# engine_path, engine_name) -> (limits_enforceable, mode_accepted)`. The runner calls the launcher's own
# function, in a child process run the way the launcher is (`python3 -I -S`), so doctor and the
# launcher can never disagree about an engine. The interface is the one the card names; until the
# function is in the launcher, both answers are no.
_PREFLIGHT_BOOT = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); "
    "from nemar_launch import runtime; "
    "limits, mode = runtime.engine_preflight(sys.argv[2], sys.argv[3]); "
    "print(json.dumps([bool(limits), bool(mode)]))"
)


def engine_preflight(
    config: Config, binary: str, python: str, tuning: Tuning
) -> tuple[bool, bool, str]:
    """``(limits enforceable, mode accepted, note)`` from the launcher's preflight. Under Podman the
    child also gets the user's checked `XDG_RUNTIME_DIR` (`containers.user_runtime_dir`), which the
    launcher's prevention needs: without it the launcher does not run Podman and answers no."""
    from . import containers  # it imports this module

    env = {"PATH": tuning.launch_path, "LANG": "C.UTF-8"}
    runtime_dir = containers.user_runtime_dir() if config.runtime == containers.PODMAN else None
    if runtime_dir is not None:
        env["XDG_RUNTIME_DIR"] = runtime_dir
    try:
        done = subprocess.run(
            [
                python,
                "-I",
                "-S",
                "-c",
                _PREFLIGHT_BOOT,
                config.launcher_dir,
                binary,
                config.runtime,
            ],
            capture_output=True,
            timeout=tuning.probe_timeout_seconds,
            check=False,
            stdin=subprocess.DEVNULL,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return False, False, "the preflight did not run"
    if done.returncode != 0:
        return False, False, "the launcher has no engine preflight, or it failed"
    try:
        limits, mode = json.loads(done.stdout.decode("utf-8"))
    except (ValueError, TypeError):
        return False, False, "the preflight gave no answer"
    return limits is True, mode is True, ""


def _unsafe_path(path: str) -> str | None:
    """Why ``path`` (a file or a directory) cannot be trusted to run as the user, or None: written
    by group or others, or owned by neither the user nor root."""
    try:
        info = os.stat(path)
    except OSError:
        return "cannot be read"
    if info.st_uid not in (0, os.getuid()):
        return "is owned by someone else"
    if info.st_mode & 0o022:
        return "can be written by group or others"
    return None


def resolve_python(tuning: Tuning) -> str | None:
    """The `python3` the launcher is started with: the first on the launch PATH, if it is trusted.
    The agent pins this path at start and every job uses it."""
    return trusted_which("python3", tuning)[0]


def python_problem(tuning: Tuning) -> str | None:
    """Why the launch PATH's `python3` cannot start the launcher, or None: it is missing, it or a
    directory of the PATH is not trusted (see ``trusted_which``), or it is older than Python 3.9."""
    python, why = trusted_which("python3", tuning)
    if python is None:
        return why
    try:
        done = subprocess.run(
            [
                python,
                "-I",
                "-S",
                "-c",
                "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)",
            ],
            capture_output=True,
            timeout=30,
            check=False,
            stdin=subprocess.DEVNULL,
            env={"PATH": tuning.launch_path, "LANG": "C.UTF-8"},
        )
    except (OSError, subprocess.SubprocessError):
        return "python3 does not run"
    return None if done.returncode == 0 else "python3 is older than 3.9"


def tree_problem(directory: str) -> str | None:
    """Why a directory of code (`launcher_dir`) cannot be trusted, or None: it, or anything under it,
    is owned by someone else (neither the user nor root), can be written by group or others, or is a link."""
    problem = _unsafe_path(directory)
    if problem is not None:
        return "the directory {}".format(problem)
    for here, names, files in os.walk(directory, followlinks=False):
        for name in [*names, *files]:
            path = os.path.join(here, name)
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode):
                return "{} is a link".format(os.path.relpath(path, directory))
            if info.st_uid not in (0, os.getuid()):
                return "{} is owned by someone else".format(os.path.relpath(path, directory))
            if info.st_mode & 0o022:
                return "{} can be written by group or others".format(
                    os.path.relpath(path, directory)
                )
    return None


def dir_problem(path: str) -> str | None:
    """Why `sif_root` (images the runner will run) cannot be trusted, or None: it is not the user's
    own directory, or group or others can write to it."""
    try:
        info = os.stat(path)
    except OSError:
        return "does not exist"
    if not stat.S_ISDIR(info.st_mode):
        return "is not a directory"
    if info.st_uid != os.getuid():
        return "is not owned by the user"
    if info.st_mode & 0o022:
        return "can be written by group or others"
    return None
