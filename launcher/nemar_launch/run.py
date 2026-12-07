"""Running the entry in a container isolated from the host, and reading back what it left.

THE CONTAINER BOUNDARY. This module is the one place the ``apptainer exec`` (or ``singularity
exec``) command line is built. It is a security boundary, and ``tests/launcher/test_run.py`` pins
its exact arguments and bind table, and ``tests/launcher/test_container.py`` checks them against a
real runtime:

    exec --containall --cleanenv --no-home --no-mount bind-paths --pwd /work
         --bind <out>/work:/work  --bind <scratch>/tmp:/tmp
         [--bind <scratch>/code:/code:ro]  [--bind <dataset dir>:/data/<id>:ro ...]
         [--bind <scratch>/serving-index:/data/serving-index:ro]
         [--bind <scratch>/derived:/data/derived:ro]
         --bind /etc/resolv.conf:/etc/resolv.conf:ro
         [--nv]  --env <allowlisted>=<value> ...  --env NEMAR_OUT=/work/outputs
         [--env NEMAR_DEVICE=<cpu|cuda> --env NEMAR_DEVICE_REASON=<word> [--env NEMAR_GPU_MEMORY_MB=<n>]]
         <sif>  <entry or command> <args>

* ``--containall`` (contain, clean environment, private PID and IPC namespaces), ``--cleanenv``
  and ``--no-home`` are repeated on purpose: each is a line a reviewer can see and a test can
  mutate. The host's home directory and ``/tmp`` are not shared.
* The ONLY writable host directories are ``work`` and ``work/tmp``. The launcher directory (result,
  provenance, manifest, log) is a sibling of ``work`` and is never mounted, so the container cannot
  see or change it. Code and datasets stage in node-local scratch, never in the archived directory,
  and are mounted read-only.
* The ONLY host file is ``/etc/resolv.conf``, read-only, so the container can resolve host names
  (``resolv_bind``): its source, links resolved, must be a regular file owned by root or the
  ``systemd-resolve`` account and writable by no one else, or the job ends ``bind_source_unsafe``.
* The container's environment is exactly the job's allowlisted variables plus ``NEMAR_OUT``: no
  value is read from the host. The runtime process itself is also given a short allowlist of host
  variables, not the launcher's environment, because ``APPTAINERENV_*`` / ``SINGULARITY_BIND``
  style variables in the launcher's environment would otherwise be honoured by the runtime.
* ``--nv`` only when ``resources.gpus`` is above zero, and, when a runner decided the device
  (``settings.Device``), only for a ``cuda`` decision: ``--nv`` and ``CUDA_VISIBLE_DEVICES`` set to the
  one GPU the runner named, never the scheduler's value; a ``cpu`` decision passes neither. The container
  then also gets ``NEMAR_DEVICE``, ``NEMAR_DEVICE_REASON`` and, for ``cuda``, ``NEMAR_GPU_MEMORY_MB``
  after ``NEMAR_OUT``: launcher-owned, the specification's allowlist cannot name them. Without a
  decision (Tapis, SLURM, a job with no GPU) the command line is what it always was.

After the container exits the launcher removes every symlink and special file under ``work/``
(recorded in the log) and hashes ``work/outputs`` into the manifest itself: the container's own
claims about its files are never read.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import pwd
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, NamedTuple

from . import entry_tail, net, spec
from .codes import (
    CONTAINER_CODE,
    CONTAINER_DATA,
    CONTAINER_DERIVED,
    CONTAINER_OUTPUTS,
    CONTAINER_SERVING_INDEX,
    CONTAINER_WORK,
    ENGINE_RUNTIMES,
    ENV_CONTAINER_RUNTIME,
    ENV_DEVICE,
    ENV_DEVICE_REASON,
    ENV_GPU_MEMORY_MB,
    ENV_OUT,
    ENV_SIF_ROOT,
    LOG_FILE,
    OUTPUTS_REQUEST_MAX_BYTES,
    Env,
    Failure,
    Stopped,
)
from .provenance import Log, image_missing
from .settings import Device, Limits, check_device, read_settings
from .stage import Staged

# A SIGTERM within this many seconds of the job's end time is the time limit, not a cancellation.
TIME_LIMIT_MARGIN = 120
# How long the PID namespace preflight may take.
PREFLIGHT_SECONDS = 120
# After a SIGTERM the container gets this long to stop before the whole group is killed. Slurm
# follows its SIGTERM with a SIGKILL after its own wait, and the record must be written before that.
TERM_GRACE_SECONDS = 10
# What the kernel sends the container child when the launcher dies (Linux `PR_SET_PDEATHSIG`):
# SIGKILL under Apptainer, whose starter's death ends the container's namespace, and SIGTERM under
# Docker and Podman, whose client forwards it to the container (a SIGKILL of the client would leave
# the container running, to the runner's labeled removal).
DEATH_SIGNAL_APPTAINER = int(signal.SIGKILL)
DEATH_SIGNAL_ENGINE = int(signal.SIGTERM)
_PR_SET_PDEATHSIG = 1
# The kernel's count of out-of-memory kills (``oom_kill``, Linux 4.13 and later) is in this file. It
# is the whole host's, control groups included, and no namespace hides it.
VMSTAT = "/proc/vmstat"
# A rise of that count counts for the container only this close to its end (or since it started, if
# that is closer): the kill of a container's only process ends the container, and the engine's client
# returns soon after. Measured for nemarOrg/nemar-process#168 (GitHub-hosted runners, Docker 29,
# 768 kills), from the count rising to the client returning: 0.08 to 0.11 s for the 7 kills whose
# flag the engine lost, at most 0.79 s for any kill, and longer the more memory there is to free
# (medians of 0.10 s under a 128 MB limit, 0.23 s under 2 GB, 0.51 s under 6 GB, so about 0.07 s
# for each GB). 3 s is nearly four times the largest delay measured and, by that slope, covers a
# container of about 35 GB; no larger one was measured, and a kill the engine lost for one that
# takes longer to end is `entry_failed`, as every such kill was before the count was read. The
# window is this narrow because the count is the whole host's: on a shared host another process's
# kill inside it makes a job's own non-memory 137 read as `out_of_memory`. With a reading kept
# every OOM_SAMPLE_SECONDS, taken on the 0.2 s poll of `run_container`, the baseline is between 3
# and about 4.2 seconds old.
OOM_WINDOW_SECONDS = 3.0
# How far apart the readings kept while the container runs are.
OOM_SAMPLE_SECONDS = 1.0
_CUDA_VALUE = re.compile(r"[A-Za-z0-9,:_.-]{1,128}")
# What Python runs inside the image for `runtime: python`. The image provides it on its PATH.
IMAGE_PYTHON = "python"
# The host variables the container runtime process is given. Nothing else of the launcher's
# environment reaches it (in particular no *ENV_* or *_BIND variable that would be passed on), except
# ``DBUS_SESSION_BUS_ADDRESS``, derived from ``XDG_RUNTIME_DIR`` (``session_bus_address``).
HOST_PASSTHROUGH = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
)
ENV_RUNTIME_DIR = "XDG_RUNTIME_DIR"
# Never passed through: derived from the checked ``XDG_RUNTIME_DIR`` (``session_bus_address``).
ENV_SESSION_BUS = "DBUS_SESSION_BUS_ADDRESS"
# The bytes a D-Bus address may carry unescaped (a subset of the specification's optional set).
_BUS_PATH = re.compile(r"[-0-9A-Za-z_/.]+")
# The runtimes that reach the user's systemd instance over the session bus (None: Apptainer, unset).
_BUS_RUNTIMES = (None, "apptainer", "podman")
RUNTIME_BINARIES = ("apptainer", "singularity")
_LOG_LIMIT = 100


# ---- finding the runtime and the image ------------------------------------------------------------


def find_runtime(env: Env, names: tuple[str, ...] = RUNTIME_BINARIES) -> tuple[str, str]:
    """The first of ``names`` (``apptainer``, ``singularity``) on the launcher's PATH: (name, path)."""
    search = env.get("PATH", "") or ""
    for name in names:
        for directory in search.split(os.pathsep):
            candidate = os.path.join(directory or ".", name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return name, candidate
    raise Failure(
        "runtime_error", "no_container_runtime", "no {} on PATH".format(" or ".join(names))
    )


def resolve_sif(job: spec.Job, env: Env, log: Log) -> str:
    """The image file: ``image.sif`` (the digest-named basename) under ``NEMAR_SIF_ROOT``.

    There is no fallback: an unset or empty root is ``image_missing`` (``sif_root_unset`` in the log),
    a working directory is never searched. The resolved file must stay under the real root
    (``realpath`` containment), so a symlink cannot lead out of it (``sif_outside_root``), and be a
    file (``sif_absent``).
    """
    root = env.get(ENV_SIF_ROOT)
    if not root:
        raise image_missing(log, "sif_root_unset")
    path = os.path.join(root, job.image["sif"])
    real_root = os.path.realpath(root)
    real = os.path.realpath(path)
    if os.path.commonpath([real_root, real]) != real_root:
        raise image_missing(log, "sif_outside_root")
    if not os.path.isfile(real):
        raise image_missing(log, "sif_absent")
    return path


def runtime_version(
    path: str,
    env: Env,
    python_version: str,
    argv: list[str] | None = None,
    environment: dict[bytes, bytes] | None = None,
) -> str:
    """Free text for humans: the runtime's own version line and the host Python. Never parsed.

    ``argv`` and ``environment``, when given, are the engine's own call (Podman's ``--version``
    carries its prevention, ``runtime.Engine``); otherwise ``<path> --version`` with
    ``runtime_environment``."""
    try:
        done = subprocess.run(
            argv if argv is not None else [path, "--version"],
            env=environment if environment is not None else runtime_environment(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
        )
        line = (
            done.stdout.decode("utf-8", "replace").strip().splitlines()[0]
            if done.stdout.strip()
            else ""
        )
    except (OSError, subprocess.SubprocessError):
        line = ""
    name = os.path.basename(path)
    text = "{}; python {}".format(line or name + " unknown", python_version)
    return "".join(c for c in text if " " <= c <= "~")[:128] or "unknown"


def private_dir(path: str) -> bool:
    """An absolute path to a directory (not a link) the user owns with mode 0700."""
    if not os.path.isabs(path):
        return False
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o700
    )


def session_bus_address(env: Env) -> str | None:
    """``unix:path=<XDG_RUNTIME_DIR>/bus`` when ``XDG_RUNTIME_DIR`` is a directory (not a link) the user
    owns with mode 0700 and ``bus`` in it is a socket (not a link) the user owns, else None. Rootless
    Apptainer (and Podman) apply ``--memory`` and ``--cpus`` under cgroup v2 through the user's systemd
    instance, reached over this bus. The value is derived, never read: an inherited
    ``DBUS_SESSION_BUS_ADDRESS`` is ignored, and a path a D-Bus address would need escaped is refused."""
    runtime_dir = env.get(ENV_RUNTIME_DIR)
    if not runtime_dir or not private_dir(runtime_dir):
        return None
    path = os.path.join(runtime_dir, "bus")
    if _BUS_PATH.fullmatch(path) is None:
        return None
    try:
        info = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        return None
    return "unix:path=" + path


def runtime_environment(env: Env) -> dict[bytes, bytes]:
    """The environment of the runtime PROCESS: a short allowlist of host variables, and, under
    Apptainer and Podman (``NEMAR_CONTAINER_RUNTIME`` unset, ``apptainer`` or ``podman``; never Docker,
    whose daemon applies the limits), ``DBUS_SESSION_BUS_ADDRESS`` only as ``session_bus_address``
    derives it; nothing else."""
    mapping = env.mapping()
    environment = {
        name.encode(): mapping[name.encode()]
        for name in HOST_PASSTHROUGH
        if name.encode() in mapping
    }
    bus = session_bus_address(env) if env.get(ENV_CONTAINER_RUNTIME) in _BUS_RUNTIMES else None
    if bus is not None:
        environment[ENV_SESSION_BUS.encode()] = bus.encode()
    return environment


# ---- the command line -----------------------------------------------------------------------------


def entry_argv(job: spec.Job) -> list[str]:
    """What runs inside the container, as the runtime receives it."""
    if job.command is not None:
        return list(job.command) + list(job.args)
    assert job.entry is not None
    entry = "{}/{}".format(CONTAINER_CODE, job.entry)
    if job.runtime == "python":
        return [IMAGE_PYTHON, entry, *list(job.args)]
    return [entry, *list(job.args)]


def env_argument(name: str, value: str) -> str:
    """One ``--env`` argument. The runtime reads the flag as a CSV record, so a value holding a
    comma or a double quote is quoted as CSV (the quote doubled); anything else is passed as is."""
    pair = "{}={}".format(name, value)
    if any(c in pair for c in ',"\r\n'):
        pair = '"' + pair.replace('"', '""') + '"'
    return pair


class Bind(NamedTuple):
    """One bind mount: a host directory, where it appears inside, and whether it is read-only."""

    source: str
    dest: str
    read_only: bool

    def argument(self) -> str:
        return "{}:{}{}".format(self.source, self.dest, ":ro" if self.read_only else "")


def build_binds(
    job: spec.Job,
    work: str,
    tmp_dir: str,
    code_dir: str | None,
    staged: list[Staged],
    serving_index_dir: str | None = None,
    derived_dir: str | None = None,
) -> list[Bind]:
    """The whole bind table. ``work`` is the ONLY archived directory in it: ``/tmp`` is node-local
    scratch (user temporary files must not count against the shared account's quota), code,
    datasets, the staged serving index and the staged derivative files are read-only, and nothing
    else of the host is mounted."""
    binds = [Bind(work, CONTAINER_WORK, False), Bind(tmp_dir, "/tmp", False)]  # noqa: S108
    if code_dir is not None:
        binds.append(Bind(code_dir, CONTAINER_CODE, True))
    for name, held in zip(job.data_names, staged):
        binds.append(Bind(held.source, "{}/{}".format(CONTAINER_DATA, name), True))
    if serving_index_dir is not None:
        binds.append(Bind(serving_index_dir, CONTAINER_SERVING_INDEX, True))
    if derived_dir is not None:
        binds.append(Bind(derived_dir, CONTAINER_DERIVED, True))
    return binds


def check_bind_sources(binds: list[Bind]) -> None:
    """Immediately before the container runs: every bind source is a real directory, not a link.

    A path holding ``,`` or ``:`` is refused too: the runtime splits a bind argument on them.
    Anything else is ``bind_source_unsafe``.
    """
    for bind in binds:
        if "," in bind.source or ":" in bind.source:
            raise Failure("runtime_error", "bind_source_unsafe", "a bind source name is ambiguous")
        try:
            info = os.lstat(bind.source)
        except OSError:
            raise Failure(
                "runtime_error", "bind_source_unsafe", "a bind source is missing"
            ) from None
        if not stat.S_ISDIR(info.st_mode):
            raise Failure(
                "runtime_error", "bind_source_unsafe", "a bind source is not a real directory"
            )


# The one host FILE the container gets, read-only: the host's name resolution. The isolation flags
# leave the container's own /etc/resolv.conf empty on Ubuntu hosts with systemd-resolved (measured
# 2026-11, Apptainer 1.5.5), and a recipe that reads its Zarr stores over HTTPS then cannot resolve a
# host name. There the link resolves into /run/systemd/resolve, to a file the resolver writes as its
# own system account, so that account may own the file besides root.
RESOLV_CONF = "/etc/resolv.conf"
RESOLV_ACCOUNT = "systemd-resolve"


def resolv_owners(account: str) -> tuple[int, ...]:
    """The owners the resolver file may have: root, and ``account`` looked up by name; root alone when
    there is no such account."""
    try:
        return (0, pwd.getpwnam(account).pw_uid)
    except KeyError:
        return (0,)


def check_resolv_source(path: str, owners: tuple[int, ...]) -> None:
    """``path`` with its links resolved must be a regular file owned by one of ``owners`` with no group
    or other write bit, or the job ends ``bind_source_unsafe`` (a missing file too: a job that reads
    over the network could not run without it). The message names ``/etc/resolv.conf`` only, never
    the file it resolves to."""
    real = os.path.realpath(path)
    try:
        info = os.lstat(real)  # a link still here (a loop) is not a regular file
    except OSError:
        raise Failure(
            "runtime_error", "bind_source_unsafe", "/etc/resolv.conf is missing"
        ) from None
    if not stat.S_ISREG(info.st_mode):
        raise Failure(
            "runtime_error", "bind_source_unsafe", "/etc/resolv.conf is not a regular file"
        )
    if info.st_uid not in owners:
        raise Failure(
            "runtime_error",
            "bind_source_unsafe",
            "/etc/resolv.conf is not owned by root or the resolver",
        )
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise Failure(
            "runtime_error", "bind_source_unsafe", "/etc/resolv.conf is writable by group or others"
        )


def resolv_bind() -> Bind:
    """The resolver's bind, read-only at the same place, once its source has passed the check."""
    check_resolv_source(RESOLV_CONF, resolv_owners(RESOLV_ACCOUNT))
    return Bind(RESOLV_CONF, RESOLV_CONF, True)


# The isolation flags, each repeated on purpose (a reviewer can see them and a test can mutate them):
# `--containall` is contain, clean environment, private PID and IPC namespaces; `--no-mount
# bind-paths` turns off the site's own `bind path` entries, which would otherwise mount host
# directories into every container.
ISOLATION_FLAGS = ("--containall", "--cleanenv", "--no-home", "--no-mount", "bind-paths")


def build_argv(
    runtime: str,
    job: spec.Job,
    sif: str,
    binds: list[Bind],
    cuda: str | None = None,
    limits: Limits | None = None,
    device: Device | None = None,
) -> list[str]:
    check_device(device, job.gpus)
    if device is not None:  # the runner's decision replaces the scheduler's own view of the GPUs
        cuda = device.gpu_id if device.cuda else None
    argv = [runtime, "exec", *ISOLATION_FLAGS, "--pwd", CONTAINER_WORK]
    if limits is not None:  # the runtime's own cgroup limits, only when the runner proved them
        argv += ["--cpus", str(limits.cpus)]
        if limits.memory_mb is not None:
            argv += ["--memory", "{}M".format(limits.memory_mb)]
    for bind in binds:
        argv += ["--bind", bind.argument()]
    argv += ["--bind", resolv_bind().argument()]  # after the directory binds, checked first
    gpu = job.gpus > 0 if device is None else device.cuda
    if gpu:
        argv.append("--nv")
    for name, value in job.env.items():
        argv += ["--env", env_argument(name, value)]
    if cuda is not None:
        argv += ["--env", env_argument("CUDA_VISIBLE_DEVICES", cuda)]
    argv += ["--env", env_argument(ENV_OUT, CONTAINER_OUTPUTS)]
    argv += device_env_arguments(device)
    argv.append(sif)
    argv += entry_argv(job)
    return argv


def device_variables(device: Device | None) -> list[tuple[str, str]]:
    """The variables the container gets for a runner's decision, in order, or none without one:
    ``NEMAR_DEVICE``, ``NEMAR_DEVICE_REASON`` and, for ``cuda``, ``NEMAR_GPU_MEMORY_MB``. The recipe is
    told the device and the cap and nothing about the host: no index, no host name."""
    if device is None:
        return []
    found = [(ENV_DEVICE, device.device), (ENV_DEVICE_REASON, device.reason)]
    if device.cuda:
        found.append((ENV_GPU_MEMORY_MB, str(device.memory_mb)))
    return found


def device_env_arguments(device: Device | None) -> list[str]:
    """``--env NAME=value`` for each of ``device_variables`` (Apptainer's CSV record form)."""
    argv: list[str] = []
    for name, value in device_variables(device):
        argv += ["--env", env_argument(name, value)]
    return argv


# ---- the PID namespace -----------------------------------------------------------------------------

# Run inside the container by the preflight: exit 0 when its PID namespace is not the launcher's.
# The first line is a marker the test stand-in for the runtime recognises.
PID_NAMESPACE_PROBE = (
    "# nemar-pid-namespace-probe\n"
    "import os, sys\n"
    "try:\n"
    "    inside = os.readlink('/proc/self/ns/pid')\n"
    "except OSError:\n"
    "    sys.exit(4)\n"
    "sys.exit(3 if inside == sys.argv[1] else 0)\n"
)
_ALLOW_PID_NS = re.compile(r"^\s*allow\s+pid\s+ns\s*=\s*(\S*)", re.IGNORECASE)
_SYSCONFDIR = re.compile(r"^SYSCONFDIR=(\S.*)$", re.MULTILINE)
BUILDCFG_SECONDS = 10


class PidNamespaceSetting(NamedTuple):
    """What the runtime's configuration says: ``allowed`` is False when it forbids a PID namespace,
    True when it allows one, None when that cannot be told; ``source`` says which file or why not
    (it goes in the log, so the record is honest about which check ran)."""

    allowed: bool | None
    source: str


def buildcfg_sysconfdir(runtime_path: str, env: Env) -> str | None:
    """The runtime's own ``SYSCONFDIR``, from ``<runtime> buildcfg`` (None if it will not say)."""
    try:
        done = subprocess.run(
            [runtime_path, "buildcfg"],
            env=runtime_environment(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=BUILDCFG_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    found = _SYSCONFDIR.search(done.stdout.decode("utf-8", "replace"))
    return found.group(1).strip() if found else None


def runtime_config_paths(runtime_path: str, env: Env) -> list[str]:
    """Where the launcher looks for the runtime's configuration.

    If ``<runtime> buildcfg`` names the runtime's own ``SYSCONFDIR``, that directory is
    AUTHORITATIVE: the one path ``<SYSCONFDIR>/<runtime>/<runtime>.conf`` and nothing else, because
    another installation's file in ``/etc`` says nothing about this runtime. Only when ``buildcfg``
    is unavailable, or prints no ``SYSCONFDIR``, are the guesses used: beside the install prefix,
    ``/usr/local/etc`` and ``/etc``.
    """
    name = os.path.basename(runtime_path)
    sysconfdir = buildcfg_sysconfdir(runtime_path, env)
    if sysconfdir:
        return [os.path.join(sysconfdir, name, name + ".conf")]
    prefix = os.path.dirname(os.path.dirname(os.path.realpath(runtime_path)))
    return [
        os.path.join(prefix, "etc", name, name + ".conf"),
        "/usr/local/etc/{0}/{0}.conf".format(name),
        "/etc/{0}/{0}.conf".format(name),
    ]


def pid_namespace_setting(runtime_path: str, env: Env) -> PidNamespaceSetting:
    """``allow pid ns`` from the runtime's configuration (see ``runtime_config_paths``).

    ``no`` is False and ``yes`` is True; a configuration that does not mention it is the runtime's
    default, which is ``yes``. None, with the reason, when nothing can be relied on: no file found
    (where the runtime itself says its file is, that one missing is the answer and no other place
    is tried), a file that exists but cannot be read, or a setting that is neither ``yes`` nor
    ``no`` (a later line wins, as the runtime reads it).
    """
    paths = runtime_config_paths(runtime_path, env)
    authoritative = len(paths) == 1
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                lines = handle.read().splitlines()
        except OSError:
            return PidNamespaceSetting(None, "{} exists but cannot be read".format(path))
        value = None
        for line in lines:
            found = _ALLOW_PID_NS.match(line)
            if found:
                value = found.group(1).lower()
        if value in (None, "yes"):
            return PidNamespaceSetting(True, path)
        if value == "no":
            return PidNamespaceSetting(False, path)
        return PidNamespaceSetting(None, "{} has an ambiguous allow pid ns setting".format(path))
    if authoritative:
        return PidNamespaceSetting(
            None, "configuration not found at {}, where the runtime says it is".format(paths[0])
        )
    return PidNamespaceSetting(None, "configuration not found in the usual places")


def own_pid_namespace() -> str | None:
    """The identity of the launcher's PID namespace (``pid:[inode]``), None where /proc has none."""
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def require_pid_namespace(
    runtime_path: str,
    sif: str,
    job: spec.Job,
    layout: Layout,
    tmp_dir: str,
    env: Env,
    log: Log,
) -> None:
    """Before any user code runs: prove the container will not share the launcher's PID namespace.

    A shared one would let user code read the launcher's environment (the job token) from
    ``/proc``. This fails CLOSED: if the namespace cannot be verified, the job is refused with
    ``pid_namespace_unavailable``. Two checks, and the log says which one ran. The runtime's
    configuration, when it can be read, must not say ``allow pid ns = no``. For ``runtime: python``
    (whose image has a Python) a preflight then runs a probe in the job's own image with the same
    isolation flags, and the probe must report a namespace other than the launcher's (it cannot
    be told apart otherwise, since a runtime that is not allowed a PID namespace carries on
    without one); that proof stands even where the configuration cannot be found. A user image
    (``runtime: image``) has no Python we can count on, and where the launcher has no ``/proc`` to
    compare, so only the configuration can verify it: found, readable and saying ``yes``. A runtime
    that cannot start at all: ``runtime_unusable``.
    """
    setting = pid_namespace_setting(runtime_path, env)
    if setting.allowed is False:
        raise Failure(
            "runtime_error", "pid_namespace_unavailable", "the runtime's configuration forbids it"
        )
    ours = own_pid_namespace()
    if job.runtime != "python" or ours is None:
        if setting.allowed is True:
            log.info(
                "pid namespace: allowed by the runtime configuration {}; no preflight "
                "(a user image has no Python to count on, or this host has no /proc)".format(
                    setting.source
                )
            )
            return
        log.error("pid namespace cannot be verified: {}".format(setting.source))
        raise Failure(
            "runtime_error", "pid_namespace_unavailable", "it cannot be verified: no configuration"
        )
    binds = [Bind(layout.work, CONTAINER_WORK, False), Bind(tmp_dir, "/tmp", False)]  # noqa: S108
    check_bind_sources(binds)
    argv = [runtime_path, "exec", *ISOLATION_FLAGS, "--pwd", CONTAINER_WORK]
    for bind in binds:
        argv += ["--bind", bind.argument()]
    argv += ["--env", env_argument(ENV_OUT, CONTAINER_OUTPUTS), sif]
    argv += [IMAGE_PYTHON, "-c", PID_NAMESPACE_PROBE, ours]
    try:
        done = subprocess.run(
            argv,
            env=runtime_environment(env),
            cwd=layout.work,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=PREFLIGHT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise Failure("runtime_error", "runtime_unusable", "the preflight could not run") from None
    if done.returncode == 0:
        log.info(
            "pid namespace: proven by a preflight probe in the job's image "
            "(configuration: {})".format(setting.source)
        )
        return
    if done.returncode in (3, 4):
        raise Failure(
            "runtime_error", "pid_namespace_unavailable", "the container shares the PID namespace"
        )
    raise Failure("runtime_error", "runtime_unusable", "the preflight did not run")


class Layout(NamedTuple):
    """The output directory the launcher made: all three are created here, by the launcher."""

    out_dir: str
    work: str
    outputs: str
    launcher: str

    @property
    def log_path(self) -> str:
        return os.path.join(self.launcher, LOG_FILE)


def prepare_layout(out_dir: str) -> Layout:
    """Create ``work``, ``work/outputs`` and ``launcher`` with ``os.mkdir``, or refuse.

    If either of ``work`` and ``launcher`` already exists, whatever it is (a directory, a link),
    the launcher does not start: something else has been at work in the archived directory, and
    writing into it or mounting it could lead outside it. ``output_dir_not_empty``.
    """
    layout = Layout(
        out_dir,
        os.path.join(out_dir, "work"),
        os.path.join(out_dir, "work", "outputs"),
        os.path.join(out_dir, "launcher"),
    )
    try:
        os.mkdir(layout.work, 0o700)
        os.mkdir(layout.outputs, 0o700)
        os.mkdir(layout.launcher, 0o700)
    except OSError:
        raise Failure(
            "runtime_error", "output_dir_not_empty", "work or launcher already exists"
        ) from None
    return layout


# ---- signals --------------------------------------------------------------------------------------


_WAITID = getattr(os, "waitid", None)


def has_exited(child: subprocess.Popen[bytes]) -> bool:
    """Whether ``child`` has exited, WITHOUT reaping it where the system allows (``waitid`` with
    ``WNOWAIT``, on Linux): a reaped child's process id is free for another process to take, and the
    group kill that follows must not be able to hit a stranger. Where there is no ``waitid`` (macOS,
    which only a developer's machine is) it falls back to ``poll``, which reaps."""
    if _WAITID is not None:
        try:
            return _WAITID(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:  # already reaped elsewhere
            return True
    return child.poll() is not None


def wait_for_exit(child: subprocess.Popen[bytes], timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for ``child`` to exit, without reaping it (see ``has_exited``)."""
    deadline = time.monotonic() + timeout
    while True:
        if has_exited(child):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def end_group(child: subprocess.Popen[bytes]) -> int:
    """Kill whatever is left in ``child``'s session (its own children), THEN reap ``child``: its
    process id, which is the group's, is still ours while the group is signalled. Returns the
    child's wait status."""
    with contextlib.suppress(OSError, ProcessLookupError):
        os.killpg(child.pid, signal.SIGKILL)
    return child.wait()


class Terminator:
    """Records a SIGTERM, passes it to the container, and asks running phases to stop."""

    def __init__(self, own_deadline_only: bool = False) -> None:
        """``own_deadline_only`` (the standalone entry): only the launcher's own stop at the job's end
        time is ``time_limit``, and a signal is ``terminated`` whenever it comes (a person's Ctrl-C is
        never a time limit). The service default reads a SIGTERM near the end time as the scheduler's
        time limit."""
        self.stop = threading.Event()
        self.received: float | None = None
        self.by_deadline = False
        self.own_deadline_only = own_deadline_only
        self.child: subprocess.Popen[bytes] | None = None
        self._previous: dict[int, Any] = {}

    def _handle(self, _signum: int, _frame: Any) -> None:
        self.terminate(time.time())

    def terminate(self, now: float, deadline: bool = False) -> None:
        """What a SIGTERM is, taken at ``now`` (and what the job's end time is, when the launcher
        reaches it itself, ``deadline``): the first moment is the one recorded, the stop event is set,
        and the signal goes to the container."""
        if self.received is None:
            self.received = now
            self.by_deadline = deadline
        self.stop.set()
        self._forward()

    def _forward(self) -> None:
        """Pass the SIGTERM to the container's whole process group (it was started in a session of
        its own, so the group is the container and everything in it, and nothing of ours)."""
        child = self.child
        if child is not None and not has_exited(child):
            with contextlib.suppress(OSError, ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)

    def attach(self, child: subprocess.Popen[bytes]) -> None:
        self.child = child
        if self.received is not None:  # the signal arrived between starting the child and now
            self._forward()

    def detach(self) -> None:
        self.child = None

    def install(
        self, signals: tuple[int, ...] = (int(signal.SIGTERM),), keep_ignored: bool = False
    ) -> None:
        """Handle each of ``signals`` as a SIGTERM: the service's launcher takes SIGTERM only (Slurm's
        and the runner's); the standalone entry also takes SIGINT, SIGHUP and SIGQUIT (a person's
        Ctrl-C, a closed terminal, Ctrl-\\), which stop the job the same way. With ``keep_ignored``
        (standalone) a signal ignored when the launcher started stays ignored, as ``nohup`` asks."""
        try:
            for number in signals:
                if keep_ignored and signal.getsignal(number) is signal.SIG_IGN:
                    continue
                self._previous[number] = signal.signal(number, self._handle)
        except ValueError:  # not the main thread: nothing to install
            self.restore()

    def restore(self) -> None:
        for number, handler in self._previous.items():
            signal.signal(number, handler)
        self._previous.clear()


def end_time(env: Env) -> float | None:
    return read_settings(env).end_time


def terminated_failure(terminator: Terminator, env: Env) -> Failure:
    """The failure a SIGTERM is: ``time_limit`` within 120 s of the job's end, else a cancellation. For a
    terminator that counts only its own deadline (standalone), ``time_limit`` exactly when the launcher
    itself stopped the job at its end time."""
    if terminator.own_deadline_only:
        if terminator.by_deadline:
            return Failure("time_limit", None, "stopped at the job's time limit")
        return Failure("runtime_error", "terminated", "terminated by a signal")
    ends = end_time(env)
    if (
        ends is not None
        and terminator.received is not None
        and terminator.received >= ends - TIME_LIMIT_MARGIN
    ):
        return Failure("time_limit", None, "terminated at the job's time limit")
    return Failure("runtime_error", "terminated", "terminated before the time limit")


# ---- running --------------------------------------------------------------------------------------


class Outcome(NamedTuple):
    entry_exit_code: int
    failure: Failure | None


def _raise_oom_score() -> None:
    """In the child, before the runtime starts: make the container the kernel's first choice when
    memory runs out (raising ``oom_score_adj`` is allowed without privilege), so the OOM killer
    ends the entry and not the launcher that has to record it."""
    with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as handle:
        handle.write("1000")


def parent_death_signal(env: Env) -> int:
    """The signal the kernel sends the container child when the launcher dies: SIGTERM under Docker
    and Podman (the engine's client forwards it to the container), SIGKILL otherwise (Apptainer)."""
    if env.get(ENV_CONTAINER_RUNTIME) in ENGINE_RUNTIMES:
        return DEATH_SIGNAL_ENGINE
    return DEATH_SIGNAL_APPTAINER


def parent_death_hook(signum: int, parent: int) -> Callable[[], None] | None:
    """A function for ``Popen(preexec_fn=...)`` that asks the kernel to send the child ``signum``
    when the launcher dies (Linux ``prctl(PR_SET_PDEATHSIG)``, through ``ctypes``, as the runner
    does for the launcher), or None where the call does not exist (not Linux, no ``ctypes``).

    ``parent`` is the launcher's pid, taken BEFORE the fork. The kernel's signal only covers a
    parent that dies after the ``prctl``, so the hook also checks that the parent is still the one
    that forked and ends the child with status 1 at once if it is not. A ``prctl`` the kernel
    refuses raises in the child, before anything has run, and ``start_container`` says so and
    starts again without it. The ``ctypes`` work is done here, in the launcher, so the hook itself
    only makes two calls.

    The signal follows the THREAD that created the child, so the child must be created by a thread
    that lives as long as the launcher (``start_container`` insists on the main thread).
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
        # `prctl` is variadic in C: say what the five arguments are, so none is passed as a narrow int
        prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        prctl.restype = ctypes.c_int
    except (ImportError, OSError, AttributeError):
        return None

    def hook() -> None:
        if prctl(_PR_SET_PDEATHSIG, signum, 0, 0, 0) != 0:
            raise OSError("prctl(PR_SET_PDEATHSIG) failed")
        if os.getppid() != parent:  # the launcher died between the fork and the prctl
            os._exit(1)

    return hook


def _child_setup(death: Callable[[], None] | None) -> Callable[[], None]:
    """The child's ``preexec_fn``: tie it to the launcher's life, then make it the OOM killer's
    first choice."""

    def setup() -> None:
        if death is not None:
            death()
        _raise_oom_score()

    return setup


def _spawn(
    argv: list[str],
    env: Env,
    work: str,
    death: Callable[[], None] | None,
    environment: dict[bytes, bytes] | None = None,
    stderr: int | None = None,
) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        argv,
        env=environment if environment is not None else runtime_environment(env),
        cwd=work,
        stdin=subprocess.DEVNULL,
        stderr=stderr,
        start_new_session=True,
        preexec_fn=_child_setup(death),
    )


def _runtime_not_started() -> Failure:
    return Failure(
        "runtime_error", "runtime_unusable", "the container runtime could not be started"
    )


def start_container(
    argv: list[str],
    env: Env,
    work: str,
    log: Log,
    environment: dict[bytes, bytes] | None = None,
    stderr: int | None = None,
) -> subprocess.Popen[bytes]:
    """Start the container runtime in a session of its own, tied to the launcher's life.

    On Linux the kernel signals the child when the launcher dies (``parent_death_signal``), so a
    launcher killed with SIGKILL, or one that crashes, does not leave a container running. Where
    that cannot be arranged (another system, no ``ctypes``, a ``prctl`` the kernel refuses) the log
    says ``pdeathsig_unavailable`` once and the container is started without it.

    Only the main thread may call this: the kernel's signal follows the thread that created the
    child, and any other thread can end while the launcher goes on, which would end the container
    with it. ``RuntimeError`` otherwise (a launcher bug, recorded as ``internal_error``).

    ``environment``, when given, is the engine process's environment (Podman's, which carries its
    prevention); otherwise ``runtime_environment``. ``stderr``, when given, is the file descriptor the
    child's standard error goes to (the write end of ``entry_tail.EntryStderr``'s pipe).
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("the container must be started from the main thread")
    death = parent_death_hook(parent_death_signal(env), os.getpid())
    if death is not None:
        try:
            return _spawn(argv, env, work, death, environment, stderr)
        except subprocess.SubprocessError:  # the prctl failed in the child: nothing has run
            pass
        except OSError:
            raise _runtime_not_started() from None
    log.warning("pdeathsig_unavailable: the container will not follow the launcher if it is killed")
    try:
        return _spawn(argv, env, work, None, environment, stderr)
    except OSError:
        raise _runtime_not_started() from None


def cuda_visible_devices(job: spec.Job, env: Env) -> str | None:
    """``CUDA_VISIBLE_DEVICES`` for the container: the scheduler's own value, only for a GPU job and
    only when it is plain (digits, letters, comma, colon, dash, dot, underscore: ids, UUIDs,
    MIG names); anything else is dropped rather than passed on."""
    if job.gpus <= 0:
        return None
    value = env.get("CUDA_VISIBLE_DEVICES")
    if value is not None and _CUDA_VALUE.fullmatch(value):
        return value
    return None


def kernel_oom_kills(path: str | None = None) -> int | None:
    """The kernel's count of out-of-memory kills since boot (``oom_kill`` in ``VMSTAT``), or None
    where it cannot be read (not Linux, a kernel before 4.13, a file that is not what it was)."""
    try:
        with open(VMSTAT if path is None else path, encoding="ascii") as handle:
            for line in handle:
                name, _, value = line.partition(" ")
                if name == "oom_kill":
                    count = int(value)
                    return count if count >= 0 else None
    except (OSError, ValueError):
        return None
    return None


class KernelOomKills:
    """Whether the kernel killed a process for memory as the container ended.

    An engine's own word (``State.OOMKilled``) is lost for some containers whose only process the
    kernel kills: the container is gone before the engine has read the control group's count, and
    the flag then stays false for good (measured under Docker 29 on control groups version 2: about
    2 in 100 such kills, with no ``oom`` event either). The kernel's own count does not depend on
    the engine.

    ``sample`` is called before the container starts and while it runs; it keeps one reading every
    ``OOM_SAMPLE_SECONDS``, and none older than it needs. ``rose`` is asked once, when the container
    has exited: true when the count now is above the newest reading that is at least
    ``OOM_WINDOW_SECONDS`` old, or above the first reading when the container ran for less. A kill
    of another process on the host inside that window is counted too, which is why this is asked
    only for an exit status of 137 (``run_container``).

    The rule for a launcher that did not read for a while (it was stopped, or the host stalled): a
    baseline older than twice the window is no baseline, and ``rose`` is false. Without it the
    newest reading at least one window old could be far older, and the window as wide as the stall.

    False wherever the count cannot be read, and where the engine's daemon runs under another
    kernel than the launcher (the count never moves). ``blind`` says, after ``rose``, why it could
    not tell (``COUNT_UNREAD``, ``COUNT_STALE``), and is None when it could.
    """

    COUNT_UNREAD = (
        "the kernel's count of out-of-memory kills could not be read, so a lost engine flag "
        "cannot be detected on this host"
    )
    COUNT_STALE = (
        "the kernel's count of out-of-memory kills was not read for too long before the container "
        "ended, so a lost engine flag could not be detected for it"
    )

    def __init__(
        self,
        read: Callable[[], int | None] = kernel_oom_kills,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._clock = clock
        self._readings: deque[tuple[float, int]] = deque()
        self.blind: str | None = None

    def sample(self) -> None:
        now = self._clock()
        if self._readings and now - self._readings[-1][0] < OOM_SAMPLE_SECONDS:
            return
        count = self._read()
        if count is None:
            return
        self._readings.append((now, count))
        self._forget(now)

    def _forget(self, now: float) -> None:
        """Drop every reading older than the newest one that is at least the window old."""
        while len(self._readings) > 1 and now - self._readings[1][0] >= OOM_WINDOW_SECONDS:
            self._readings.popleft()

    def rose(self) -> bool:
        self.blind = None
        count = self._read()
        if count is None or not self._readings:
            self.blind = self.COUNT_UNREAD
            return False
        now = self._clock()
        self._forget(now)
        taken, baseline = self._readings[0]
        # the rule for a launcher that stalled: a baseline older than twice the window is none
        if now - taken > 2 * OOM_WINDOW_SECONDS:
            self.blind = self.COUNT_STALE
            return False
        return count > baseline


def run_container(
    argv: list[str],
    env: Env,
    work: str,
    terminator: Terminator,
    log: Log,
    oom_check: Callable[[], bool] | None = None,
    environment: dict[bytes, bytes] | None = None,
    secrets: tuple[str, ...] = (),
    kernel_kills: KernelOomKills | None = None,
) -> Outcome:
    """Start the container, wait for it, and map how it ended (the first failure wins).

    The container runs in a session of its own (``start_container``, which also ties it to the
    launcher's life), so a SIGTERM reaches the whole of it and, if it has not stopped
    ``TERM_GRACE_SECONDS`` later (a process that is PID 1 of its namespace ignores a SIGTERM it has
    no handler for), the whole group is killed.

    The job's end time (``SLURM_JOB_END_TIME``, else ``NEMAR_JOB_END_TIME``) is enforced here: when
    it comes and no SIGTERM has been received, the launcher stops the container as a SIGTERM would
    (the same record, the same grace), so a job that overruns ends ``time_limit`` whoever signals.

    ``entry_exit_code`` is the entry's own status, with a signal death as 128 + the signal, as a
    shell reports it. 137 (SIGKILL, what the kernel's out-of-memory killer sends) is
    ``out_of_memory``: always under Apptainer (no ``oom_check``), and under an engine when the engine
    says the kernel killed the container (``oom_check``) or, since an engine loses that for some
    containers, when the kernel's own count of such kills rose as the container ended
    (``kernel_kills``). A 137 that neither vouches for is ``entry_failed``, with a warning in the log
    when the kernel's count could not be used (``KernelOomKills.blind``), since a kill the engine
    lost cannot be detected then. Every other non-zero status, 255 included, is ``entry_failed`` and
    charged: the runtime's own fatal exit (255) and an entry that exits 255 or ``-1`` cannot be told
    apart once user code could have run, and refunding 255 would let any entry end itself that way.
    ``runtime_unusable`` is only for a runtime that cannot be started at all or whose preflight
    failed (before any user code). A SIGTERM received while it ran is ``time_limit`` or
    ``runtime_error`` (detail ``terminated``). ``environment`` is ``start_container``'s.

    The entry's standard error is copied to the launcher's as it comes, and when the entry exits
    non-zero the end of it, bounded and sanitized with ``secrets`` redacted, is written to the log
    (``entry_tail``), so the job's own records say why the entry exited.
    """
    log.info("run: starting the container with {}".format(os.path.basename(argv[0])))
    if kernel_kills is not None:
        kernel_kills.sample()  # the first reading: nothing before the container counts for it
    stderr: entry_tail.EntryStderr | None = entry_tail.EntryStderr()
    try:
        stderr.start()
    except (OSError, RuntimeError):  # no pipe or no thread: the entry's stderr goes where it went
        log.warning("entry_stderr_not_kept: the end of the entry's standard error is not logged")
        stderr = None
    try:
        child = start_container(
            argv, env, work, log, environment, None if stderr is None else stderr.write_end
        )
    except BaseException:
        if stderr is not None:
            stderr.finish()  # no child holds the write end: the copy ends and the read end closes
        raise
    if stderr is not None:
        stderr.close_write_end()  # the child holds its own copy; EOF comes when it is gone
    terminator.attach(child)
    ends = end_time(env)
    killed = False
    try:
        while not wait_for_exit(child, 0.2):
            if kernel_kills is not None:
                kernel_kills.sample()
            now = time.time()
            if ends is not None and terminator.received is None and now >= ends:
                # Nobody has signaled the launcher, and the job's time is up: the launcher is what
                # stops the container, exactly as the SIGTERM the scheduler or the runner would send
                # (the same record, the same grace), so the end time does not depend on either.
                log.warning("deadline reached; stopping the container")
                terminator.terminate(now, deadline=True)
            received = terminator.received
            if received is not None and not killed and time.time() - received >= TERM_GRACE_SECONDS:
                killed = True
                log.warning(
                    "the container did not stop {} s after SIGTERM; killing it".format(
                        TERM_GRACE_SECONDS
                    )
                )
                with contextlib.suppress(OSError, ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
    finally:
        terminator.detach()
    # Whatever is left in the group (the entry's own children) goes with it, before the child is
    # reaped (its process id is the group's, and must not be free for a stranger to take).
    status = end_group(child)
    code = 128 - status if status < 0 else status
    # read at once: the window is measured back from the container's end, not from the engine's answer
    counted = code == 137 and kernel_kills is not None and kernel_kills.rose()
    if stderr is not None:
        stderr.finish()
    log.info("run: the container exited with {}".format(code))
    if code != 0 and stderr is not None:
        log_entry_tail(stderr, secrets, log)
    if terminator.received is not None:
        return Outcome(code, terminated_failure(terminator, env))
    if code == 0:
        return Outcome(code, None)
    # Under Apptainer a 137 is the kernel's out-of-memory killer. A container engine can say whether
    # it was (`oom_check`), and when it does not, the kernel's own count can (`kernel_kills`): an
    # engine loses the kill of a container's only process now and then. When neither says so, the
    # entry was killed some other way (a SIGKILL of its own, an operator) and that is an ordinary
    # `entry_failed`, below.
    if code == 137:
        engine_says = oom_check is None or oom_check()
        if engine_says or counted:
            if not engine_says:
                log.info("run: the engine reported no out-of-memory kill; the kernel counted one")
            return Outcome(code, Failure("out_of_memory", None, "the entry was killed (exit 137)"))
        if kernel_kills is not None and kernel_kills.blind is not None:
            # said once for the container, not once for each reading that failed
            log.warning("run: {}".format(kernel_kills.blind))
    return Outcome(
        code, Failure("runtime_error", "entry_failed", "the entry exited with {}".format(code))
    )


def log_entry_tail(stderr: entry_tail.EntryStderr, secrets: tuple[str, ...], log: Log) -> None:
    """Write the end of the entry's standard error into the log, one prefixed line each."""
    tail = stderr.tail(secrets)
    if not tail.lines:
        log.info("run: the entry wrote nothing to its standard error")
        return
    log.info(
        "run: the last {}{}".format(
            "line of the entry's standard error follows"
            if len(tail.lines) == 1
            else "{} lines of the entry's standard error follow".format(len(tail.lines)),
            " (what came before was cut)" if tail.cut else "",
        )
    )
    for line in tail.lines:
        log.info(entry_tail.PREFIX + line)


# ---- what the container left ----------------------------------------------------------------------


class Finalized(NamedTuple):
    """The result of reading ``work`` back: the manifest entries, and a failure that blocks the
    output upload (the manifest is then empty and only the launcher files are sent)."""

    files: list[dict[str, Any]]
    failure: Failure | None
    stopped: bool = False  # the stop event ended it: nothing was hashed, the caller records why


def output_path_ok(relative: str, job_id: str) -> bool:
    """Whether the Worker will take this output name: THE predicate, used for the manifest and the
    outputs request alike.

    The schema's path pattern (no backslash, control character, empty, ``.`` or ``..`` segment, at
    most 512 characters), and in addition at most 512 UTF-16 code units and a results key
    ``jobs/<id>/outputs/<path>`` of at most 1024 UTF-8 bytes, which are the Worker's own limits.
    """
    try:
        key = "jobs/{}/outputs/{}".format(job_id, relative).encode("utf-8")
        units = len(relative.encode("utf-16-le")) // 2
    except UnicodeEncodeError:
        return False
    if units > 512 or len(key) > 1024:
        return False
    return not spec.validate(relative, _output_path_schema())


def _request_entry_bytes(relative: str, size: int) -> int:
    """The bytes one output takes in the outputs request: its entry as ``net.encode_json`` writes
    the request (``Uploader`` measures the same encoding) and a comma."""
    entry = {"path": relative, "size": size, "sha256": "0" * 64}
    return len(net.encode_json(entry)) + 1


def _output_path_schema() -> dict[str, Any]:
    return spec.schema_def("manifest")["properties"]["files"]["items"]["properties"]["path"]


def _hash_regular(
    name: str, expected_size: int, stop: threading.Event | None = None
) -> tuple[int, str]:
    """SHA-256 of a regular file opened WITHOUT following a link, relative to the cwd.

    ``fstat`` on the open descriptor must still say a regular file of ``expected_size`` and the
    bytes read must add up to it, or ``net.OutputChanged``; ``PermissionError`` propagates. A set
    ``stop`` event ends it with ``Stopped`` at the next chunk.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(name, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != expected_size:
            raise net.OutputChanged
        digest = hashlib.sha256()
        total = 0
        while True:
            if stop is not None and stop.is_set():
                raise Stopped
            chunk = os.read(fd, net.CHUNK)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
        if total != expected_size:
            raise net.OutputChanged
        return total, digest.hexdigest()
    finally:
        os.close(fd)


def finalize_outputs(
    work: str,
    log: Log,
    *,
    job_id: str,
    max_files: int,
    max_file_bytes: int,
    stop: threading.Event | None = None,
) -> Finalized:
    """Make ``work`` safe to archive and hash ``work/outputs`` into the manifest.

    The container is gone, so nothing races with this. The walk is iterative (an explicit stack, so
    a 1,000-level tree cannot raise ``RecursionError``) and works by changing directory into each
    directory in turn, so a path longer than the system's limit is no obstacle. Every directory is
    first made owner-readable, writable and searchable (``u+rwx``) so that what a read-only or
    mode-000 directory holds can be listed and removed.

    * A symlink anywhere under ``work`` is unlinked and recorded; so is a FIFO, socket or device
      (a hash of a FIFO would never return). One that cannot be unlinked is recorded and skipped:
      it never reaches the manifest or the upload.
    * Only regular files under ``work/outputs`` enter the manifest, sorted by path, hashed through a
      descriptor opened without following a link. A name the Worker would refuse
      (``output_path_ok``) is left out and recorded.
    * Limits are enforced BEFORE hashing a file: more than ``max_files`` outputs is
      ``too_many_outputs`` and a file over ``max_file_bytes`` is ``results_too_large``. These end as
      ``result_upload_failed`` with that word as the detail (the submitter's, not the platform's).
      There is no limit on the total: the job's ``limits`` bound the dataset selection only, and the
      Worker's own route refuses a total over the results limit (charged as the same word).
    * An output that cannot be read (a mode-000 file, a directory that cannot be listed even after
      the ``chmod``) is NOT skipped: the job ends ``runtime_error``, detail ``outputs_unreadable``.
    * In either failure the manifest is empty and no output is uploaded.
    * ``stop`` is the SIGTERM event. Once it is set nothing more is hashed (a hash of gigabytes can
      outlast the scheduler's grace period, and the record must be written inside it): the walk
      still finishes making ``work`` safe (links and special files are removed, which is quick),
      the manifest is empty and ``stopped`` is True. The caller records the termination.
    """
    removed = 0
    skipped = 0
    failure: Failure | None = None
    stopped = False
    request_bytes = 0
    files: list[dict[str, Any]] = []

    def note(kind: str, relative: str) -> None:
        nonlocal removed
        removed += 1
        if removed <= _LOG_LIMIT:
            log.warning("removed {} {}".format(kind, relative))

    def block(candidate: Failure) -> None:
        nonlocal failure
        if failure is None:
            failure = candidate
            log.error("outputs blocked: {}".format(candidate.detail))

    home = os.open(".", os.O_RDONLY)
    try:
        # `work` is the directory the entry sees as /work: it can have changed its mode, so it is
        # widened first like every directory below it (a chmod that is refused is left to chdir).
        with contextlib.suppress(OSError):
            os.chmod(work, stat.S_IMODE(os.stat(work).st_mode) | 0o700)
        os.chdir(work)
        parts: list[str] = []
        stack: list[Any] = []

        def enter() -> Any:
            """Open the current directory for walking; None when it cannot be listed."""
            try:
                return iter(sorted(os.listdir(".")))
            except OSError:
                where = "/".join(parts) or "."
                log.warning("could not list {}".format(where))
                if parts[:1] == ["outputs"]:
                    block(
                        Failure(
                            "runtime_error", "outputs_unreadable", "a directory cannot be listed"
                        )
                    )
                return None

        first = enter()
        if first is not None:
            stack.append(first)
        while stack:
            try:
                name = next(stack[-1])
            except StopIteration:
                stack.pop()
                if stack:
                    os.chdir("..")
                    parts.pop()
                continue
            in_outputs = parts[:1] == ["outputs"]
            shown = "/".join([*parts, name])
            try:
                info = os.lstat(name)
            except OSError:
                if in_outputs:
                    block(Failure("runtime_error", "outputs_unreadable", "an output vanished"))
                continue
            mode = info.st_mode
            if stat.S_ISDIR(mode):
                try:
                    os.chmod(name, stat.S_IMODE(mode) | 0o700)
                    os.chdir(name)
                except OSError:
                    log.warning("could not enter {}".format(shown))
                    if in_outputs or shown == "outputs":
                        block(
                            Failure(
                                "runtime_error",
                                "outputs_unreadable",
                                "a directory cannot be entered",
                            )
                        )
                    continue
                parts.append(name)
                listing = enter()
                if listing is None:
                    os.chdir("..")
                    parts.pop()
                else:
                    stack.append(listing)
                continue
            if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                kind = "symlink" if stat.S_ISLNK(mode) else "special file"
                try:
                    os.unlink(name)
                    note(kind, shown)
                except OSError:
                    log.warning("could not remove {} {}; it is left out".format(kind, shown))
                continue
            if not in_outputs or failure is not None or stopped:
                continue
            relative = "/".join([*parts[1:], name])
            if not output_path_ok(relative, job_id):
                skipped += 1
                if skipped <= _LOG_LIMIT:
                    log.warning(
                        "skipped outputs/{}: its name cannot be carried in the documents".format(
                            relative
                        )
                    )
                continue
            if len(files) >= max_files:
                block(Failure("result_upload_failed", "too_many_outputs", "too many outputs"))
                continue
            if info.st_size > max_file_bytes:
                block(Failure("result_upload_failed", "results_too_large", "outputs too large"))
                continue
            # The outputs request lists every file, and the launcher sends none over
            # OUTPUTS_REQUEST_MAX_BYTES (the Worker's ceiling): count the entries as they come (the
            # size and hash have fixed widths, so an estimate is exact enough) and refuse the moment
            # they cannot fit, before hashing up to 100,000 files only for the upload to refuse
            # them. The launcher's own files are not counted here, so this only ever refuses what
            # could not be sent anyway; `Uploader` checks the whole body against the same cap.
            request_bytes += _request_entry_bytes(relative, info.st_size)
            if request_bytes > OUTPUTS_REQUEST_MAX_BYTES:
                block(Failure("result_upload_failed", "too_many_outputs", "the request is too big"))
                continue
            try:
                size, sha256 = _hash_regular(name, info.st_size, stop)
            except Stopped:
                stopped = True
                continue
            except (OSError, net.OutputChanged):
                log.warning("outputs/{} could not be read".format(relative))
                block(Failure("runtime_error", "outputs_unreadable", "an output cannot be read"))
                continue
            files.append({"path": relative, "size": size, "sha256": sha256})
    finally:
        os.fchdir(home)
        os.close(home)
    if removed > _LOG_LIMIT:
        log.warning("... and {} more removed".format(removed - _LOG_LIMIT))
    if stopped:
        log.warning("outputs: not hashed, the job was terminated ({} removed)".format(removed))
        return Finalized([], None, True)  # hashing stopped first, so no failure was found
    if failure is not None:
        log.info("outputs: none uploaded ({} removed, {} skipped)".format(removed, skipped))
        return Finalized([], failure)
    files.sort(key=lambda item: item["path"])
    log.info(
        "outputs: {} files hashed, {} removed, {} skipped".format(len(files), removed, skipped)
    )
    return Finalized(files, None)
