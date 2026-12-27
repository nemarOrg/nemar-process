# The launcher: `nemar-launch`

`nemar-launch` is the program NEMAR runs on a compute node as a Tapis ZIP-runtime application.
It fetches a code bundle, stages datasets, runs the entry in a container isolated from the host, and leaves provenance, a result manifest and one fixed failure code in a directory the container never saw.
It then uploads the outputs and those files through NEMAR's outputs routes.
The node holds no storage credential.

Nothing the container writes is trusted: NEMAR accounts for a job from what the launcher records, outside the container.

Abbreviations used here: JavaScript Object Notation (JSON), American Standard Code for Information Interchange (ASCII), Secure Hash Algorithm 256 (SHA-256), Hypertext Transfer Protocol (HTTP) and its secure form (HTTPS), application programming interface (API), Uniform Resource Locator (URL), process identifier (PID), Singularity Image Format (SIF), graphics processing unit (GPU), comma-separated values (CSV), continuous integration (CI), out of memory (OOM), Unicode Transformation Format (UTF-8, UTF-16), Request for Comments (RFC), null character (NUL), parent-death signal (PDEATHSIG, the Linux `prctl` option `PR_SET_PDEATHSIG`).
Cloudflare R2 object storage is called R2.

## Contents of the zip

`scripts/build_launcher_zip.py` builds `dist/nemar-launch.zip`, byte for byte the same on every build.

```text
tapisjob_app.sh                  # the entry point Tapis runs
nemar-launch-local               # the standalone entry: a job on a person's own machine (standalone.md)
lib/nemar_launch/*.py            # standard library only, Python 3.9 or newer
lib/schema/*.json                # the launch specification schema and the other copied contracts (contracts.md)
```

The standalone entry runs the same container phase from a local launch specification file, with no NEMAR service involved; [standalone.md](standalone.md) is its page.

```bash
uv run python scripts/build_launcher_zip.py            # write dist/nemar-launch.zip and print its sha256
uv run python scripts/build_launcher_zip.py --check    # verify determinism and layout, write nothing
```

## Running

Tapis unpacks the zip into the job's execution directory and runs `./tapisjob_app.sh` there.
The script:

1. sets `umask 077`, so every file the launcher makes, and every file the container makes by default, is owner-only;
2. finds the first of `python3.12`, `python3.11`, `python3.10`, `python3.9`, then `python3`, that is at least 3.9, checking each with `python -I` (override with `NEMAR_HOST_PYTHON`, which must itself be 3.9 or newer);
3. runs the launcher with `python -I -S`: isolated mode (no `PYTHON*` variables, no working directory or script directory on the import path, no user site) and no `site` module (no `.pth` files, no `sitecustomize`), with ONLY `lib/` on the import path, so nothing Tapis or a job leaves beside the script can shadow a module;
4. writes the launcher's exit number to `${_tapisExecSystemOutputDir}/tapisjob.exitcode` and exits with it.

`python -I -m nemar_launch` cannot find a package that is only next to the script, because isolated mode ignores `PYTHONPATH` and the working directory.
The script therefore starts the same module with `runpy.run_module`, after putting `lib/` on the path.

A SIGTERM (the termination signal) sent to the script, which Slurm does at the time limit or on cancel, is passed on to the launcher, which passes it to the container's whole process group; the script still writes `tapisjob.exitcode` afterwards.
The launcher does not wait for that signal at the time limit: it stops the container itself when the job's end time comes (see [The container](#the-container)).
If no usable Python is found, or `_tapisExecSystemOutputDir` is unset, the script exits 13 with a message on stderr.

## Outside Tapis and SLURM

A runner (a program that claims jobs from NEMAR and runs them on a host with neither Tapis nor SLURM) starts the launcher with the line `tapisjob_app.sh` uses, from the directory that holds the `nemar_launch` package and the `schema` directory next to it:

```bash
python3 -I -S -c 'import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_module("nemar_launch", run_name="__main__", alter_sys=True)' <launcher directory>
```

The launcher reads a runner's variables only where the Tapis or SLURM one is unset, so a launch under Tapis is read exactly as before (`settings.read_settings`, the one place the environment is read for where the launcher runs):

| What | Read from, in this order |
|---|---|
| the output directory | `_tapisExecSystemOutputDir`, else `NEMAR_OUTPUT_DIR`; neither is exit 13 with a message on stderr, before anything is created |
| the deadline | `SLURM_JOB_END_TIME`, else `NEMAR_JOB_END_TIME`: seconds since the epoch, ASCII digits 0 to 9 only (a superscript or any other script's digit is not one); a value that is not that is the same as none, and the next variable is tried; when it comes while the container runs, the launcher stops the container itself |
| scratch | `SLURM_TMPDIR`, else `NEMAR_SCRATCH_DIR`, else `TMPDIR`, else the system's temporary directory |
| the job id in provenance | `SLURM_JOB_ID`; unset, `slurm_job_id` is null, and nothing about the runner is written into provenance |

**The lease.**
When `NEMAR_LEASE_ID` is set, it must be exactly 32 lowercase hexadecimal digits, and the bundle, outputs and outputs-complete calls to NEMAR carry it as `X-Compute-Lease` beside the job token.
The storage addresses those calls return never get it.
A set value of any other shape (an empty one, uppercase, a trailing newline) ends the launch at the start: exit 13, `runtime_error` with detail `invalid_spec`, one fixed line on stderr naming what was refused (never the value), the four launcher files written, and nothing fetched, run or uploaded, because the lease is what authorizes a runner's upload and a malformed one cannot be sent.
The value is never logged.

**Limits.**
With `NEMAR_ENFORCE_LIMITS=1` the container runtime is given its own limits: `--cpus <NEMAR_CPUS>`, and `--memory <NEMAR_MEMORY_MB>M` when `NEMAR_MEMORY_MB` is set, right after `--pwd /work`.
`NEMAR_CPUS` is a whole number from 1 to 9999 and `NEMAR_MEMORY_MB` a whole number of at least 1; the launch specification carries neither, so the runner passes them.
Unset or `0` means no limits, and the command line is byte for byte what it is under Tapis.
Any other set value (`true`, ` 1`, `01`, an empty one) is refused like a malformed lease, as is enforcement asked for without a usable `NEMAR_CPUS` or with a `NEMAR_MEMORY_MB` that is set and unusable: a runner that asked for limits never silently runs without them.
The detail is `invalid_spec` for all of these, because the word list is shared with nemar-cli and held by the drift test.
A runner sets it only after proving that the host lets the user's own processes apply those limits; the launcher does not check.
Under Docker or Podman both limits are required and this variable is not read ([Docker and Podman](#docker-and-podman)).

None of these variables reaches the container (`run.HOST_PASSTHROUGH` is a short allowlist).

### The device

A runner decides, for a job whose `resources.gpus` is above zero, whether the job gets a GPU ([the runner](runner.md#a-gpu-only-when-it-is-idle)), and tells the launcher with variables:

| Variable | Value |
|---|---|
| `NEMAR_DEVICE` | `cpu` or `cuda` |
| `NEMAR_DEVICE_REASON` | for `cuda` exactly `gpu_idle`; for `cpu` one of `gpu_disabled`, `gpu_unsupported_runtime`, `gpu_reserved`, `gpu_check_failed`, `gpu_busy`, `gpu_memory_short`, `gpu_in_use` |
| `NEMAR_GPU_ID` | `cuda` only: the one GPU, as `nvidia-smi` prints its identifier (`GPU-` and 36 characters of hexadecimal digits and hyphens) |
| `NEMAR_GPU_INDEX` | `cuda` only: the GPU's index, 0 to 999 with no leading zero |
| `NEMAR_GPU_MEMORY_MB` | `cuda` only: the limit of the job's allocator, a whole number from 1 to 999999999; a runner sets it below the job's whole share of the GPU, to leave room for the CUDA context and libraries that the limit does not count |

With none of them set (a Tapis or SLURM launch, and any job with no GPU) the command line is exactly what it always was.
Any malformed value, an inconsistent set (`cuda` with a reason that is not `gpu_idle`, `cpu` with `gpu_idle`, a GPU identifier, index or limit without `cuda`, `cuda` without all three, or any of them without `NEMAR_DEVICE`) ends the launch at the start as `runtime_error` with detail `invalid_spec`, as a malformed lease does: one fixed line on standard error, the four launcher files written, and nothing fetched, run or uploaded.
A `cuda` decision for a specification whose `resources.gpus` is 0 is `invalid_spec` too: the runner may use fewer GPUs than the specification allows and never more.
It is checked once before anything is fetched or run (the launcher's own files are then uploaded as for any failure) and again by each command-line builder, so no path can hand over a GPU the specification did not allow.
The container then gets exactly that GPU, or none:

- Docker: `cuda` passes `--gpus device=<GPU id>` in place of `--gpus <n>`, so one GPU is handed over whatever count the specification allowed; `cpu` passes no `--gpus` and sets `NVIDIA_VISIBLE_DEVICES=void`, once, whatever the count was.
- Apptainer: `cuda` passes `--nv` and `CUDA_VISIBLE_DEVICES=<GPU id>` (the scheduler's own value is not read); `cpu` passes neither.
  Apptainer's `--nv` binds the host's NVIDIA device files, and `CUDA_VISIBLE_DEVICES` is what picks the one GPU: a request the CUDA runtime honors, not a wall.
- Podman: no GPU is handed over ([Podman](#podman-one-verified-path)), and `--gpus` is never passed.
  A launch that would hand one over (a GPU job without a decision, or a `cuda` decision) ends at the start as `runtime_unusable`, logged `podman_gpu_unsupported`, before any engine call; a `cpu` decision, which is what a runner sends under Podman, runs on the CPU.
- The container's environment gets `NEMAR_DEVICE`, `NEMAR_DEVICE_REASON` and, for `cuda`, `NEMAR_GPU_MEMORY_MB`, after `NEMAR_OUT`: launcher-owned, because the specification's `env` allowlist is closed and cannot name them.
  The GPU's identifier and index are not passed in: the recipe is told the device and the limit.
- `provenance.json` gets a `device` object only when a decision was made and the container was about to start: `{"device", "reason", "gpu_index", "memory_mb"}`, the index and the limit null for `cpu`, and never the GPU's identifier or a host name.

## Docker and Podman

With `NEMAR_CONTAINER_RUNTIME=docker` the launcher runs the same image digest through Docker instead of Apptainer, for a host that has a rootful Docker daemon and no Apptainer.
With `NEMAR_CONTAINER_RUNTIME=podman` it runs it through rootless Podman, and only through the one verified path of [Podman](#podman-one-verified-path).
Unset or `apptainer` is the path described everywhere else on this page, byte for byte unchanged.
Any other value (`Docker`, an empty one, `singularity`) ends the launch with `runtime_error`, detail `image_missing` (`runtime_unsupported` in the log), before anything is fetched.
On a shared host, where only rootless engines are allowed, rootless Docker is refused, so Apptainer and rootless Podman through that path are the engines there.

### Podman, one verified path

Podman reads configuration the launcher does not write: a site's or a user's `containers.conf` can add `volumes`, `devices` and `mounts` to every container, a `mounts.conf` adds subscription mounts, and an OCI hook in a hooks directory runs a program on the host when a container is created.
`podman container inspect` does not show all of it: on rootless Podman 4.9.3 it omits a configured device, a `tmpfs` mount and a `mounts.conf` entry, which the OCI configuration (`config.json`) the runtime is given does hold.
So Podman runs only with that configuration shut out (prevention), and only after the OCI configuration has been read and checked (verification).

**Prevention, on every Podman call.**
Every call the launcher makes (`--version`, `info`, `image inspect`, `pull`, `create`, `init`, `container inspect`, `unshare`, `start`, `rm`) and every call the runner makes ([the runner](runner.md#containers-docker-and-podman)) starts with the global flags `--default-mounts-file=/dev/null --hooks-dir=<scratch>/podman/hooks.d` and runs with this environment and nothing else:

- the engine allowlist (`run.HOST_PASSTHROUGH`), with `HOME` set to the account's home directory from the password database (never the job's `home/`: the launcher and the runner share the account's one rootless store);
- `XDG_RUNTIME_DIR`, the user's, passed only when it is a directory the user owns with mode 0700 (otherwise Podman is `runtime_unusable`);
- `CONTAINERS_CONF=<scratch>/podman/containers.conf`, an empty file of the launch's own: with it set, Podman reads that file only, and no `containers.conf` of the site, the user or a drop-in directory;
- never `CONTAINERS_CONF_OVERRIDE` (which Podman would still read), `CONTAINERS_STORAGE_CONF`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME` or `CONTAINER_HOST`.

`--default-mounts-file=/dev/null` replaces every `mounts.conf`, and `--hooks-dir` replaces the built-in hooks directory (`/usr/share/containers/oci/hooks.d`), which applies even with an empty `CONTAINERS_CONF`.
The file and the directory are made in the launch's scratch with mode 0600 and 0700 without following a link, and are checked right before each call to be the user's, not links, and empty; anything else is `runtime_unusable` and nothing runs.
No path of the prevention (the file, the directory, `HOME`, `XDG_RUNTIME_DIR`) may hold a comma, a double quote or a line break, which Podman could read as a list or a record: such a path is `runtime_unusable` too, and nothing is made.
`--systemd=false` is among the Podman flags: systemd mode, which Podman turns on by itself for a command named like an init system, adds tmpfs mounts and more.
A Podman call made any other way is refused before anything runs (`runtime.Engine` holds no call without its prevention): `runtime.UNSUPPORTED_ENGINES` is empty, and `tests/launcher/test_runtime_podman.py` pins every other path with a stand-in `podman` that records no call.

**The sequence.**
`podman create` with the command line below (`create` in place of `run`); `podman init`; `podman container inspect --format '{{json .}}'`, whose `State.Status` must be `initialized` (`start` writes `config.json` again for a configured, stopped or exited container) and whose `OCIConfigPath` must be `StaticDir` plus `/config.json`; `podman unshare cat -- <OCIConfigPath>` (the file belongs to a subordinate id, which the user cannot read from outside), at most 1 MiB, parsed as JSON; the check below; then `podman start --attach`, which passes signals to the container as `run` does and exits with the entry's own status.
What was read is what runs: the runtime read that same file during `init`, and `start` of an initialized container does not write it again (the end-to-end test compares its SHA-256 after `init` and after `start`).
A refusal removes the container (`rm --force --volumes`) and ends the launch as `runtime_error` with detail `runtime_unusable` before the entry ran, with the log line `podman_config_refused reason=<word> destination=<container path>` (`-` when there is none; never a host path).
A `create` or `init` that fails is `runtime_unusable` too.

**The check** of the parsed `config.json`; the first failure names the reason:

- `config_unreadable`: the inspect document or `config.json` cannot be read or parsed, the container's `State.Status` is not `initialized`, or `OCIConfigPath` is not `StaticDir` plus `/config.json`;
- `hook`: `config.json` has a `hooks` key at all, even an empty one;
- `extra_device`: `linux.devices` is present and not empty;
- then each mount entry, in order: at a declared bind's destination it must be type `bind`, its source's real path the launcher's, `ro` in its options exactly when declared read-only, and no option outside `bind`, `rbind`, `rprivate`, `private`, `ro`, `rw`, `nosuid`, `nodev`, `noexec` (`declared_bind`); at a destination of the allowlist below it must match that row by type, source rule and option set, compared as sets (`missing_default` for a required row, `extra_mount` for the others); anywhere else it is `extra_mount`;
- `duplicate_mount`: a destination appears twice;
- `missing_default`: a required row is absent; `declared_bind`: a declared bind is absent.

The paths of the container's own directories are resolved in Podman's user namespace (`podman unshare realpath -e -z` and `podman unshare stat`), since `StaticDir` belongs to a subordinate id.

**The engine defaults** Podman 4.9.3 adds, rootless, with the launcher's flags (`--userns=keep-id`, private PID, IPC, UTS and cgroup namespaces, `--network=bridge`, `--read-only`, `--read-only-tmpfs=false`) on cgroup v2, read from Podman's source and pinned by `tests/launcher/fixtures/podman-4.9.3-clean-config.json`, each beside Docker's equivalent:

| Destination | Type | Source | Options (as a set) | Required | Docker's equivalent |
|---|---|---|---|---|---|
| `/proc` | `proc` | `proc` | `nosuid`, `noexec`, `nodev` | yes | the same |
| `/dev` | `tmpfs` | `tmpfs` | `nosuid`, `strictatime`, `mode=755`, `size=65536k`, `ro` | yes | the same without `ro` |
| `/dev/pts` | `devpts` | `devpts` | `nosuid`, `noexec`, `newinstance`, `ptmxmode=0666`, `mode=0620`, and either `gid=5` or (when fewer than five group ids are mapped) `rprivate` | yes | the `gid=5` set |
| `/dev/mqueue` | `mqueue` | `mqueue` | `nosuid`, `noexec`, `nodev` | yes | the same |
| `/dev/shm` | `bind` | the container's own `shm` directory (`StaticDir` plus `/shm`), a tmpfs Podman mounted | `bind`, `rprivate`, `ro`, `nosuid`, `noexec`, `nodev` | yes | a writable `tmpfs` `shm` with `nosuid`, `noexec`, `nodev`, `mode=1777`, `size=65536k` |
| `/sys` | `sysfs` | `sysfs` | `nosuid`, `noexec`, `nodev`, `ro` | yes | the same |
| `/sys/fs/cgroup` | `cgroup` | `cgroup` | `rprivate`, `nosuid`, `noexec`, `nodev`, `relatime`, `ro` | yes | `cgroup` with `ro`, `nosuid`, `noexec`, `nodev` |
| `/etc/hosts`, `/etc/hostname`, `/etc/resolv.conf` | `bind` | a regular file directly in this container's own directories (`StaticDir`, or the run directory that holds `HostsPath`), compared after resolving links | `bind`, `rprivate`, `ro`, `nosuid`, `noexec`, `nodev` | no, at most once each | the same three files from the container's own directory |
| `/etc/passwd`, `/etc/group` | `bind` | as above | as above | no | none (Podman writes them for `--userns=keep-id`) |
| `/run/.containerenv` | `bind` | as above | as above | no | none (Podman's marker file) |

- **tmpfs.** No `tmpfs` is allowed but `/dev`.
  Podman adds `/run`, `/tmp` or `/var/tmp` as tmpfs only with read-only tmpfs, which the launcher turns off (`--read-only-tmpfs=false`), or in systemd mode, which Podman turns on by itself for a command named `/sbin/init`, `/usr/sbin/init`, `/usr/local/sbin/init` or ending in `systemd`, and which the launcher turns off (`--systemd=false`), so such an entry runs as any other; Docker adds none.
  A configured tmpfs cannot appear under the prevention, and any tmpfs that does appear is refused (`extra_mount`).
- **Devices.** `linux.devices` must be empty.
  Rootless Podman turns a configured device into a bind at its destination (listed twice in `mounts`, never in `linux.devices`), which the mount rule refuses as `extra_mount`.
  No GPU is passed under Podman: `--gpus` is never given, and a launch that would hand one over is refused before any engine call (`podman_gpu_unsupported`), which also keeps out the device hooks a newer Podman adds for a GPU.
- **A host with `/etc/system-fips` cannot run Podman jobs.**
  Podman 4.9.3 adds `/run/secrets` there (and `/etc/crypto-policies/back-ends` when the image has the FIPS back-end) whatever its configuration says, and no flag removes it; the check refuses it (`extra_mount` at `/run/secrets`), so Podman is unsupported on a FIPS-mode host.

Residuals, stated plainly:

- `/dev/shm` is read-only under these flags, where Docker's and Apptainer's are writable, so a recipe that needs POSIX shared memory fails under Podman; `/dev` is read-only too.
- The runtime itself adds the standard device nodes (`/dev/null`, `/dev/zero`, `/dev/full`, `/dev/random`, `/dev/urandom`, `/dev/tty`) and the masked and read-only paths of `linux.maskedPaths` and `linux.readonlyPaths`; they are not `config.json` mounts.
- Hooks are guarded by the prevention, not by the check.
  A `createRuntime` hook runs on the host during `init`, before the check can look, and Podman's own `precreate` and `poststop` hooks are never written into `config.json` at all; the check refuses any `hooks` key, but were the prevention bypassed, a hook would have run already, and a `precreate` or `poststop` hook would not show.
- SELinux relabeling is unverified.

### Before anything runs

Each of these ends the launch at the start, before the bundle is fetched or user code runs, and none is a charged failure.

- The launcher is not root: the container runs as the launcher's own user, and "not root" only holds when that user is not uid 0.
  Detail `runtime_unusable`.
- The engine answers `info`: a dead daemon, a binary that cannot start, or an answer that is not the document asked for is `runtime_unusable` (never `image_missing`); a cancel ends the call at once.
- Docker is not rootless and has no user-namespace remapping (`SecurityOptions` names `rootless` or `userns`; in both the launcher's `--user <uid>:<gid>` maps to a sub-user that cannot write the bind directories): `runtime_unusable`.
  Podman is rootless (`host.security.rootless`): `runtime_unusable` otherwise.
- The engine can enforce the limits.
  Docker reports `MemoryLimit`, `CpuCfsQuota` and `PidsLimit` as true; a daemon without a controller discards the flag with a warning and the job would run unlimited.
  Podman reports cgroup v2 with the `cpu`, `memory` and `pids` controllers available to it; a rootless Podman on cgroup v1 ignores the limits.
  Otherwise `runtime_unusable`.
  A Docker daemon without swap accounting is allowed, with a warning in the log: the memory limit holds, the swap limit does not.
- Whether the engine can apply CPU shares is read from the same document (Docker's `CPUShares`; Podman: cgroup v2 with the `cpu` controller), and is never a refusal.
  The log says `engine: can apply CPU shares, the job gets the lowest CPU weight` or `engine: cannot apply CPU shares, the job keeps the default CPU weight`, and `--cpu-shares 2` follows only in the first case ([What differs](#what-differs-from-the-apptainer-path)).
- `NEMAR_CPUS` is at most the engine's CPU count; above it the engine refuses to start, which would be charged to the user.
  Detail `invalid_spec`.
- `NEMAR_RUNNER_LABEL` is a runner registration id, exactly `rnr_` and 24 lowercase hexadecimal digits: it becomes the container label `nemar.runner`.
  Missing or malformed it ends the launch at the start with exit 13 and detail `invalid_spec` (the value is never printed).
  Under Apptainer it is not read.
- The image's registry, everything before the first `/` of the reference, is on `NEMAR_ALLOWED_REGISTRIES` by exact match (a port included).
  The variable is comma-separated; unset it is `ghcr.io` only, and set but empty it allows none.
  Each entry must be a host: it holds a dot or a colon, or is `localhost`, and has no `/`, `@` or white space.
  A bare word such as `myorg` is a Docker Hub namespace to Docker and a short name resolved through search registries to Podman, so it ends the launch at the start with exit 13 and detail `invalid_spec`.
  A loopback address, an IP literal, a name with user information and a bare Docker Hub name are refused unless named.
  Detail `image_missing` (`registry_not_allowed` in the log).
- The image is present or can be pulled, and its configuration declares no `VOLUME`: an image volume is a writable mount outside the declared binds.
  The launcher asks `image inspect` (a pull only when the image is absent, with the digest verified by the engine), and a pull that fails or takes longer than 30 minutes, or an image with a declared volume, is `image_missing`.
  A cancel ends a pull at once, and the engine's own words are never copied into the log.
  The log names the reason in their place, as `image_missing reason=<word>`: `pull_failed (exit <status>)` (the engine ran and refused: a registry that refused the pull, an anonymous pull quota per source address for one, a digest the registry does not serve, or no network), `pull_timeout`, `pull_not_started` (the engine could not be started), `not_inspectable` (pulled, but `image inspect` cannot find it), `volumes_declared`, or, for the standalone entry without `--pull`, `absent`.

### For a runner's doctor

`runtime.engine_preflight(engine_path, engine_name)` returns `(limits_enforceable, mode_accepted)` and never raises: an engine that cannot be run, does not answer, or answers with something else is `(False, False)`.
`limits_enforceable` is False for a missing controller and for an engine that does not say its CPU count (a launch needs that number to check `NEMAR_CPUS`).
`mode_accepted` is False for rootless Docker, for Docker with user-namespace remapping, for a Podman that is not rootless and for a launcher running as root.
It runs only the engine's read-only `info`; the launcher's own checks are the same code.
For Podman that `info` carries the prevention, made in a private temporary directory that is removed after the call; without a usable `XDG_RUNTIME_DIR` in its environment Podman is not run and the answer is `(False, False)`.

### What differs from the Apptainer path

- No image file and no `NEMAR_SIF_ROOT`: the launcher runs `image.uri` without its `docker://` prefix.
- Both limits are required: `NEMAR_CPUS` and `NEMAR_MEMORY_MB`.
  `NEMAR_ENFORCE_LIMITS` is not read.
  A missing or unusable `NEMAR_CPUS`, a missing or unusable `NEMAR_MEMORY_MB`, or a memory below Docker's minimum of 6 MB ends the launch at the start with exit 13 and detail `invalid_spec`.
  The launch specification carries neither value.
  `--cpus` is `NEMAR_CPUS`, `--memory` and `--memory-swap` are `NEMAR_MEMORY_MB` followed by `m` (no swap beyond the memory), and `--pids-limit` is a fixed 4096, far above what an EEG recipe's thread pools need and far below a fork bomb.
- On a host that other people use the job should take as little as it can, and the runner's own niceness and idle input and output (I/O) class do not reach a container that the Docker daemon starts, because that container is not the runner's descendant.
  So the launcher gives the container the lowest CPU weight, `--cpu-shares 2` (right after `--cpus`), when the preflight found that the engine can apply it; the weight only matters while the processors are contended, and `--cpus` stays the hard cap.
  A weight competes only with the sibling control groups under the same parent: with Docker's systemd cgroup driver the container's scope sits under `system.slice` (siblings: the daemon's other containers and the system's services) and with its cgroupfs driver under `docker` (siblings: the other containers), so either way the lowest weight lowers its share against those siblings only, and not against a person's processes, which sit under `user.slice`, a branch of its own: how a contended CPU splits between that branch and the container's is decided higher up, by the weights of the groups that are siblings there.
  There is no `--blkio-weight`: Docker refuses to start a container on a kernel without it.
  Apptainer and rootless Podman containers are descendants of the runner and inherit its niceness and I/O class instead ([the runner](runner.md#sharing-a-workstation)).
- When the container's client exits, the launcher kills whatever is left in its process group before it reaps the client (`waitid` with `WNOWAIT` on Linux), so the group id cannot have been reused when the kill is sent.
- The container is named `nemar-launch-<random>`, carries the labels `nemar.job=<job id>` and `nemar.runner=<NEMAR_RUNNER_LABEL>`, and has no `--rm`.
  The launcher logs the name, in one line, `container: named <name>`; the labels are the two above and are not logged separately.
  The launcher's `finally` removes the container without a log line of its own.
  After the run it reads `State.OOMKilled`, then removes the container and its anonymous volumes with `rm --force --volumes`, whatever happened to the engine's client process: killing a client does not stop its container.
  Docker is given `--log-driver=none`, so the daemon keeps no copy of the job's standard output for a stopped container that waits for that sweep; the attached `run` still streams the output to the launcher, and the `State.OOMKilled` read is unaffected (the end-to-end test checks both).
  A SIGKILL of the launcher itself can leave a rootful container running, outside the job's own control group, until something removes it; the label is how.
  On Linux the kernel sends the engine's client a SIGTERM at that moment, which the client passes on, so only a container whose entry does not stop on SIGTERM stays (nothing follows the SIGTERM with a SIGKILL).
  The runner's start sweep removes containers by both labels (a container of its own, `nemar.runner`, whose job, `nemar.job`, is no longer running), so one runner never removes another's containers on a shared daemon.
- An exit status of 137 is `out_of_memory` when `OOMKilled` is true, or when the kernel's own count of out-of-memory kills (`oom_kill` in `/proc/vmstat`) rose as the container ended.
  The engine's flag alone is not enough: for a container whose only process the kernel kills, the engine sometimes never sets it (measured under Docker 29 on control groups version 2: about 2 in 100 such kills end with `OOMKilled` false, an exit code of 137 and no `oom` event, and the flag does not change later).
  The launcher reads the count before the container starts and about once a second while it runs, and once more when the container has exited: a rise in the last 3 seconds of the run (or since the start, for a shorter run) counts, and the log then says `run: the engine reported no out-of-memory kill; the kernel counted one`.
  With a reading about each second, taken on a 0.2-second poll, the reading the last one is compared with is between 3 and about 4.2 seconds old.
  The 3 seconds come from a measurement (GitHub-hosted runners, Docker 29, 768 kills) of the time from the count rising to the engine's client returning: 0.08 to 0.11 seconds for the 7 kills whose flag the engine lost, at most 0.79 seconds for any kill, and longer the more memory there is to free (medians of 0.10 seconds under a 128 MB limit, 0.23 under 2 GB and 0.51 under 6 GB, so about 0.07 seconds for each GB).
  That is nearly four times the largest delay measured, and by that slope it covers a container of about 35 GB; no larger one was measured, and a kill the engine lost for a container that takes longer to end is `entry_failed`, as every such kill was before.
  The count is the whole host's, so a kill of another process in those seconds counts too, which is why the window is no wider; it is consulted only for an exit status of 137, and it never moves where the engine's daemon runs under another kernel than the launcher, which leaves the engine's flag as the only witness there.
  A launcher that took no reading for a while (it was stopped, or the host stalled) has no reading to compare with: one older than twice the window, 6 seconds, is not used.
  When an exit status of 137 is recorded as `entry_failed` and the count could not be used, the log says so in one warning: `run: the kernel's count of out-of-memory kills could not be read, so a lost engine flag cannot be detected on this host`, or `run: the kernel's count of out-of-memory kills was not read for too long before the container ended, so a lost engine flag could not be detected for it`.
  When neither says so (a SIGKILL of the entry's own, an operator), it is the ordinary `runtime_error` with detail `entry_failed`, the entry's exit code recorded as 137.
  The container's `--oom-score-adj=1000` makes it the kernel's first choice when the host runs out of memory.
- `CUDA_VISIBLE_DEVICES` is not passed: the engine numbers the GPUs it hands over from zero, so the scheduler's value would name the wrong ones.
  A job with no GPUs gets `NVIDIA_VISIBLE_DEVICES=void`, so a GPU runtime configured as the default on the host hands over none.
  `--gpus <n>` for a job with GPUs takes the host's GPUs 0 to n-1 whatever the runner claimed; Podman's meaning of `--gpus` is unverified.
  When a runner decided the device, none of that is read: `cuda` passes `--gpus device=<GPU id>` for the one GPU named, and `cpu` passes no `--gpus` and sets `NVIDIA_VISIBLE_DEVICES=void` ([the device](#the-device)).
- There is no PID namespace preflight, because the launcher never passes a host namespace flag; the log says so.
- The engine process gets the same short environment allowlist as Apptainer (`run.HOST_PASSTHROUGH`).
  `DOCKER_HOST` and `CONTAINER_HOST` are not passed on, so the engine's default socket is the one used.
  Podman's adds only its prevention ([Podman](#podman-one-verified-path)).
- The container's environment is exactly the job's allowlisted variables and `NEMAR_OUT` (and `NVIDIA_VISIBLE_DEVICES=void`, and the device variables when a runner decided the device), plus what the engine and the image add: the image's own `ENV`, `HOSTNAME` and `HOME`.

The command line, `<name>` being the container's name (under Podman, after the prevention's global flags, `create` in place of `run`, then `init`, the check and `start --attach <name>`):

```text
run|create --name <name> --label nemar.job=<job id> --label nemar.runner=<runner id> --pull=missing
    --network=bridge --user <uid>:<gid>
    [podman: --userns=keep-id --pid=private --ipc=private --uts=private --cgroupns=private
             --env-host=false --read-only-tmpfs=false --image-volume=ignore --systemd=false]
    --cap-drop ALL --security-opt no-new-privileges --read-only --workdir /work
    [docker: --entrypoint ""]  --no-healthcheck  [docker: --log-driver=none]
    --cpus <NEMAR_CPUS> [--cpu-shares 2] --memory <NEMAR_MEMORY_MB>m --memory-swap <NEMAR_MEMORY_MB>m
    --pids-limit 4096 --oom-score-adj=1000
    --mount type=bind,src=<out>/work,dst=/work  --mount type=bind,src=<scratch>/tmp,dst=/tmp
    [--mount type=bind,src=<scratch>/code,dst=/code,readonly]
    [--mount type=bind,src=<dataset dir>,dst=/data/<id>,readonly ...]
    [--mount type=bind,src=<scratch>/serving-index,dst=/data/serving-index,readonly]
    [--mount type=bind,src=<scratch>/derived,dst=/data/derived,readonly]
    [--gpus <n>|device=<GPU id>]  --env <allowlisted>=<value> ...  [--env NVIDIA_VISIBLE_DEVICES=void]
    --env NEMAR_OUT=/work/outputs
    [--env NEMAR_DEVICE=<cpu|cuda> --env NEMAR_DEVICE_REASON=<word> [--env NEMAR_GPU_MEMORY_MB=<n>]]
    <image.uri without docker://>  <entry or command> <args>
```

### Isolation, flag by flag

Every Apptainer isolation flag has a counterpart, and the engine adds restrictions Apptainer does not:

| Apptainer | Engine | Notes |
|---|---|---|
| `--containall` (private PID and inter-process communication namespaces, `/tmp` and home not shared) | the engine's defaults, with no `--pid=host`, `--ipc=host`, `--uts=host`, `--userns=host`, `--privileged`, `--device` or `-v` ever passed; Podman also gets `--pid=private --ipc=private --uts=private --cgroupns=private` | a test fails if a weakening flag appears |
| `--cleanenv` | `--env NAME=value` for the allowlisted variables and `NEMAR_OUT` only; no `--env-file`; Podman also gets `--env-host=false`; the engine process gets the allowlist | the engines read `--env` as it is, not as the comma-separated record Apptainer reads, so a value is not quoted |
| `--no-home` | no home mount: the engine mounts none by default | |
| `--no-mount bind-paths` | no counterpart flag: Docker has no site-wide mount list. Podman's site and user configuration is shut out on every call (an empty `CONTAINERS_CONF`, `--default-mounts-file=/dev/null`, an empty `--hooks-dir`), and the OCI configuration is checked before the container starts | [Podman](#podman-one-verified-path); verified on rootless Podman 4.9.3 in CI |
| `--pwd /work` | `--workdir /work` | |
| `--bind <src>:<dst>[:ro]`, and the one file bind `--bind /etc/resolv.conf:/etc/resolv.conf:ro` ([the container](#the-container)) | `--mount type=bind,src=<src>,dst=<dst>[,readonly]` for the directories; no resolver bind, since the engine writes the container's own `/etc/resolv.conf` | Docker and Podman: the directory binds only (`/work`, `/tmp`, and when the job has them `/code`, each `/data/<id>`, `/data/serving-index` and `/data/derived`), no file bind; Apptainer: the same directory binds and one more, the read-only file bind of `/etc/resolv.conf`; `--mount` fails on a missing source instead of creating it, and a source holding `"`, a comma, a colon or a line break is refused as `bind_source_unsafe`; an image `VOLUME` is refused before the run, and Podman is also given `--image-volume=ignore` |
| `--nv` | `--gpus <n>`, only when `resources.gpus` is above zero; otherwise `NVIDIA_VISIBLE_DEVICES=void`; with a runner's decision, `--gpus device=<GPU id>` for `cuda` and `NVIDIA_VISIBLE_DEVICES=void` for `cpu` ([the device](#the-device)) | |
| the invoking user's identity | `--user <uid>:<gid>` of the launcher, refused when it is 0; `--userns=keep-id` under Podman, so rootless Podman keeps that identity and can write the bind directories | |
| the image file is read-only | `--read-only` root file system; `/tmp` is the writable scratch bind, so no `--tmpfs /tmp` (the engines refuse a duplicate mount point); Podman also gets `--read-only-tmpfs=false` | |
| the invoking user's host network | `--network=bridge`, stricter | see the residual below |
| no privilege gain for an unprivileged user | `--cap-drop ALL` and `--security-opt no-new-privileges` | stricter |
| the image's own entry point is ignored by `exec` | Docker: `--entrypoint ""`; both: `--no-healthcheck` | Podman's documentation does not say that an empty value resets the entry point, so it is not passed there (unverified) |
| `--cpus`, `--memory` | `--cpus`, `--memory`, `--memory-swap`, `--pids-limit`, applied by the daemon and checked by the preflight; and `--cpu-shares 2` when the engine can apply it | the weight is the lowest, which counts against the container's sibling groups (under `system.slice` with the systemd cgroup driver, under `docker` with the cgroupfs driver) and not against a person's processes under `user.slice` ([What differs](#what-differs-from-the-apptainer-path)) |
| the PID namespace preflight (`run.require_pid_namespace`, which refuses a runtime configured without one) | the Podman flags above, which override whatever the site's `containers.conf` says about the PID, IPC, UTS and cgroup namespaces and the host environment | the Apptainer check reads the configuration and probes; the flags make the configuration moot |

Residuals, stated plainly:

- The default bridge network keeps traffic between containers on the same host on, and the demo recipe needs egress to reach its registry and NEMAR.
  A dedicated network with inter-container communication off (`--opt com.docker.network.bridge.enable_icc=false`) is the alternative if a host runs other containers next to the launcher's.
- Podman on SELinux: a bind mount may need relabeling (`:z` or `:Z` in a volume, `relabel=` in a mount) for the container to read it; this is unverified and not done.
- Rootless Docker, and Docker with user-namespace remapping, are refused, not supported; so a shared host that allows only rootless engines has Apptainer and rootless Podman.
- Podman's own residuals are in [Podman](#podman-one-verified-path).

### Tests

`tests/launcher/test_device.py` pins the command lines of every device decision under Docker and Apptainer, the settings that are refused, and the refusal of a GPU the specification did not allow; the Docker end-to-end test runs a `cpu` decision for a GPU job in a real container on a daemon with no GPU, in CI.
`tests/launcher/test_runtime_docker.py` and `tests/launcher/test_runtime_preflight.py` run the real launcher against a strict stand-in for the engine binary (`tests/standin/fake_docker.py`), which refuses the values a real engine refuses (a CPU count above its own, a memory below 6 MB, a malformed `--user`, an `--env` without `=`, a Podman-only flag under the name `docker`, a `--cpu-shares` below 2, a duplicate mount point).
`tests/launcher/test_runtime_podman.py` runs Podman's sequence against the same stand-in, which refuses any call without the prevention and writes the CI fixture's OCI configuration on `init`, and shows a refused configuration removing the container before the entry runs and every other Podman path recording no call; `tests/launcher/test_podman_oci_config.py` runs the check on the fixture and on copies of it with one change each (no Podman needed); and `tests/launcher/test_group_kill.py` shows the group kill with a real child and grandchild.
`tests/launcher/test_podman_e2e.py` (marker `podman`) runs against a real rootless Podman in CI's `podman (rootless)` job (`NEMAR_REQUIRE_PODMAN=1`; site files are written through `sudo -n` only there, with `NEMAR_PODMAN_E2E_SUDO=1`): the clean case, each configuration path prevented through the launcher and refused by the check when the prevention is bypassed, and the FIPS mounts refused; elsewhere it is skipped with that reason.
`tests/e2e/test_docker_launch.py` (marker `docker`) starts a real container from an image pinned by digest and shows the data bind read-only, the root and the code not writable, no capabilities, the limits in force as the container reads them from its own control group, and a container killed at its memory limit recorded as `out_of_memory`; a digest no registry serves shows the launcher's own pull refused by the real engine as `image_missing reason=pull_failed`.
It skips where there is no usable daemon and fails in the CI job that sets `NEMAR_REQUIRE_DOCKER=1`.
The test image is pulled once per session, before the launches, by the `docker_image` fixture of `tests/docker_support.py` (a plugin of `tests/conftest.py`), from the first registry that serves its digest (`public.ecr.aws`, then Docker Hub), in up to four rounds with a growing wait between them: anonymous pulls are capped per source address (public.ecr.aws answers "Data limit exceeded" past 500 GB a month), and a CI runner shares its address with other tenants.
Each pull gets at most 3 minutes and the whole of it 12, well inside the docker job's 30 and the release gate step's 20.
A pull no registry serves fails the test with each registry's words, never a skip.
The Apptainer tests' SIF of the same digest is built the same way, `public.ecr.aws` then Docker Hub, in the workflows' "Build the test image" steps (on a cache miss: the cache key is the digest) and in `tests/conftest.py`.

## The launch specification

The Worker hands the launcher one document, in the environment variable `NEMAR_LAUNCH_SPEC`.
The document is JSON text, printable ASCII only (every byte is 0x20 to 0x7E: a control character is a JSON escape, and every character at or above U+007F, DEL included, is a `\uXXXX` escape), at most 64 KiB.
`launcher/schema/launch-spec.v3.json` is its JSON Schema, shared byte for byte with nemar-cli (see [contracts.md](contracts.md)).
The launcher validates against it with a small validator of its own, because it may use only the standard library; a schema keyword the validator does not implement is an error, never ignored.

### The environment value: base64url

The variable does not hold the JSON text.
It holds that text encoded as base64url without padding: the 64 characters of section 5 of RFC 4648 (`A-Za-z0-9-_`), no `=`, no line break, so at most 87,382 characters (`ceil(65536 * 4 / 3)`) for a text of 64 KiB.
The text, its digest and its 64 KiB cap are unchanged in meaning; only the value that travels is encoded.

Why: the scheduler writes each environment value into a launch file that a shell sources on the node, and it quotes a value only when it holds a space, one of `&`, `>`, `<`, `|` or `;`, or a backtick, and then double-quotes it and escapes only the double quote (from the scheduler's source, to confirm on the tenant).
Compact JSON is not safe there.
A value with no space is left bare, so the shell removes its quotes.
A `$`, a backtick or a backslash in a user's string is expanded, runs a command or breaks the quoting.
The encoded value holds no character a shell treats as special, so it reaches the launcher unchanged whether or not the scheduler quotes it.
`tests/launcher/test_shell_quoting.py` implements that quoting rule, sources the launch file with each of `sh`, `dash` and `bash`, and shows both halves: the raw JSON form breaks (and runs a command a user put in a string), and the encoded form comes back exactly and runs nothing.

The decoder (`spec.decode_wire`) mirrors nemar-cli's `decodeLaunchSpecEnv` rule for rule, and a table of about five hundred values, each with the answer nemar-cli's own decoder gives, is replayed through it (`tests/launcher/test_wire_cases.py`; [contracts.md](contracts.md)).
It is strict and bounded, uses only the standard library, and checks the length before it reads a byte.
Every refusal is `runtime_error` with detail `invalid_spec`: there is no new failure code, and no older form is accepted, because nothing was ever registered with a tenant on one.
When a wire rule fires, the log names it as one fixed word, and never any part of the value, which holds the job token once decoded.

The checks run in this order, and the first to fail names the word:

| # | The value is refused when | Word in the log |
|---|---|---|
| 1 | it is not bytes (an unset variable is `None`) | `not_base64url` |
| 2 | it is empty | `empty` |
| 3 | it is longer than 87,382 characters (judged by the length alone, before anything else is read) | `too_long` |
| 4 | it holds any character outside `A-Za-z0-9-_`: padding, `+` or `/` of the standard alphabet, whitespace, a line break, a quote, a raw JSON document | `not_base64url` |
| 5 | its length is 1 modulo 4, which no byte string encodes to | `bad_length` |
| 6 | once the `=` padding is restored by length (two signs for 2 modulo 4, one for 3, none for 0) and the value decoded, any byte is outside 0x20 to 0x7E: a control character, a tab or a newline, DEL, or anything at or above 0x80 | `not_printable` |
| 7 | it is not the canonical encoding of what it decodes to (encoding the decoded text again does not give the value back), which refuses non-zero trailing bits | `not_base64url` |

An accepted value decodes to printable ASCII, not empty, and at most 65,536 bytes.
`QQ` is accepted (it is `A`); `QR` decodes to the same byte and is refused, because it is not the value the encoder writes.
For a value with a character outside ASCII, `too_long` and `not_base64url` are both conforming answers, since languages count a length in different units (this launcher counts bytes); only an ASCII value has its word pinned.
A value that decodes to text which is not one JSON object, or which fails the schema, is refused by the rules below with the same detail and no word.
A prefix of a value whose length is a multiple of four characters is the canonical encoding of a printable prefix of the text, so it passes all seven checks.
A value cut at a group boundary decodes to a truncated text and is refused by the JSON rules with no word, so a bare `failed: runtime_error (invalid_spec)` on a large job also points at truncation.

**Registration is still BLOCKED, and no longer by the encoding.**
Nothing is to be registered with any tenant until the owner items recorded on nemarOrg/nemar-process#9 are settled:
the release-asset procedure (immutable releases, tag rulesets and a reviewed release workflow),
whether the entry scripts delete the launch files after the job starts,
whether the launcher adds `--no-mount hostfs`,
and confirmation on the tenant of every Tapis behaviour marked "from source, to confirm on the tenant".
The encoding of the launch specification is no longer one of them:
the value of `NEMAR_LAUNCH_SPEC` is the base64url encoding (no padding) of the specification's JSON text,
so a shell that sources the launch file reads only letters, digits, `-` and `_`,
and the launcher decodes it strictly.
No job with a real token is to be submitted before then either ([unverified.md](unverified.md)).

### The document

| Key | Meaning |
|---|---|
| `job_id` | the NEMAR job id, `job_` and 24 hex digits |
| `runtime` | `python` or `image`; anything else is `runtime_error` with detail `unsupported_runtime` |
| `entry` or `command` | exactly one: a path inside the bundle, or an argument vector for an image job |
| `args` | arguments, after the entry or the command |
| `bundle` | `{sha256, size}` of the code archive; required with `entry`, optional with `command`; no URL |
| `serving_index` | `{sha256, size}` of the serving index the Worker staged for the job (version 2; [serving index](#serving-index)); optional; no URL |
| `derivative_inputs` | `[{recipe, key, path, sha256, size}]`, 1 to 4 stored derivative files the Worker staged for the job (version 3; [derivative inputs](#derivative-inputs)); optional; no URL; no two entries with one `recipe` and `path` |
| `datasets` | `[{id, version, include?}]`, each id at most once; `version` is the data-plane tag; `include` is a list of globs |
| `api_base` | NEMAR's API; the launcher calls it with `job_token`; HTTPS, or HTTP on loopback only |
| `image` | `{uri, digest, sif}`; `sif` is `<64 hex digits of the digest>.sif`, relative to `NEMAR_SIF_ROOT` |
| `env` | the allowlisted environment for the container |
| `resources` | `{gpus}`; `--nv` only when above zero, and, when a runner decided the device, only for `cuda` ([the device](#the-device)); a `cuda` decision for `gpus` 0 is refused |
| `limits` | `{max_files, max_total_bytes}` bound the dataset selection only (checked before any file is fetched); they do not bound the outputs |
| `job_token` | the per-job token, sent in the `X-Compute-Job-Token` header, never in a URL |

There are no unknown keys, at any level.
A specification that is not valid never reaches the network: the launcher writes its three files and exits 13 (`runtime_error`, detail `invalid_spec`).

**A dataset version is the data-plane tag, used verbatim.**
It is `latest` or `vN.N.N` (for example `v1.0.2`), the only two forms the data plane accepts; a bare `1.0.2` is a 404 there.
The Worker resolves whatever spelling the user typed into one of those two before it writes the specification, and the launcher refuses anything else as `invalid_spec`.
The local copy and the data plane's routes use the same string.

**The image file is named by the image digest.**
`image.sif` must equal the 64 hexadecimal digits of `image.digest`, then `.sif`, and `image.uri` must end with `image.digest`; any other value is `invalid_spec` (NEMAR's encoder never writes one).
The file is looked up under `NEMAR_SIF_ROOT` and nowhere else: an unset or empty `NEMAR_SIF_ROOT` is `runtime_error` with detail `image_missing` (`sif_root_unset` in the log; there is no fallback to the working directory), and the resolved file must stay under the real root (no symlink out of it: `sif_outside_root`) and be a file (`sif_absent`).
The launcher does not hash the image: only its name ties it to the digest.

The launcher reads the environment value as bytes (`os.environb`), decodes it, hashes the JSON text it decodes to before it parses that text, and records the SHA-256 as `launch_spec_digest` in `provenance.json`, even for a text it then refuses.
The digest is over the text and never over the encoded value, and it is not the job row's `spec_digest`, which NEMAR computes over the job specification it stores.
A value that does not decode to a text has no text to hash: its digest is that of no bytes (as when the variable is not set), and the job is unnamed.

`entry` runs as `python /code/<entry> <args>` for `runtime: python`, and as `/code/<entry> <args>` for `runtime: image`.
A `command` runs as given, followed by `args`.

## Layout

The output directory is `${_tapisExecSystemOutputDir}`, the directory Tapis archives (a runner's is `NEMAR_OUTPUT_DIR`).
The launcher creates `work`, `work/outputs` and `launcher` itself, with `os.mkdir`.
**If `work` or `launcher` already exists, whatever it is (a directory, a symlink), the launcher does not start**: it records `runtime_error` with detail `output_dir_not_empty`, writes nothing into the output directory, and uploads its files from memory only.
A planted `work/tmp -> ..` or `launcher -> /` could otherwise lead a write or a bind mount out of the archived directory.

```text
work/            the container's only archived mount, at /work
  outputs/       what the entry writes (NEMAR_OUT=/work/outputs)
launcher/        written by the launcher, never mounted into the container
  result.json
  provenance.json
  manifest.json
  launcher.log
tapisjob.exitcode
```

Code, datasets and the container's `/tmp` live in node-local scratch (`SLURM_TMPDIR`, else `TMPDIR`), never in the archived directory, and are removed when the run ends.
A scratch directory inside the output directory is refused.

**The container's `/tmp` is scratch, not `work/tmp`.**
The first design bound `work/tmp` at `/tmp`.
That puts every temporary file a job makes into the archived directory, where it counts against the shared account's quota, so `/tmp` is bound to a scratch directory instead.
This deviates from the bind table in the phase issue, on the advisor's recommendation; `work/` stays the only archived writable mount.

The launcher's own files are opened without following a link (`O_NOFOLLOW`), the log exclusively (`O_EXCL`) and each document through a temporary file created exclusively and renamed into place, so a link planted at a final name is replaced, never followed.

## The container

`apptainer exec`, else `singularity exec`.
The arguments are built in one function (`run.build_argv`) and pinned by tests:

```text
exec --containall --cleanenv --no-home --no-mount bind-paths --pwd /work
     --bind <out>/work:/work  --bind <scratch>/tmp:/tmp
     [--bind <scratch>/code:/code:ro]  [--bind <dataset>:/data/<id>:ro ...]
     [--bind <scratch>/serving-index:/data/serving-index:ro]
     [--bind <scratch>/derived:/data/derived:ro]
     --bind /etc/resolv.conf:/etc/resolv.conf:ro
     [--nv]  --env <name>=<value> ... [--env CUDA_VISIBLE_DEVICES=<ids>]  --env NEMAR_OUT=/work/outputs
     [--env NEMAR_DEVICE=<cpu|cuda> --env NEMAR_DEVICE_REASON=<word> [--env NEMAR_GPU_MEMORY_MB=<n>]]
     <image> <entry or command> <args>
```

- **No site binds.** `--no-mount bind-paths` turns off the `bind path` lines of the runtime's own configuration, which would otherwise mount host directories into every container whatever the flags.
- **A PID namespace, proven or refused.** `--containall` gives the container a PID namespace of its own; a runtime whose configuration forbids it (`allow pid ns = no`) carries on without one, and user code could then read the launcher's environment, the job token, out of `/proc`. The launcher fails closed: before any user code runs it must verify the namespace, or it refuses with `runtime_error`, detail `pid_namespace_unavailable`. It reads the setting from the runtime's configuration. When `<runtime> buildcfg` names the runtime's own `SYSCONFDIR`, that directory is authoritative: only `<SYSCONFDIR>/<runtime>/<runtime>.conf` is read, and if it is missing the result is "cannot be verified" (another installation's file in `/etc` says nothing about this runtime). Only when `buildcfg` is unavailable, or prints no `SYSCONFDIR`, are the guesses used: beside the install prefix, `/usr/local/etc` and `/etc`. A `no`, a file that exists but cannot be read, and a value that is neither `yes` nor `no` are refusals, and a configuration that does not mention the setting is the runtime's default, `yes`. For `runtime: python` it also runs a preflight in the job's own image with the same isolation flags and checks that the container's PID namespace is not the launcher's; that proof stands even where no configuration is found. A user image (`runtime: image`) has no Python to rely on, so only a configuration that is found, readable and says `yes` verifies it; with none, the job is refused. The log names which check ran (the configuration file, or the preflight probe and what the configuration said).
- **Bind sources are checked.** Immediately before the container runs, every bind source is examined with `lstat` and must be a real directory, not a symlink; a path holding `,` or `:` is refused (the runtime splits a bind argument on them). `runtime_error`, detail `bind_source_unsafe`. The one file bind, below, has its own check.
- **One host file: name resolution.** Every container gets `--bind /etc/resolv.conf:/etc/resolv.conf:ro`, read-only and after the directory binds, and no other host file.
  The isolation flags leave the container's own `/etc/resolv.conf` empty on Ubuntu hosts with `systemd-resolved` (measured 2026-11, Apptainer 1.5.5), so without it a recipe that reads its Zarr stores over HTTPS cannot resolve a host name.
  Before the bind is added (`run.resolv_bind`), `/etc/resolv.conf` with its links resolved must be a regular file with no group or other write bit, owned by root or by the `systemd-resolve` account (its uid looked up by name; root alone where there is no such account), the account that writes the file the link reaches on those hosts.
  Otherwise, a host with no such file included, the job ends `runtime_error`, detail `bind_source_unsafe`, before the container starts, and the message names no path but `/etc/resolv.conf`.
  The PID namespace preflight does not get the bind (it resolves no name), and the standalone entry's fence allows exactly this file bind and requires every other bind source to be a real directory ([the fence](standalone.md#the-fence)).
- The container's environment is the job's allowlisted variables and `NEMAR_OUT`, nothing from the host, plus `CUDA_VISIBLE_DEVICES` for a GPU job when the scheduler's value is plain (letters, digits and `,:_.-`, at most 128 characters).
  When a runner decided the device ([the device](#the-device)), `--nv` and `CUDA_VISIBLE_DEVICES` are the decision's alone: the named GPU for `cuda`, neither for `cpu`, whatever the scheduler said.
  The runtime reads each `--env` argument as a CSV record, so a value with a comma or a double quote is passed quoted as CSV (`"NAME=a,b"`, the quote doubled); the tests run that against a real runtime.
- The runtime process itself gets only `PATH`, `HOME`, `USER`, `LOGNAME`, `LANG`, `LC_ALL`, `LC_CTYPE`, `TMPDIR` and `XDG_RUNTIME_DIR`, because `APPTAINERENV_*` and `SINGULARITY_BIND` style variables in the launcher's environment would otherwise be honored.
  Under Apptainer and Podman (not Docker) it also gets `DBUS_SESSION_BUS_ADDRESS=unix:path=<XDG_RUNTIME_DIR>/bus`, only when `XDG_RUNTIME_DIR` is a directory the user owns with mode 0700 and `bus` in it is a socket the user owns and not a link (`run.session_bus_address`): rootless Apptainer and Podman apply `--memory` and `--cpus` under cgroup v2 through the user's systemd instance, over that bus. An inherited `DBUS_SESSION_BUS_ADDRESS` is never passed on.
- `launcher/` is a sibling of `work/` and is not mounted, so the container can neither read nor forge the result, the provenance or the manifest.
- `/code`, `/data/<id>`, `/data/serving-index` and `/data/derived` are read-only.
- The container is started in a session of its own, with `oom_score_adj` raised to 1000, so the kernel's OOM killer ends the entry rather than the launcher that has to record it.
  After a SIGTERM the container gets 10 seconds to stop, and the whole process group is then killed (a process that is PID 1 of its namespace ignores a SIGTERM it has no handler for); whatever the entry left running in the group is killed when the container exits.
- **The launcher enforces the end time itself.**
  While the container runs, the launcher compares the clock with the end time (`SLURM_JOB_END_TIME`, else `NEMAR_JOB_END_TIME`) every 0.2 seconds.
  The end time is read once, when the launcher starts: a later extension of the job's limit (`scontrol update`) or a site's `OverTimeLimit` is not seen, so it no longer buys time.
  A value from more than a day before the launcher started (`0` is the start of the epoch) is not an end time: it is treated like a malformed one, and the next variable is tried.
  The launcher reads the wall clock, for the end time and for the 10 seconds after it: a step of the system clock forward ends the job early, as `time_limit`, and a step backward delays the launcher's stop, which the scheduler (or the runner's own monotonic deadline) still bounds.
  When the time has come and no SIGTERM has been received, it logs `deadline reached; stopping the container`, records that moment as the moment of a SIGTERM, sets the stop event and sends SIGTERM to the container's session; the 10 seconds above then end in a SIGKILL of the whole group.
  The record is the one a SIGTERM at the time limit always made, `time_limit` (exit 15), so a job ends the same way whether the scheduler or the runner signals it first, last or never; a SIGTERM that arrived earlier keeps its own moment.
  A job that finishes before its end time is not touched, and neither is one that finishes in the instant the time comes.
  The check is for the container only: a launcher that is past the container (finalizing or uploading) is bounded by the scheduler or the runner, as before.
- **The container child is tied to the launcher's life (Linux).**
  The container child is started with `prctl(PR_SET_PDEATHSIG)` (through `ctypes`, as the runner starts the launcher), so the kernel signals it when the launcher dies, SIGKILL of the launcher or a crash included.
  The signal asked for is SIGKILL under Apptainer, so that the starter dies with the launcher, and SIGTERM under Docker and Podman, so that the engine's client passes it to the container.
  After the call the child checks that its parent is still the launcher that forked it, and exits with status 1 at once if it is not (the launcher died before the call, which the kernel's signal cannot cover).
  The signal follows the thread that created the child, so the container is started from the main thread, the thread that lives as long as the launcher, and a start from any other thread is refused as a launcher bug (`internal_error`).
  Where the call does not exist (another system, no `ctypes`) or the kernel refuses it, the log says `pdeathsig_unavailable` once and the container starts without it.
  What the tests prove is that the child gets the signal when the launcher is killed, with the stand-in runtimes, in which the child is the entry itself; what a real runtime then does with it is checked in the staging drills, not by this repository's tests.
  Two residuals are known.
  With a setuid-mode Apptainer install the starter is a set-user-ID binary, and `prctl(2)` clears the parent-death signal on exec of such a binary, so those containers are orphaned as before (the general rule, which covers an engine installed through a set-user-ID helper too, is in [When the runner dies](runner.md#when-the-runner-dies)).
  Under Docker and Podman the signal is a SIGTERM, and nothing follows it with a SIGKILL once the launcher is gone, so an entry that is PID 1 of its container with no handler for SIGTERM stays running until the runner removes the container (at the job's end or at the runner's next start).
  The guarantee where the signal is unavailable is the one of [When the runner dies](runner.md#when-the-runner-dies).
- Exit status 255 is `entry_failed` like any other non-zero status, and is charged: the runtime's own fatal exit and an entry that exits 255 (or `-1`) cannot be told apart once user code could have run, and refunding it would let any entry refund itself. `runtime_unusable` is only for a runtime binary that cannot be started and for a preflight that failed, both before any user code.

The entry's standard output and error go to Tapis's `tapisjob.out`; the launcher's own log goes to `launcher/launcher.log` and to standard error.
`tapisjob.out` is user output: NEMAR must never parse it.

**The end of the entry's standard error is kept in `launcher.log`** (`nemar_launch/entry_tail.py`, nemarOrg/nemar-process#132).
The entry's standard error reaches the launcher through a pipe; a thread copies every byte to a duplicate of the launcher's own standard error as it comes (so `tapisjob.out` still has it, and a runner, which discards the launcher's standard error, loses nothing it had) and keeps the last 4,096 bytes.
The entry's standard error is therefore a pipe, not a terminal, on every path, `nemar-launch-local` included: a program that colors or buffers its output by whether standard error is a terminal (`isatty`) behaves as it does under a scheduler, which is accepted.
When the entry exits non-zero, the launcher logs `run: the last N lines of the entry's standard error follow` (`run: the last line of the entry's standard error follows` for one, with ` (what came before was cut)` when the entry wrote more than the tail) and then each line as `entry stderr| <line>`, or `run: the entry wrote nothing to its standard error`; a successful entry's standard error is not logged.
So a recipe's refusal (`the Zarr serving copy was refused: ...`, `internal_error: ...`) is in the job's own records on the runner and the Tapis path alike.
It is in `launcher.log` and not in `result.json`, whose shape is nemar-cli's (the closed `result` of the launch specification schema, `docs/contracts.md`): a field added here would be refused there.
The bytes come from the container and are not trusted, so the tail is bounded and sanitized before it is logged:
at most 20 lines of at most 240 characters each (a longer line is cut to 237 and `...`), from the last 4,096 bytes; a line cut at the front is dropped whole, and when it was the only line (one line longer than the tail) the fixed line `<the last line was longer than the tail and is not logged>` is logged in its place;
the job token, the encoded launch specification and the lease are replaced with `<redacted>` wherever they occur, before any line is cut;
an address with a query, a fragment or a user name (the shape of a presigned address) becomes `<address withheld>`, while one without them is kept, as the launcher logs host and path;
a line that names a credential (`token`, `signature`, `x-amz-`, `authoriz`, `bearer`, `credential`, `password`, `secret`, `NEMAR_LAUNCH_SPEC`, in any case) is replaced whole by `<line withheld>`;
and every character that is not printable (Python's `str.isprintable`: C0 and C1 controls, tab included, the separators U+2028 and U+2029 that `str.splitlines` breaks at, spaces other than U+0020, format characters such as U+202E, unassigned code points, and the lone surrogates that bytes which are not UTF-8 decode to) is written as a visible escape, `\xNN`, `\uNNNN` or `\UNNNNNNNN` (`\x1b`, `\u2028`, `\udcff`), here and in every message the log writes (`provenance.visible`); an escape holds no line break, so each line is one line with the fixed prefix and the entry cannot forge a line of the launcher's own, and the code point (for a byte that is not UTF-8, the byte: `\udcff` is 0xFF) can be read back.
The container never receives the token, the specification or a presigned address (`--cleanenv` and the allowlisted environment), so these rules are a second line.
The pipe changes how the container's process is started (its standard error), not the `apptainer exec` arguments; `tests/launcher/test_entry_stderr.py` fails when the capture, the redaction or the non-zero condition is removed.

Before anything is downloaded, in this order: the runtime and the image (`no_container_runtime`, `image_missing`), the bundle and the entry (`entry_not_found`), the PID namespace check, then the datasets, so a missing entry wastes no download and a staging failure never masks `entry_not_found`.

## Bundle

`POST <api_base>/compute/jobs/<job_id>/bundle` with the token returns a ten-minute presigned address of `bundle.tar.gz`; it must be HTTPS (HTTP only on loopback).
The launcher downloads it to scratch with the same retry, size and SHA-256 checks as a dataset file, then inspects every member of the archive before extracting any.
A redirect is followed only to an allowed address, never from HTTPS down to HTTP.
An archive is refused whole when a member is absolute, contains `..` or an empty segment (`a//b`), is a link, a device, a FIFO or another special file, appears twice, or has a file as a parent.
`tar -czf bundle.tar.gz -C dir .` writes `.` and `./name`: a leading `./` is stripped and the root entry is allowed.
Reading is bounded: more than 100,000 members (counted while the headers are read), more than 4 GiB of file data, a decompressed stream past that plus 128 MiB, or a long-name or pax header over 1 MiB is `archive_too_large`.
Extraction is hand-written, creates regular files and directories only, and removes the setuid, setgid, sticky and group and world write bits.

## Serving index

A specification of version 2 (`nemar.launch-spec.v2`, read by this launcher as version 3) may carry `serving_index`, the SHA-256 and size of the serving copy's `index.json` that NEMAR's Worker staged for a recipe run of the archive copy (nemar-cli ADR 0141); every version 1 document is a version 2 document.
After the datasets are staged, `POST <api_base>/compute/jobs/<job_id>/serving-index` with the token returns a ten-minute presigned address of that copy, which the launcher downloads to scratch with the same retry, size and SHA-256 checks as a dataset file, before the container runs and so before the job's network is fenced.
The file is placed at `<scratch>/serving-index/index.json`, read-only, in a read-only directory that is bound read-only at `/data/serving-index`: the Worker names `/data/serving-index/index.json` after `--serving-index` in the job's arguments.
Any failure ends the job `dataset_fetch_failed` before the container runs: `serving_index_mismatch`, the platform's, for a size or SHA-256 that differs, and `fetch_failed`, `bad_response` or `disk_error` as for the bundle.

## Derivative inputs

A specification of version 3 (`nemar.launch-spec.v3`) may carry `derivative_inputs`, the stored derivative files NEMAR's Worker staged for a recipe that starts from another recipe's stored product (nemar-cli ADR 0148; `nemar-ica` from `nemar-floor`'s `desc-nemarfloor_decisions.json`): each entry names the parent `recipe`, the parent derivative's `key`, the file's `path` at the root of that product (one segment), and the `sha256` and `size` (at most 256 MiB) of the staged bytes.
Every version 1 or 2 document is a version 3 document with the same bytes.
After the serving index, for each entry in order, `POST <api_base>/compute/jobs/<job_id>/derivative-input` with the token and the body `{"sha256": <the entry's sha256>}` returns a short-lived presigned address of the staged copy, which the launcher downloads to scratch with the same retry, size and SHA-256 checks as the serving index, before the container runs and so before the job's network is fenced.
Each file is placed at `<scratch>/derived/<recipe>/<path>`, read-only, in read-only directories, and `<scratch>/derived` is bound read-only at `/data/derived`, so the job reads the file at `/data/derived/<recipe>/<path>`.
The launcher adds no argument: the Worker writes the path in the job's `args` (for `nemar-ica`, `--floor-decisions /data/derived/nemar-floor/<path>`).
Two entries with one `recipe` and `path` would put two files in one place; the schema cannot state that rule, so the launcher refuses such a specification as `runtime_error`, detail `invalid_spec`, before anything is fetched.
Any other failure ends the job `dataset_fetch_failed` before the container runs: `derivative_input_mismatch`, the platform's, for a size or SHA-256 that differs, and `fetch_failed` (a refusal of the route, an address that expired or is gone, a transport fault), `bad_response` or `disk_error` as for the bundle.
A launcher that reads only launch-specification versions 1 and 2 refuses a specification that carries the member (the root is closed), so NEMAR hands one only to a runner whose version reads it (nemar-cli ADR 0148; runner 0.1.3 is the first).

## Datasets

For each dataset the launcher reads `GET <api_base>/data/<id>/<version>/manifest.json` (entries `{path, size, checksum?, checksum_algorithm?, bytes_url, url}`, at most 38,000), where `<version>` is the tag from the specification.
Each `bytes_url` must be HTTPS (HTTP only on loopback).
It selects the files the `include` globs name (all when there are none), and checks the selection against `limits` before fetching any byte.

**The `include` dialect** is the shared contract's (the `include` description in the schema), matched against manifest paths relative to the dataset root, case-sensitive, with no escapes:

- `**/` at the start of a path segment matches zero or more directories (`a/**/b` matches `a/b`, `**/README` a top-level `README`);
- `**` anywhere else matches any run of characters including `/` (`a**b` matches `a/x/b`, and `sub-01/**` everything inside `sub-01`); three or more stars in a row are this too, never `**/`;
- `*` matches any run of characters and `?` exactly one, and neither ever matches `/`;
- `[abc]`, `[a-c]` and `[!abc]` are classes, by code point; a class never matches `/`, so `[!a]` is any one character except `a` and `/`;
- a class ends at the first `]` after its start, so `[]` and `[!]` are empty classes; a range that ends before it starts (`[z-a]`) is refused too; a `[` with no `]` after it is a literal `[`;
- a caret is an ordinary character everywhere (`[^a]` holds a caret and an `a`), and a leading dot is not special.

An empty class and an inverted range are `bad_include`, and that is the whole of what is refused (`include_pattern_problem`, checked against nemar-cli's own lists by the drift tests).
Every pattern is compiled before any file is selected, so a refused pattern is `bad_include` whatever else the job names.

Matching never backtracks: a pattern is compiled to an automaton whose states are the bits of one integer, and a path costs its length times a few integer operations (`launcher/nemar_launch/include.py`).
A regular expression, or a glob that backs up to an earlier `*`, can take exponential or cubic time on a hostile pattern, and a job's author writes the pattern.

- **bind**: when `NEMAR_LOCAL_DATASETS_ROOT` holds `<id>/<version>/` (a real directory, not a symlink) and every selected file there matches the manifest by size and checksum (sha256 for `sha256`, `SHA256` and `SHA256E`, md5 for `md5`, `MD5` and `MD5E`, sha512 for `SHA512` and `SHA512E`, or the git blob SHA-1 for `git`), that directory is mounted read-only; no file is requested.
  The algorithm name is matched in any ASCII case; the data plane serves `git`, `sha256` and `md5`, all lowercase, with the checksum a bare hex value.
  A symlink, a missing file, a different byte or an entry without a checksum falls back to download.
  The whole directory is mounted, so files the `include` globs did not select are visible too; only the selected files are verified.
- **unknown algorithm**: a selected entry is refused as `bad_manifest` before anything is fetched or bound when it names an algorithm outside the accepted names (with or without a checksum), or has a checksum and no algorithm name; it is never passed on its size alone.
  That includes the word `unknown`, which the data plane yields for a stored checksum that has no algorithm prefix, and any name with a non-ASCII letter.
  The log line names the dataset, version, path and the algorithm name, never a checksum value.
  Checked by size only, by design: an entry with a known algorithm name and no checksum, and an entry with neither.
  A checksum value is compared whole, after lower-casing: a value with whitespace or a suffix (a SHA-256 value of 65 characters, say) never matches and fails as `checksum_mismatch` or falls back to download when binding.
- **download**: each file from its `bytes_url` into scratch, five attempts with backoff and jitter, `Range` resume after a truncated body, size and checksum checks, four files at a time.
  A 502 whose `error` is "Published file is missing from storage" is lost content: it is not retried and its path is logged.
  Any other 502 is a transport fault and is retried.

A manifest path that could leave the dataset directory is refused before anything is downloaded.
A SIGTERM during staging stops it: the entry does not run and the staging record does not claim files were staged.

## Live progress

While the entry runs, the launcher reports the job's live progress (ADR 0134 decision 3), the closed `nemar.progress.v1` object of the pinned contract ([contracts.md](contracts.md)): which checkpoint the run is at, and, per checkpoint, how many recordings passed, failed and were skipped of all the run found, with the ten most recent failures (path, code, step, checkpoint).
It is built from two files the recipe writes under `NEMAR_OUT` (the host's `work/outputs`): the recipe's progress file, `.nemar-progress/progress.json` ([recipes.md](recipes.md)), and its recordings table.
The counts follow nemar-cli's counting rules, ported in `nemar_launch/checkpoints.py` and replayed against nemar-cli's vectors, over the recordings that have ended; the total is every recording the run found.

Both files are written by the container, so neither is trusted: each is opened one path component at a time without following a link, starting at the launcher's own `work` directory and going through `outputs` (the container can replace `outputs`, which is inside its mount, with a link; that is refused, on every read), the last one without blocking (a FIFO is refused, never waited on), it must be a regular file, its JSON is read strictly, and only the table's complete lines are read. The progress file is at most 64 KiB; the table is streamed line by line, keeping only the `path`, `status`, `code` and `step` columns and no path longer than the contract carries (256 characters; such a row still counts, but names no failure), and is refused past 64 KiB on one line, past 1,000,000 rows (the contract's cap on recordings) or past 256 MiB read (`too_large`). A report built after the reporter was stopped (the container has exited) is written but never posted.
Nothing read from them is logged; a recording path the contract cannot carry is left out of the failures and still counted; and before anything is written or sent the object must pass the schema copy and the rules no schema can state.
When there is no progress file (an entry that is not a recipe that declares checkpoints), there is no report and the job's states are as before (ADR 0134 decision 8).

A thread beside the container builds the object once a minute (the first as soon as it can be built) and writes it to `launcher/progress.json`, replacing the file in one step.
On Tapis (no lease), it also posts it to `POST <api_base>/compute/jobs/<job_id>/progress` with the job token, never following a redirect, with a 15-second timeout.
A 429 waits what its `Retry-After` asks (ASCII digits only, between 1 and 600 seconds, 60 when it says nothing); a 408, a 425, a 5xx, a timeout or a network fault tries again at the next report; a 2xx is accepted, a body that is not JSON (a proxy's page) included, and does not stop the posts; any other refusal stops the posts for the rest of the job. If the reporter's thread cannot be started, the job runs without live progress and the log says `progress_reporter_not_started`.
Under a runner (a lease) nothing is posted: the runner reads `launcher/progress.json` and carries it on its heartbeat ([runner.md](runner.md)).
A report never fails the job: every fault is caught and logged once, as a fixed word.
`launcher/progress.json` is not one of the four launcher files and is never uploaded.

Deploy order: the Worker that accepts the route and the heartbeat's `progress` field (nemar-cli's Phase 2 of epic nemarOrg/nemar-cli#2324) goes out before a launcher or runner that sends them; an older Worker refuses the route (the posts stop) and the heartbeat field (the runner then sends plain heartbeats).

## After the entry exits

The launcher reads `work` back with the container gone.
The walk is iterative (an explicit stack, so a 1,000-level tree cannot raise a recursion error) and changes directory into each directory in turn, so a path longer than the system's limit is no obstacle.
Every directory is first made owner-readable, writable and searchable (`u+rwx`), so what a read-only or mode-000 directory holds can be listed and removed.

- A symlink anywhere under `work` is unlinked and recorded in the log; so is a FIFO, socket or device (a hash of a FIFO would never return). One that cannot be unlinked is recorded and left out: it never reaches the manifest or the upload.
- Only regular files under `work/outputs` enter the manifest, sorted by path, hashed through a descriptor opened without following a link whose size must still match.
- A name the Worker would refuse is left out and recorded: a backslash or control character, an empty, `.` or `..` segment, more than 512 UTF-16 code units, or a results key `jobs/<id>/outputs/<path>` of more than 1,024 UTF-8 bytes.
- **Limits are enforced before any file is hashed.** More than 100,000 outputs is `too_many_outputs`, and so are outputs whose entries alone would make the outputs request larger than 64 MiB (counted as the files are met, so none is hashed for a request that cannot be sent); non-ASCII characters in a name are counted as the 6-byte `\uXXXX` escapes the request carries, more than the Worker's 1,700-byte allowance an entry assumes (nemarOrg/nemar-cli#2498, `docs/unverified.md`); a file over 5,000,000,000 bytes is `results_too_large`; there is no limit on the total, because `limits` bound the dataset selection only and the Worker's route refuses an excess (charged as the same word). Each ends as `result_upload_failed` with that word as the detail (the submitter's, not the platform's), the manifest is empty and no output is uploaded.
- **An output that cannot be read** (a mode-000 file, or a directory that cannot be listed even after the `chmod`) is never skipped silently: the job ends `runtime_error` with detail `outputs_unreadable`, the manifest is empty and no output is uploaded. A mode-000 directory is made searchable and read normally.

`provenance.json` holds the launch specification digest, the bundle digest, the image URI and digest, a free-text runtime version (the container runtime's own version line and the host Python), the staging records (`id`, `version`, `mode`, `files`, `bytes`), phase timings (`code_fetch`, `staging`, `run`, `finalize`), the Slurm job id and the entry's exit code. When a runner decided the device it also holds a `device` object ([the device](#the-device)).
`result.json` holds the failure code, a fixed-word detail, the exit number and the entry's exit code.
All three are validated against the schema's `$defs` in the tests.

## What is guaranteed

Once the specification parsed, however a phase ends, **including an unexpected error in the launcher itself** (a bug, a fault nothing planned for):

- `result.json`, `provenance.json` and `manifest.json` are produced, and `result.json` names the FIRST failure, or none. They are kept in memory as well as written into `launcher/`; if the directory cannot be written they are sent from memory.
- the four launcher files are uploaded: by the full upload when it can complete, and otherwise by the launcher-only upload (no `complete`).
- the exit number is 0, or 10 to 16 for the first failure.
- an unexpected error is `runtime_error` (or `result_upload_failed` during the upload) with detail `internal_error`, and only the exception's class name is logged.

Not guaranteed: a specification that does not parse has no API address, so nothing is uploaded (the three files are still written); a refused output directory gets no file written into it; a launcher killed with SIGKILL (the kill signal, which no program can catch), or a node that dies, leaves what it had written and nothing else (its container, on Linux, is sent a signal by the kernel, which may not end it: see [The container](#the-container)).
A SIGTERM that arrives after the container exited is still recorded: the record never says success for a job Slurm terminated, and once the stop event is set no further output upload starts.

## Upload

After the documents are written the launcher uploads, with the token only on NEMAR's own routes:

1. `POST <api_base>/compute/jobs/<job_id>/outputs`: the launcher's own version (`launcher_version`, `nemar_launch.__version__`), every output's path, size and SHA-256, and the sizes of the four launcher files; the answer is one presigned address per file, each with the headers that address signs (`headers`; absent or empty means none). The request is validated against the schema's `outputs_request` and capped at 64 MiB before it is sent; over the cap is `too_many_outputs`. The Worker is the authority on the size: it reads at most `min(64 MiB, max(1 MiB, 8,192 + maxFiles × 1,700))` bytes for the job's own result limit `maxFiles` (nemar-cli's `outputsBodyLimitBytes`), and the launch specification does not carry that limit, so the launcher caps at the most the formula can give and leaves a smaller limit to the Worker, which refuses an excess as `too_many_outputs` too. The body is encoded once, and a retry or a re-request after an expired address sends the same bytes. The answer is read up to 64 MiB plus 8 KiB for each file (the path twice, once percent-encoded in its address, with room); a longer answer is `too_large` in the log and `fetch_failed` as the detail, never cut short and read as `bad_response`. The Worker's own bound on the answer is nemarOrg/nemar-cli#2499. Each address must be HTTPS (HTTP only on loopback).
2. A PUT of each file to its address, with exactly the headers the answer named for it: outputs first, four at a time; then the launcher files in `codes.UPLOAD_ORDER`, `result.json` last. Three attempts each with backoff; no redirect is followed; the token is not sent. The launcher files are sent from memory (the documents, and a snapshot of the log as it was when its size was declared, although the launcher keeps logging).
   An address lives about an hour and a large upload can outlive it, so an expired address (403) is **re-requested up to 2 times for each file, and at most 50 times for the whole run**, then the file fails. The launcher-only follow-up has a budget of its own.
3. `POST <api_base>/compute/jobs/<job_id>/outputs/complete` after every PUT succeeded. `complete` is the commit: files without it are not a result. It is retried on a transport failure and, three times in all, on a 409 `results_incomplete`, so **NEMAR may see `complete` more than once and must treat it as idempotent**.

A job that failed earlier still uploads what it made and the launcher files, and calls `complete`.

When the full upload fails (a refusal for a size cap or a quota, a PUT that fails past its retries, a refused `complete`), the launcher makes one more request that names no outputs and uploads only the four launcher files, so NEMAR can read why; `complete` is not called then.
The failure is `result_upload_failed`, and it never replaces an earlier failure code.

**A signed checksum is sent only when the answer names it** (plan derivative-store-direct, card NP3; nemar-cli ADR 0175).
The Worker signs `x-amz-checksum-sha256`, the base64 of the SHA-256 the request declared for a file, into that file's address only for a request whose `launcher_version` is at or above the first release whose launcher sends it (nemar-cli's `CHECKSUM_RUNNER_VERSION`), and names it in the item's `headers`.
The launcher sends every header an item names as it is named and never computes one: an item that names none gets none.
Launcher 0.2.0 is the first that states `launcher_version` and sends the header, so `CHECKSUM_RUNNER_VERSION` is set to 0.2.0 once a runner release carries it; that release ships the launcher together with card NP4, and a Tapis application of the launcher at 0.2.0 is registered by the owner when Tapis goes live.
Storage then refuses a body of another digest with a 400 `BadDigest`, which fails that file like any other 4xx (it is not retried), and the upload fails as for any failed file (`upload_failed`).
A header name that is not an HTTP token, a value that is not visible ASCII (at most 1,024 characters, inner spaces and tabs allowed), a header named twice, one that would replace a header the launcher sets itself (`Content-Length`, `Content-Type`, `User-Agent`, `Host`), or a hop-by-hop or framing header (`Transfer-Encoding`, `Connection`, `Keep-Alive`, `TE`, `Trailer`, `Upgrade`, `Expect`, any `Proxy-` header) makes the answer `bad_response` before any PUT.
Whether R2 enforces a signed checksum is not verified (see [unverified.md](unverified.md)).

**The release order.** The runner release that carries launcher 0.2.0 (runner 0.1.4, launcher 0.2.0) also states the runner's disk at every claim (`free_disk_bytes`, [runner.md](runner.md#the-runners-disk)), which a Worker accepts only from nemarOrg/nemar-cli#3052 (card SIG1c) on, because the claim request is closed.
So nemar-cli's SIG1c reaches production (the owner's hand deploy) before the owner tags the runner release; the runner's fallback for a refused field covers a rollback only.

### Where a pipeline product goes

The launcher never chooses where a file goes, so a pipeline product that goes straight into NEMAR's public derivative store needs no launcher change.
For a pipeline job that the Worker decides is direct (among its conditions, the owner's switch is on, nemar-cli's public-view contract lists the recipe version, and the dataset is eligible), the addresses of the job's `product/` files point into NEMAR's public S3 bucket under `{dataset}/nemar-derivatives/{folder}/`, the address of any product file whose name ends in `_runner.json` (the job's runner file, `desc-<label>_runner.json`) points into a private records bucket, and the launcher's four files keep their results addresses.
The launcher PUTs each file to the `https` address it is given, as for any job, with the `headers` its upload item names ([Upload](#upload)); any other key of the open answer (`outputs_response`) is ignored.
The outputs request states the launcher's `launcher_version`, but until nemar-cli's `CHECKSUM_RUNNER_VERSION` is set at or below it every `headers` is empty, no address signs a checksum, and a job whose product has a file over 1 GiB is not direct.
The path check above stays (`output_path_ok`), but a direct job's product keys are checked more strictly: before it claims any bytes, the Worker refuses the whole outputs request (`invalid_spec`, which the launcher records as `outputs_refused`) when a product path holds `..`, `#` or `?` anywhere, a `%` sequence that does not decode, or would make a key in the store of more than 1,024 bytes.

## Failure codes, exit numbers and details

Exactly these seven codes, in nemar-cli's order; the first failure wins.

| Exit | Code | When |
|---|---|---|
| 0 | none | nothing failed |
| 10 | `code_fetch_failed` | the bundle route refused, the download failed, the digest or size differs, the archive is unsafe |
| 11 | `dataset_fetch_failed` | a manifest, file, checksum, size, path or cap failure while staging, or a staged serving index or derivative input that cannot be fetched or is not the one named |
| 12 | `entry_not_found` | the entry is not a file in the bundle |
| 13 | `runtime_error` | the entry exited non-zero; an unsupported runtime or invalid specification; the output directory, bind sources, PID namespace, runtime or image refused; an output that cannot be read; a SIGTERM before the time limit |
| 14 | `out_of_memory` | exit status 137 (SIGKILL) |
| 15 | `time_limit` | a SIGTERM at or after the end time (`SLURM_JOB_END_TIME`, else `NEMAR_JOB_END_TIME`) minus 120 seconds, or the end time itself reached while the container runs |
| 16 | `result_upload_failed` | the upload failed or the results were over a limit, and nothing failed earlier |

**Every detail the launcher can emit is a declared word**, listed per code in `codes.LAUNCHER_DETAILS` and shared with nemar-cli (`LAUNCHER_DETAILS` in `shared/compute-state.ts`), so NEMAR decides who pays from a table:

| Code | Details |
|---|---|
| `code_fetch_failed` | `unsafe_archive`, `archive_too_large`, `bad_response`, `fetch_failed`, `checksum_mismatch`, `digest_mismatch`, `size_mismatch`, `content_missing`, `disk_error` |
| `dataset_fetch_failed` | `bad_include`, `too_many_files`, `too_many_bytes`, `dataset_not_found`, `bad_manifest`, `manifest_too_large`, `unsafe_path`, `bad_response`, `fetch_failed`, `checksum_mismatch`, `size_mismatch`, `content_missing`, `file_not_found`, `disk_error`, `serving_index_mismatch`, `derivative_input_mismatch` |
| `runtime_error` | `entry_failed`, `terminated`, `runner_stopping`, `outputs_unreadable`, `invalid_spec`, `unsupported_runtime`, `scratch_in_output`, `scratch_unavailable`, `no_container_runtime`, `image_missing`, `image_unverified`, `runtime_unusable`, `internal_error`, `output_dir_not_empty`, `bind_source_unsafe`, `pid_namespace_unavailable` |
| `result_upload_failed` | `results_too_large`, `results_quota_exceeded`, `too_many_outputs`, `outputs_unreadable`, `bad_response`, `fetch_failed`, `incomplete_plan`, `upload_failed`, `outputs_refused`, `complete_refused`, `internal_error` |
| `entry_not_found`, `out_of_memory`, `time_limit` | none |

`image_unverified` is the runner's word and never the launcher's: a runner ends a job with it, without launching, when the image's signature does not verify ([runner.md](runner.md#the-image)); the table lists it because NEMAR declares it for the launcher's code `runtime_error`.
`runner_stopping` is also the runner's word and never the launcher's: the runner records it under `runtime_error` when its own service stops while the job is its responsibility ([runner.md](runner.md)); it is attributed to the platform, so the failure does not count against the dataset and the run can be retried.
A transport fault (a status, a timeout, a dropped connection, a refused redirect) is `fetch_failed`, and a Worker route's own refusal is `outputs_refused` or `complete_refused`; the exact word (`http_503`, `timeout`, the route's `code`) is kept in the log line only.
The three results refusals `results_too_large`, `results_quota_exceeded` and `too_many_outputs` are recorded as the route named them.

Who pays: a detail is the platform's, and the job is refunded, if and only if a submitter cannot cause it with a valid specification and bundle (`codes.PLATFORM_LAUNCHER_DETAILS`): everything above except `unsafe_archive`, `archive_too_large`, `bad_include`, `too_many_files`, `too_many_bytes`, `entry_failed`, `terminated`, `outputs_unreadable`, `results_too_large`, `results_quota_exceeded` and `too_many_outputs`, which are the submitter's and are charged, even under a fetch code.
A signal death of the entry is reported as 128 plus the signal, as a shell does, in `entry_exit_code`.

**Every `image_missing` names its reason in the log**, as `image_missing reason=<word>` with at most a number in brackets, from a closed list (`provenance.IMAGE_MISSING_REASONS`); the words are log words only, and the detail stays `image_missing` for every one:

| Reason | When |
|---|---|
| `runtime_unsupported` | `NEMAR_CONTAINER_RUNTIME` names no runtime the launcher drives |
| `registry_not_allowed` | the image's registry is not on `NEMAR_ALLOWED_REGISTRIES` |
| `absent` | the standalone entry without `--pull`: the engine does not have the image |
| `pull_failed (exit <status>)` | the engine ran the pull and refused: a registry that refused it (an anonymous pull quota per source address, for one), a digest it does not serve, or no network |
| `pull_timeout` | the engine's pull did not finish in 30 minutes, and was killed |
| `pull_not_started` | the engine could not be started to pull |
| `not_inspectable` | pulled, but `image inspect` cannot find it |
| `volumes_declared` | the image's configuration declares a `VOLUME` |
| `sif_root_unset` | `NEMAR_SIF_ROOT` is unset or empty |
| `sif_root_missing` | the standalone entry with `--pull`: `NEMAR_SIF_ROOT` is not a directory |
| `sif_absent` | no image file named by the digest under `NEMAR_SIF_ROOT` |
| `sif_outside_root` | the image file resolves outside `NEMAR_SIF_ROOT` |
| `sif_pull_failed (exit <status>)` | the standalone entry with `--pull`: Apptainer ran the pull of the signed SIF artifact and refused |
| `sif_pull_timeout` | that pull did not finish in 30 minutes, and was killed |
| `sif_pull_not_started` | Apptainer could not be started to pull |
| `sif_pull_empty` | that pull exited 0 and wrote no file, or an empty one |

## Environment

| Variable | Who sets it | Meaning |
|---|---|---|
| `NEMAR_LAUNCH_SPEC` | the Worker, through Tapis | the launch specification as base64url of its JSON text; holds the job token |
| `_tapisExecSystemOutputDir` | Tapis | the output directory |
| `NEMAR_HOST_PYTHON` | the application definition, optional | the host Python to use |
| `NEMAR_LOCAL_DATASETS_ROOT` | the application definition, optional | root of NEMAR's own copy of datasets, `<root>/<id>/<version>/` |
| `NEMAR_SIF_ROOT` | the application definition | the directory `image.sif` is looked up in; required, except under Docker or Podman |
| `NEMAR_RUNNER_LABEL` | a runner, required under Docker or Podman | the runner's registration id (`rnr_` and 24 lowercase hexadecimal digits), put on every container as `nemar.runner`; ignored under Apptainer ([Docker and Podman](#docker-and-podman)) |
| `NEMAR_ALLOWED_REGISTRIES` | a runner, optional | under Docker or Podman, the registries an image may come from, comma-separated; unset is `ghcr.io` only ([Docker and Podman](#docker-and-podman)) |
| `NEMAR_CONTAINER_RUNTIME` | a runner, optional | `docker` runs the image through Docker, `podman` through rootless Podman's verified path; unset or `apptainer` is the Apptainer path ([Docker and Podman](#docker-and-podman)) |
| `XDG_RUNTIME_DIR` | the system, or a runner under Apptainer or Podman | under Podman, passed to Podman only when it is a directory the user owns with mode 0700, else Podman is `runtime_unusable` ([Podman](#podman-one-verified-path)); when it is such a directory and holds the user's `bus` socket, the runtime also gets `DBUS_SESSION_BUS_ADDRESS` derived from it, never the inherited value |
| `SLURM_TMPDIR`, `NEMAR_SCRATCH_DIR`, `TMPDIR` | Slurm, a runner, the system | where scratch goes, in that order |
| `SLURM_JOB_END_TIME`, `NEMAR_JOB_END_TIME`, `SLURM_JOB_ID` | Slurm, a runner, Slurm | the time limit rule (the first valid of the two), and the job id in provenance |
| `NEMAR_OUTPUT_DIR` | a runner | the output directory when Tapis's is unset |
| `NEMAR_LEASE_ID`, `NEMAR_ENFORCE_LIMITS`, `NEMAR_CPUS`, `NEMAR_MEMORY_MB` | a runner, optional | the lease and the runtime limits ([Outside Tapis and SLURM](#outside-tapis-and-slurm)) |
| `NEMAR_DEVICE`, `NEMAR_DEVICE_REASON`, `NEMAR_GPU_ID`, `NEMAR_GPU_INDEX`, `NEMAR_GPU_MEMORY_MB` | a runner, only for a job that asked for a GPU | what the runner decided for the device ([the device](#the-device)) |
| `CUDA_VISIBLE_DEVICES` | Slurm | passed into the container for a GPU job when plain |

Tapis archives `tapisjob.env` by default and the specification carries the job token, so the launcher never prints the specification, the token or a presigned address.
Logs show a URL as host and path only (`net.redact`, which never raises), and never copy a response body.

## Developing

```bash
uv sync --frozen
uv run pre-commit install        # once per clone: ruff on the staged files and ty before each commit (below)
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run pytest --cov=launcher --cov-fail-under=85
uv run --no-project --python 3.9 --with pytest --with jsonschema pytest tests/launcher
uv run python scripts/build_launcher_zip.py --check
```

The tests use real files, real processes and local HTTP stand-ins built on the standard library (`tests/standin/`): a data plane over `tests/fixtures/dataset/` that, like the real one, serves only `latest` and `vN.N.N`, NEMAR's compute routes with an object-storage PUT receiver, and a strict stand-in for the container runtime binary for the tests that are about the launcher's flow.
No response in a stand-in was recorded from the real service; the shapes come from the contract files.
The wrapper tests run the zip unpacked the way Tapis does.

The container tests (marker `apptainer`) need a real Apptainer or Singularity binary.
They skip locally, with the reason stated, where there is none, and run in CI against a pinned Apptainer and a small public image pinned by digest.
In CI `NEMAR_REQUIRE_APPTAINER=1` turns a missing binary into a failure.
The runtime configuration tests (`test_runtime_config.py`) also change the runtime's system configuration with `sudo`, as the hosted CI runner permits, and put it back.
To run the container tests on a Linux machine with Apptainer, `uv run pytest -m apptainer`; `NEMAR_TEST_SIF` names a prebuilt image to skip the pull.

### Pre-commit hooks

`.pre-commit-config.yaml` runs the static checks of CI's `lint` job before a commit lands, so a lint failure rarely reaches CI.
Install it once per clone, and run it over the whole tree whenever you like:

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

The four hooks are local and run through `uv run --frozen`, so the tools are the versions `uv.lock` pins and the hooks hold no pin of their own.
`uv` has to be on the `PATH` of whatever makes the commit.

| Hook | Runs | On |
|---|---|---|
| `ruff-check` | `ruff check --fix --unsafe-fixes --exit-non-zero-on-fix --force-exclude` | the staged Python files |
| `ruff-format` | `ruff format --force-exclude` | the staged Python files |
| `ty-check` | `ty check` | the whole project, once per commit, when a staged file is Python |
| `ty-check-floor` | `ty check --python-version 3.9 launcher observer` | the launcher and the observer, once per commit, when a staged file is Python |

A hook that changed a file fails the commit: stage the result and commit again.
`--unsafe-fixes` also applies the fixes ruff marks unsafe (it deletes a `print` that a rule flags), so read the diff before staging it.
ty resolves imports from the project environment.
If you have installed the runtime group into it (`--group runtime`), run `uv sync --frozen` first: ty then also finds eegprep and torch, and can report what CI's `lint` job, which has the development environment alone, does not.

`tests/test_precommit.py` reads `.pre-commit-config.yaml` and the workflow file that defines the `lint` job, and fails when a hook's ruff or ty command differs from CI's or a hook pins a tool version of its own.
