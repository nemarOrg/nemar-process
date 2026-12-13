# The Tapis definitions and the observer: what the operator does

NEMAR runs its compute jobs through one Tapis tenant, on one execution system, as one community account.
This page is for the person who sets that up and keeps it running: what the repository provides, what only the operator can supply, and how the definitions are registered.
Nothing here is registered by CI or by a coding agent, and no tenant, host, account or allocation is named anywhere in this repository.
Real values live in secrets and in the gated documentation, never here.

**Registration is BLOCKED.**
Nothing is to be registered with any tenant until the owner items recorded on nemarOrg/nemar-process#9 are settled:
the release-asset procedure (immutable releases, tag rulesets and a reviewed release workflow),
whether the entry scripts delete the launch files after the job starts,
whether the launcher adds `--no-mount hostfs`,
and confirmation on the tenant of every Tapis behaviour marked "from source, to confirm on the tenant".
The encoding of the launch specification is no longer one of them:
the value of `NEMAR_LAUNCH_SPEC` is the base64url encoding (no padding) of the specification's JSON text,
so a shell that sources the launch file reads only letters, digits, `-` and `_`,
and the launcher decodes it strictly.
No job with a real token is to be submitted before then either.
The launch specification is the value of `NEMAR_LAUNCH_SPEC`: its JSON text in base64url, up to 87,382 characters ([launcher.md](launcher.md)).
Tapis writes it into launch files a shell reads, and that alphabet is one a shell cannot misread ([unverified.md](unverified.md)).
Dry runs are safe.

Abbreviations used here: application programming interface (API), JavaScript Object Notation (JSON), Secure Shell (SSH), Secure Hash Algorithm 256 (SHA-256), Singularity Image Format (SIF), continuous integration (CI), Message Passing Interface (MPI), Simple Storage Service (S3).

## What is here

| Path | What |
|---|---|
| `deploy/tapis/apps/nemar-launch.json` | the launcher application: ZIP runtime, `BATCH` jobs |
| `deploy/tapis/apps/nemar-observer.json` | the queue observer application: ZIP runtime, `FORK` jobs |
| `deploy/tapis/systems/exec.json.tmpl` | the execution system template: SSH, Slurm, nine logical queues |
| `deploy/tapis/example.env` | an example value for every placeholder; CI renders every definition with it |
| `deploy/tapis/openapi/` | Tapis's own Applications and Systems specifications, vendored byte for byte (`SOURCE` says from where; `LICENSE-tapis` is their licence) |
| `deploy/tapis/schemas/` | the JSON Schemas derived from those specifications |
| `deploy/tapis/released-versions.json` | the ledger of released application versions and their zip digests, empty until the first publication |
| `scripts/derive_tapis_schemas.py` | derives the schemas; `--check` fails on any difference |
| `scripts/register.py` | renders the definitions and registers what is absent; a dry run unless told otherwise |
| `scripts/tapis_policy.py` | the invariants every definition must keep, one function shared by `register.py` and the tests |
| `scripts/build_observer_zip.py` | builds the observer zip, byte for byte the same every time |
| `observer/` | `observe.py`, the observer program, and `tapisjob_app.sh`, the entry Tapis runs |

## One tenant, one owner, one account

There is a single NEMAR Tapis tenant, and NEMAR owns every job in it.
No person has a Tapis user: people reach compute through NEMAR's API, and NEMAR submits on their behalf.
Every job on the execution system runs as one static host account, the community account, which is what `effectiveUserId` fixes.

So no end user needs, or may be given, Tapis access of any kind.
Do not share the system or either application with anyone but NEMAR's own service identity, and do not grant anyone permissions on them.
`scripts/register.py` never calls the sharing or permission routes, and a test pins that.
With `rootDir` `/`, any Tapis Files permission on `nemar-exec` reaches the community account's whole filesystem view, not only the scratch root; that is why the system is never shared with anyone but NEMAR's own service identity.

## What the operator supplies

Every operator-specific value is a placeholder, written `${NAME}` in a definition.
Values come from the environment or from a file passed as `--vars FILE` (`NAME=value` lines, raw, no quoting, no newline in a value; the file wins over the environment).
An unresolved placeholder is an error, and so is a value of the wrong shape.
`deploy/tapis/example.env` has one example value for each; copy it outside the repository and fill in the real ones.

| Placeholder | Used in | What it is |
|---|---|---|
| `EXEC_HOST` | system | the host Tapis connects to over SSH, with no scheme and no path |
| `COMMUNITY_ACCOUNT` | system | the one host account every job runs as |
| `AUTHN_METHOD` | system | how Tapis authenticates to the host: `PKI_KEYS`, `TMS_KEYS`, `CERT` or `PASSWORD` |
| `EXEC_ROOT_DIR` | system | a directory only the community account can read (mode 0700) on the cluster's scratch filesystem, never a home directory: Tapis's job directories are created under it |
| `SIF_ROOT` | launcher | the directory holding the image files, each named `<64 hex digits of the image digest>.sif` ([images.md](images.md)) |
| `LOCAL_DATASETS_ROOT` | launcher | the root of NEMAR's own copy of datasets on the node, `<root>/<dataset id>/<version>/`; a directory that does not exist means no local copy, and the launcher downloads |
| `NODE_LOCAL_TMPDIR` | launcher | a node-local directory for scratch; the launcher makes its own private directory inside it |
| `SLURM_ACCOUNT_CPU`, `SLURM_ACCOUNT_GPU` | system, observer | the scheduler accounts charged for the CPU partitions and for the GPU partitions (the same name twice if one account holds both) |

Credentials are not placeholders.
A placeholder named like a credential (it holds `TOKEN`, `SECRET`, `PASSWORD`, `CREDENTIAL`, `PRIVATE` or `KEY`) is refused, so a definition can never take one.

## Before registering

1. **Create the directories.**
   Create `EXEC_ROOT_DIR` on scratch with mode 0700, owned by the community account.
   The system's `jobWorkingDir` is `<root>/jobs`, so Tapis creates `<root>/jobs/exec/<job>`, `<root>/jobs/input/<job>` and `<root>/jobs/output/<job>`: the execution directory (where the zip is unpacked and where Tapis writes its launch files) is never the output directory (what is archived), and neither is in the home directory, whose quota these jobs would otherwise eat.
   The system's `rootDir` is `/`, on purpose: Tapis creates a job's directories at `rootDir` plus the path, but the variables it gives the job (`_tapisExecSystemOutputDir`) hold the rootDir-relative path (from source, to confirm on the tenant), and the launcher reads that variable as a host path, so the two agree only when `rootDir` is `/`.
   The root's mode 0700 is what keeps other accounts out; Tapis's `rootDir` is not used for that.
   Create `SIF_ROOT` and install the images into it; only the community account may write there, because the launcher trusts a file's name and does not hash it.
2. **Check the host.**
   The launcher and the observer need Python 3.9 or newer outside the container.
   Both applications declare `NEMAR_HOST_PYTHON` as `FIXED` with an empty value, which the entry scripts read as "search the host", and which makes Tapis refuse a job request that sets another value (from source, to confirm on the tenant).
   If the host's `python3` is older, register a new version of both applications that gives it the path of a newer interpreter.
3. **Publish the zips (owner items).**
   Both definitions name a GitHub release asset: `nemar-launch-<version>.zip` under the tag `nemar-launch-v<version>`, and `nemar-observer-<version>.zip` under `nemar-observer-v<version>`, in this repository.
   Build them with `scripts/build_launcher_zip.py` and `scripts/build_observer_zip.py`; the builds are deterministic, and the SHA-256 recorded in each definition's `notes` (`launcher_sha256`, `observer_sha256`) is the digest of that exact file.
   CI rebuilds both and fails if a recorded digest is wrong.
   Tapis fetches and unzips `containerImage` with no digest check of its own (from source, to confirm), and a release asset is mutable while immutable releases are off, so the digest in `notes` is only a record.
   What this repository does about it: `register.py --apply` downloads the file at `containerImage` and refuses to register unless its SHA-256 is the recorded one, and `deploy/tapis/released-versions.json` is a ledger of released versions and their digests (below).
   What is the owner's, and is not done by this repository:
   1. Enable immutable releases on the repository first.
   2. Protect the tags with rulesets for `nemar-launch-v*` and `nemar-observer-v*`.
   3. Publish only from a tag-triggered workflow, in an environment that needs a reviewer: it builds with `--check`, compares the digest with the one committed in `notes`, uploads without overwriting together with a `.sha256` file and a build-provenance attestation, and nobody uploads by hand.
   4. When a version is published, add one row to the ledger, `{"nemar-launch": {"<version>": "<sha256>"}}` under `released`.
      A row is never changed or removed: a test fails when a definition records another digest for a released version, and `register.py` refuses to register one.
   The publishing workflow is a follow-up the owner decides.
   The stronger alternative needs no download at job time: the operator installs the zip on the host and the definition names its absolute path as `containerImage`, so what runs is what the operator put there (it needs a change to the policy and to the download check in `register.py`, which assume a URL).
4. **Register the credential for the system, separately.**
   The execution system needs a credential (an SSH key, a Trust Manager setup or whatever the host's policy allows) that Tapis uses to reach the host as the community account.
   It is registered by the operator, through Tapis's own credential route and the operator's own tooling.
   This repository has no file, template, field or script for it, and `register.py` sends none: the system template has no `authnCredential`, and a test fails if one appears.

## Registering

```bash
export TAPIS_BASE_URL=<tenant-base-url>      # https, from the environment only
export TAPIS_TOKEN=<a token allowed to create systems and applications>  # from the environment only; never printed

uv run python scripts/register.py --vars /path/to/values.env system deploy/tapis/systems/exec.json.tmpl
uv run python scripts/register.py --vars /path/to/values.env app deploy/tapis/apps/nemar-launch.json deploy/tapis/apps/nemar-observer.json
# read what it would send, then the same commands with --apply
```

A dry run (the default) renders each definition, checks it against the derived schema and against `scripts/tapis_policy.py` (the rules below, the same function the tests run), and prints the method, the path and the hash of the body it would send.
It sends nothing, not even a read, needs neither variable, and accepts the example values.
A definition that is weaker than the rules is refused with exit status 2, so a stale or locally edited checkout cannot register less than CI checked.

`--apply` does this, in order:

1. It refuses the repository's example values (`example.org`, `/path/to/`, `example-*`), exit status 2.
2. It downloads the file each application names as `containerImage` and refuses, exit status 1 and nothing registered, unless its SHA-256 is the one in the application's `notes`.
3. For each definition it reads what is registered.
   If nothing is, it creates it.
   If something is, it changes nothing and compares two things: every field the rendered definition sets must be as stored (the fields Tapis adds are ignored), and the stored definition must not hold, in a field the rendered one leaves out, something the rules forbid (an archive system or directory, archive includes, launch files re-enabled, file inputs, a command prefix, MPI, application or container arguments, job variables on the system).
   It exits with status 1 naming the paths that differ, never their values, and reports success only if both hold.
   A second run therefore does nothing.
   What the comparison does not see is a field Tapis adds that the rules do not forbid, and a list is compared position by position, so a list Tapis reorders is reported as a difference (noise that fails closed).
   The system has no version, so a changed template can never land: to change it, reconcile it by hand.

An existing version is left exactly as it is: a registered application version is never modified, and both applications are created `locked`, so Tapis refuses to modify one either (from source, to confirm on the tenant).
To change an application, publish a new version, which follows the launcher's or the observer's version (versions are the release process's, never edited by hand).
The owner can unlock a version with Tapis's own route to correct a mistake before first use (this script never calls it); the default sizes of the launch application, 2048 MB and 30 minutes, are changed the same way or by a new version.
A 409 on the create means the definition appeared after the read; that is reported as an error, because the run did not look at what is there.
The system is registered before the applications, because they name it.
`--ledger FILE` names another ledger of released versions (the default is `deploy/tapis/released-versions.json`).

The token is in `X-Tapis-Token` only, and is in no output: it is redacted from the whole of any message a service returns, before the message is cut, along with any 16-character slice of it.
No redirect from the tenant is followed (the zip download follows at most five, never from https to http, and carries no token).
Nothing about the base address is printed either, because it names the tenant.

## Writing a definition

Tapis's own macros, `${JobWorkingDir}` and `${JobUUID}`, share the placeholder syntax.
A definition writes them with a doubled dollar sign, `$${JobUUID}`, and they come out as `${JobUUID}`.
A macro written without the doubling is an unresolved placeholder and an error.

The render works on the parsed JSON, never on its text, so a value can fill a placeholder and can never change the structure of the document.
After rendering, the document must validate against `deploy/tapis/schemas/`, which is Tapis's own specification made strict: every object that declares properties refuses any other key, so a misspelled key fails here and not at the tenant.
The one object left open is `notes`, which Tapis defines as free-form metadata.

To move to newer Tapis specifications, copy the two files from the new commit, update `deploy/tapis/openapi/SOURCE` with the new commits and SHA-256 sums, run `uv run python scripts/derive_tapis_schemas.py`, and commit the regenerated schemas with them.
The derivation refuses a keyword it has not been taught, so a newer specification cannot weaken a schema unnoticed.

## The rules the definitions keep

- **Launch files are not archived: the client is the control and the application is the fallback.**
  Tapis writes the job's launch files, `tapisjob.env` and `tapisjob.sh`, and archives them with the output unless told not to; `tapisjob.env` holds the launch specification, which holds the job's upload token (the observer's token too); base64url is an encoding, not a protection, so the file is as sensitive as the token.
  The Tapis field is `jobAttributes.parameterSet.archiveFilter.includeLaunchFiles`.
  From the Tapis source (to confirm on the tenant): a job request's own value wins whenever it is set, and the application's value is used only when the request leaves it out, with Tapis's default being `true`.
  NEMAR's Tapis client sets it to `false` on every job it submits, and both applications set it to `false` too, so a request that omits it is still covered.
  The applications also list both files in `excludes`, but from source those filters never touch the launch files (they are copied by name from the execution directory, and with the archive directory equal to the output directory the filters are skipped): the list is a record, not a control.
  `tests/deploy/test_tapis_client_agreement.py` pins that the client sets the field, against the client's own source.
  After registering, read the application back and look at that field; after the first job, list its archive and look for the two files.
- **The output directory is per job and is not the execution directory.**
  Both are under the job working directory and keyed by `${JobUUID}`, and neither is under a home directory.
  `scripts/tapis_policy.py` computes the directory the way Tapis does and refuses a system whose `rootDir` is not `/` or whose working directory is not under the operator's scratch root.
- **A variable the definition fixes is `FIXED`, and that is all `FIXED` does.**
  `NEMAR_SIF_ROOT`, `NEMAR_LOCAL_DATASETS_ROOT`, `TMPDIR` and `NEMAR_HOST_PYTHON` (empty) are fixed in the launcher application, and `NEMAR_SLURM_ACCOUNT` and `NEMAR_HOST_PYTHON` in the observer's.
  From source (to confirm): Tapis lets a job request add any variable the application does not declare, reserving only names that start with `_tapis`, and `FIXED` blocks only names the application declares.
  A request could therefore add `SLURM_TMPDIR` (which the launcher prefers to `TMPDIR`), `PATH` or `LD_PRELOAD`.
  What stops it is NEMAR's client, whose request schema declares exactly one variable, `NEMAR_LAUNCH_SPEC`, in a closed one-element array, pinned by the agreement test.
  Declaring `NEMAR_HOST_PYTHON` as `FIXED` with an empty value is the one guard the definitions can add: Tapis accepts the empty value and refuses a request that sets a different one (from source, to confirm on the tenant).
  The launch specification, the observer's URL and its token are `REQUIRED`: the job request supplies them.
  The scheduler's `CUDA_VISIBLE_DEVICES` is not defined at all, because a value in a definition would hide the one the scheduler sets for each job; the launcher passes the scheduler's value into the container for a GPU job when it is plain.
- **No archive system, no storage credential.**
  There are no archive system fields in either application and no S3 system anywhere: results reach NEMAR through the launcher's own upload, so Tapis archives only to its default place on the execution system, with the launch files left out.
- **Nothing runs around the launcher.**
  No command prefix, no MPI, no file inputs (`strictFileInputs` is on), no container arguments.

## The observer

`nemar-observer` is a `FORK` application that NEMAR submits every 15 minutes in `quick` mode and once a day in `daily` mode.
It runs `squeue`, `sinfo` and `expanse-client` on the execution system's login node (and `sacct` in `daily` mode), summarises them, and posts one `nemar.observation.v1` document to NEMAR with a token valid for that one run.
The program's own header (`observer/observe.py`) documents the formats it reads, its exit statuses and what it never does, and it takes its settings from the variables below.
Its entry script writes the program's exit status to `tapisjob.exitcode` in the job's output directory: for a `FORK` job Tapis reads that file and counts a missing one as success (from source, to confirm), so without it a failed post would be reported as finished.

| Variable | Mode in the definition | Meaning |
|---|---|---|
| `NEMAR_OBSERVER_URL` | `REQUIRED` | the NEMAR route to post to (https) |
| `NEMAR_OBSERVER_TOKEN` | `REQUIRED` | the bearer token, one run only |
| `NEMAR_OBSERVE_MODE` | `INCLUDE_BY_DEFAULT`, `quick` | `quick` or `daily` |
| `NEMAR_OBSERVE_JOBIDS` | `INCLUDE_ON_DEMAND` | Slurm job ids to ask expected start times for, at most 500 |
| `NEMAR_OBSERVE_DAY` | `INCLUDE_ON_DEMAND` | the day of the accounting export, default yesterday in UTC |
| `NEMAR_SLURM_ACCOUNT` | `FIXED` | the accounts the export is for, from the two account placeholders |

What it promises: it never invents (a command that fails, is missing or times out is reported as that, and what it would have said is `null`, never zero); it never prints the token, never gives it to a child process and never follows a redirect; it posts at most 1 MiB, cutting the daily accounting rows from the end and saying so; and it tries three times, only for a failure that may clear.
The accounting export carries a job's id, partition, state, elapsed time, allocated resources and times, and no user names.

The NEMAR route it posts to, `POST /compute/observer`, exists in nemar-cli's code (built in the gateway epic) and takes a token an administrator mints for one run.
If the site does not allow a `FORK` application to run these commands on a login node, the observer cannot run as designed; that is question 6 of the design page, and an escalation, not something to work around.

## Validating `nemar-ica` on a graphics processing unit by hand

Abbreviations used here: central processing unit (CPU), graphics processing unit (GPU), Compute Unified Device Architecture (CUDA), adaptive mixture independent component analysis (AMICA).
pAMICA is the Python implementation of AMICA and ICLabel is EEGLAB's classifier of independent components (names, not abbreviations).

No GPU host has run the recipe in this repository's tests, so the first GPU run is a manual step.
It needs a machine whose container runtime can give a container an NVIDIA GPU, the CUDA flavor of the image by digest ([images.md](images.md)), and a public dataset directory (never a live dataset, never one that is not public).
Nothing below names a host, an account or a path: write them as placeholders wherever the readings are reported.

1. Run the recipe on the CPU first, as the baseline, with the CUDA flavor so that the two runs differ in nothing but the device:

   ```bash
   <container runtime> run --rm --gpus all --volume <dataset>:/dataset:ro --volume <out>:/out \
     ghcr.io/nemarorg/nemar-python@<image digest> \
     nemar-recipe run nemar-ica --dataset-dir /dataset --out /out/cpu/product \
     --dataset-id <id> --dataset-version <tag> --ica-device cpu
   ```

2. Run it again on the GPU (`--ica-device cuda`, into `/out/gpu/product`).
   With `--ica-device auto` the recipe takes the GPU when torch sees one and nothing in `NEMAR_DEVICE` says otherwise; `--ica-device cuda` refuses with exit 8 (`engine_unavailable: no_gpu`) when the container sees none, and that refusal is the first thing to check if the run does not start.
3. Read each recording's `_ica.json` (the same block is `extensions.nemar.ica` of its record): the GPU run must say `device` `cuda`, the GPU's name, `torch_cuda` `12.9`, `bit_reproducible` null and `fallback` false; the CPU run `device` `cpu`, `bit_reproducible` true and `fallback` false.
   Both records must carry the same engine stamp (`extensions.nemar.engine`): the device is never in it.
4. Compare the two decompositions through `_unmixing.tsv`: the Hungarian-matched absolute correlations of the rows (`scipy.optimize.linear_sum_assignment` on the absolute correlation matrix) and the Amari distance of `unmixing_gpu @ pinv(unmixing_cpu)`, as `tests/recipe_support.py` computes them (`e1_statistics`).
   Report the minimum and the median; a GPU float64 fit and a CPU one are not bit-identical, and the record says so by stating no bit reproducibility for the GPU.
5. Repeat the GPU run once more and compare the two GPU weight files byte for byte: equal files are a reading to report (pAMICA's statement for CUDA float64 is unmeasured), and unequal files are one too.
6. Run once with a runner's decision: `--env NEMAR_DEVICE=cpu --env NEMAR_DEVICE_REASON=gpu_busy` with the default device must run on the CPU and say `gpu_busy` and `fallback` true; `NEMAR_DEVICE=cuda --env NEMAR_DEVICE_REASON=gpu_idle` must run on the GPU and say `gpu_idle`.
7. Report: the image digest, the GPU model and driver version, torch's version, the wall time and the peak GPU memory of each run, the readings of steps 3 to 5, and anything unexpected, with every host, account and path replaced by a placeholder.
8. Measure the fit's time and memory on a long, high-channel recording: `scripts/measure_ica_time.py` fits the recipe's own call on a synthetic input of a given size (128 channels, so rank 64, and 60 minutes at 250 Hz by default), and prints the wall time, the peak resident memory and, on CUDA, torch's peak GPU memory and how many such fits one GPU holds by memory.
   Run it with `--device cuda --max-iter 4000` for the job's whole fit, and with `--max-iter 100` on each device for the median time of an iteration before and after the Newton start and the projection to 4000 iterations; read each job's own CUDA context from `nvidia-smi` while a fit runs and pass it as `--context-mib`.
   Report the numbers against the job's time limit (720 minutes for `nemar-ica`, which covers every recording of the job).

The fit runs on one thread by default, and stays so: one thread is what makes a CPU fit bit-reproducible (`bit_reproducible` true), and the GPU is the main path.
`--ica-threads N` is an option for a CPU run where time matters more than that: it sets the threads of the whole run and is recorded in the job's runner file, never in a record ([recipes.md](recipes.md#runner-facts)), and above one thread the record states no bit reproducibility (`bit_reproducible` null).
Measured on a development machine with `scripts/measure_ica_time.py` (128 channels, 10 minutes at 250 Hz, rank 64, the median iteration after the Newton start): 1.51 s an iteration on one thread and 0.68 s on four, 2.2 times faster, so a 4000-iteration fit takes about 45 minutes instead of 101.
The registry passes no `--ica-threads`, so a job runs the default.

## Housekeeping

Tapis does not remove a job's execution, input or output directory, so they accumulate under `EXEC_ROOT_DIR`, and the observer adds one every 15 minutes.
The launcher already uploads what matters, so the archive is for diagnosis only: purge old job directories on a schedule the site's scratch policy allows.
Every launcher job's specification, and with it the job's upload token, stays in `exec/<job>/tapisjob.env` until then, valid for the job's run (up to 7 days on the preemptible partitions), and so does an observer job's per-run token; the root is mode 0700.
Deleting `./tapisjob.env` from the entry scripts once the job has started is an owner decision, pending a check on the tenant that nothing else reads the file; it is not implemented here.

## What is unverified

None of this has run against a real tenant or a real node.
[unverified.md](unverified.md) lists what the definitions assume, in the order it would bite, and which of those are questions for the site operator.
If an operator's test contradicts the Tapis documentation, stop and tell the repository owner.
