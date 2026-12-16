# Releases and versions

nemar-process versions itself the way nemar-cli does: the continuous integration (CI) system owns every version and every release tag, and people never edit a version.
This page says what each workflow does, what a person may do, and how to recover when a workflow stops half way.
The workflows are in [`.github/workflows/`](../.github/workflows/), the script they share is [`scripts/bump_version.py`](../scripts/bump_version.py), and both are tested in [`tests/release/`](../tests/release/).

## The model

- `dev` always carries `X.Y.Z-devN`.
  Every push by a person to `dev` makes CI add one commit that raises `N` by one.
- A release is a pull request from `dev` into `main`, merged with a **merge commit**.
  A squash leaves `dev` and `main` with unrelated histories, so the sync below conflicts everywhere; a rebase makes the bot's own dev bump the head of `main`, so nothing is released (`auto-tag.yml` then fails loudly in its `bot-head` job instead of staying green).
  The `main` rules must therefore allow merge commits only.
- The merge makes CI strip the suffix as the release bot, tag `vX.Y.Z`, and create its GitHub release.
  The bot then pushes `image-nemar-python-vX.Y.Z` on the same commit to start image publication.
  The `vX.Y.Z` tag starts the sync of `main` back into `dev`, which then moves to the next patch at `-dev1`.
- A pull request never changes the version.
  `bump-validator` fails one that does, except the release pull request itself, and it runs the base branch's copy of the checker, so a pull request cannot weaken its own check.

The version lives in two places and nowhere else: `[project].version` in `pyproject.toml` and the `version` of the root `nemar-process` entry in `uv.lock`.
The script edits both lines in place, so a bump is offline and exact, and `uv lock --check` stays green.

The bump never touches the launcher's `__version__`, the runner's version, `RECIPE_VERSION`, `COMMON_VERSION` or any pin.
Each of those is its own artifact with its own release or stamp: the launcher ships as a zip whose digest is recorded in `deploy/tapis/apps/nemar-launch.json` and released as `nemar-launch-v*`, the runtime image as `image-nemar-python-v*`, and the runner (with the launcher it runs and its service files) as a signed bundle released as `nemar-runner-v*`.
Bumping the launcher's version from here would change the zip and break its recorded digest.

## Who does what

| Event | Workflow | What happens |
|---|---|---|
| A person pushes to `dev` | `auto-bump-dev.yml` | The bot bumps the pushed commit (`chore: bump version to X.Y.Z-dev(N+1)`) and pushes it. It does nothing when the head commit is the bot's, starts with `chore: bump version to`, or contains `[skip-bump]`, or when `vX.Y.Z` already exists (the release happened and `dev` is waiting for the sync, where a bump would only cause a conflict). |
| A merge to `main` changes `pyproject.toml` | `auto-tag.yml` | The bot strips `-devN`, pushes to `main`, tags `vX.Y.Z` (annotated), and creates the source release with generated notes and no assets. Then it pushes the annotated `image-nemar-python-vX.Y.Z` tag on the commit named by `vX.Y.Z`. A version that already has no suffix is tagged as it is. The `tag` job is skipped when the head commit is the bot's. The `bot-head` job then fails if that commit leaves `main` at a `-devN` version. |
| A tag `vX.Y.Z` is pushed | `sync-dev.yml` | The bot checks that the tag is on `main` and names its commit's version, merges `main` into `dev` (`chore: sync dev with main after vX.Y.Z`; a conflict that is only the version lines is resolved to `main`'s side, any other is left to a person), then moves `dev` to `X.Y.(Z+1)-dev1` unless it is already past `X.Y.Z`. With no `dev` branch it logs a notice and stops. |
| A tag `image-nemar-python-vX.Y.Z` is pushed | `image-nemar-python.yml` | One run publishes, signs and verifies both image and SIF flavors, then attaches both digest records to the GitHub release of the image tag. |
| Any pull request (opened, updated, reopened, edited or retargeted) | `bump-validator.yml` | A release pull request (`dev` of this repository into `main`) must carry `X.Y.Z-devN` with `X.Y.Z` above the newest `vX.Y.Z` tag. Every other pull request must leave both version lines as they were where the branch left its base. |
| A tag `nemar-runner-vX.Y.Z` is pushed | `runner-release.yml` | Three jobs. `build` refuses a commit that is not reachable from `main` and a tag whose `X.Y.Z` is not `nemar_runner.__version__` at that commit, checks that two builds are byte-identical, builds `nemar-runner-X.Y.Z.tar.gz`. `sign` (the only job with `id-token: write`, running no script of the repository) signs it with cosign keyless and verifies its own signature. `release` (the only job with `contents: write`) attaches the file and its `.sigstore.json` to the release of the tag, as a release that is not the repository's latest, and fails rather than replace a file that is already there. |
| A pull request into `main` | `release-gate.yml` | `uv lock --check`, `actionlint` on every workflow, the `tests/release` suite, the test suite except `runner_stack` using `ci.yml`'s markers (everything but `tests/images`, then `tests/images`, then the unsharded recipes and the launch end to end in the `runtime` environment) with the Apptainer and runtime tests required, and the Docker end to end in a step of its own with `NEMAR_REQUIRE_DOCKER`, so it fails instead of skipping (`ci.yml`'s docker job is not a required check). The `runner_stack` test needs a nemar-cli checkout, bun and the tiny-recipe image, and is covered by `ci.yml`'s required `launcher (python 3.12)` leg, not by the gate. |
| A push to `main` or `dev`, or any pull request | `ci.yml` | The `changes` job selects checks by their inputs. Launcher changes run both Python legs and the Docker and Podman end-to-end jobs. Recipe changes run four duration-balanced shards and the stand-in end-to-end job. The required `recipes` check verifies those results and 85% combined coverage. The required `static` check runs the image lock and workflow tests for image or workflow changes and runs the derived schemas, zip checks, Tapis and observer tests for deploy changes. When both groups run, the deploy checks still run after an image-check failure. A newer head cancels an older pull request run. |
| A push to any branch, or any pull request | `lint.yml` | `lint`, one job: ruff, ruff format, ty, ty on the Python 3.9 floor, and then actionlint over every workflow. A push gives a feature branch its checks before it has a pull request. A pull request, from this repository or from a fork and into any branch, runs it again, so a fork's pull request has it without a maintainer pushing its head commit anywhere; a pull request from this repository shows the check from two real runs, the push run of its head commit and its own, about 20 seconds each. A fork's run gets the read-only token GitHub gives a fork's pull request, and no secrets, which is all this job needs. Whether a fork's workflow run waits for a maintainer's approval is a repository setting (Actions settings), not a workflow matter. The workflow has no job `if`, because a skipped run of a required name counts as passing; the two actionlint steps have `if: ${{ !cancelled() }}`, so a failed ruff or ty step does not hide a workflow error. The tool pins of `lint.yml` are those of `ci.yml`, and a test compares them. |
| A pull request that touches a pin or a copied contract, a push to `dev`, or a manual dispatch | `nemar-cli-drift.yml` | Three advisory jobs that say, without failing, when nemar-cli has moved past a pinned commit or a copied contract. No schedule: a scheduled run is the default branch's copy, which has none of this until a release. |

Regenerate `tests/recipes/durations.json` from the repository root with coverage enabled:

```bash
uv run --frozen --group runtime --extra cpu pytest tests/recipes --cov=recipes --cov-report= --store-durations --durations-path tests/recipes/durations.json
```

Sharding assigns tests missing from the file the mean recorded duration and ignores node IDs for removed tests.
The workflow deliberately has no refresh job.

For docs-only changes, `ci.yml` reports its required checks and `static` runs hygiene and documentation tests.
Changes to the recipe documentation inputs also run the measured documentation checks with the recipe runtime.
`lint` still runs, and pull requests into `main` still run the separate release gate.
Workflow edits enable every CI group, including the CI routing and release bot tests in `static`.
A failed classifier fails the required `launcher`, `static` and `recipes` checks.
A failed shard also fails the required `recipes` check.

The bot's bump, sync and strip commits carry no `[skip ci]` marker.
A release PR opened on a bot commit still gets its required checks, and the strip commit's tag push starts `sync-dev.yml`.
The author checks stop the bump and tag jobs from repeating on the bot's pushes.
Version-only changes skip the expensive CI groups and both image builds.

## Tags

Release tags are exactly `vX.Y.Z`.
They are disjoint from the image's tags (`image-nemar-python-v*`), the launcher's (`nemar-launch-v*`) and the runner's (`nemar-runner-vX.Y.Z`): the sync workflow's trigger does not match those, and `tests/release/test_workflows.py` pins that no trigger in the repository matches another artifact's tag.
Every source release starts image publication with the image tag.
The image workflow publishes, signs and verifies both CPU and CUDA images and their SIF artifacts, then attaches `nemar-python-X.Y.Z-cpu-digests.json` and `nemar-python-X.Y.Z-cuda-digests.json` to the release of `image-nemar-python-vX.Y.Z`.
A manual dispatch can publish only the source release at the head of `main`, provided its registry tags are still available.
The dispatch stores digest records as workflow run artifacts.
Image 0.1.12 was published by dispatch, so its digest records are available from the run and there is no `image-nemar-python-v0.1.12` release.
The digests are recorded in nemar-cli's fixtures and [nemar-cli #3146](https://github.com/nemarOrg/nemar-cli/issues/3146).
A push to `dev` with image inputs builds and smoke-tests CPU, and adds CUDA when its build inputs change.
A version-only bump or an unrelated change builds neither.
Several self-hosted runners on one machine can share the image workflow's runner label and Docker daemon.
Each runner has a separate workspace and temporary directory, and each test leg uses a distinct local image tag.
See [Where the jobs run](images.md#where-the-jobs-run).

The runner's tag is the exception to "versions are the bot's": its `X.Y.Z` is the runner's own version in `runner/nemar_runner/__init__.py`, which a person changes in a pull request (it is not the repository's version, and `bump-validator` does not look at it).
The bundle ships `runner/`, `launcher/` and `deploy/runner/`, so a change to any of them that reaches `main` raises `__version__` before the next runner tag.
To release the runner: merge the change that raises `__version__` into `main` through a release, then push `nemar-runner-vX.Y.Z` on that commit; `runner-release.yml` does the rest ([runner.md](runner.md#running-it-as-a-service) says what an installer then accepts).
A tag on a commit that is not on `main`, or whose version disagrees, fails in the first job of the workflow and signs nothing.
A pushed tag is never moved: to correct a release, raise the version and tag again.

## What a person does

- Feature work goes through pull requests into `dev` and never touches a version.
- To release, open a pull request from `dev` into `main` and merge it with a merge commit once `bump-validator`, `release-gate` and `ci` are green.
- To cut a new minor or major version, the `release-bot` team's member runs `uv run python scripts/bump_version.py minor` (or `major`) on a clean checkout of `dev` and pushes the commit directly, using the `release-bot` team's bypass.
  The commit starts with `chore: bump version to`, which `auto-bump-dev.yml` skips.
  This is the only manual bump; run it before the release pull request, never as part of it.
- To push to `dev` without a bump, put `[skip-bump]` in the head commit's message.
- A hotfix cannot be released through a pull request into `main`, and this is deliberate, a difference from nemar-cli: no pull request except `dev` into `main` may change the version, so a branch off `main` cannot carry the bump that releases it.
  Put the fix on `dev` and release `dev` (the normal path).
  When that cannot wait, merge the fix into `main` by pull request (it releases nothing, and reaches `dev` at the next sync), then the `release-bot` team's member runs `uv run python scripts/bump_version.py X.Y.Z` on `main` with the next patch version and pushes it directly with the `release-bot` team's bypass: `auto-tag.yml` tags a version without a suffix as it is.
  Merge `main` into `dev` afterwards if `dev` has not yet passed that version.

```bash
uv run python scripts/bump_version.py --show HEAD          # the version at a revision
uv run python scripts/bump_version.py dev7                 # 0.2.0-dev3 -> 0.2.0-dev7 (never backwards)
uv run python scripts/bump_version.py patch                # 0.2.0-dev3 -> 0.2.1-dev1 (also minor, major)
uv run python scripts/bump_version.py 0.2.0                # an exact version
```

The script refuses, with exit status 2 and nothing written, a dirty tree, a malformed target, a version that is not `X.Y.Z` or `X.Y.Z-devN`, going backwards, a `devN` on a version without a suffix, and two files that disagree.
Asking for the version already in place prints `already at <version>` and makes no commit.

## When a workflow stops half way

- **`auto-tag.yml` failed after the strip commit.** `main` now holds `X.Y.Z` without a suffix.
  Re-run the failed run: it finds the version unsuffixed and untagged, and tags it as it is.
- **`auto-tag.yml` failed after the source tag.** Re-run it to create the source release if it is missing and push the image tag if absent.
  An existing image tag on the release commit is left alone. If it points to a different commit, the job fails and reports both commits.
- **`auto-tag.yml` says the tag already exists.** A tag is never moved or reused by this workflow.
  Find out how `main` came to carry a `-devN` version below a released one before doing anything else.
- **`sync-dev.yml` reports a conflict.** A conflict in the version lines of `pyproject.toml` and `uv.lock` alone, which a push to `dev` after the release merge causes, is resolved by the job itself.
  What reaches a person is any other conflict: `scripts/sync_dev_merge.py` aborts the merge and names the paths.
  On a worktree of `dev`: merge `origin/main`, resolve the files, run `uv run python scripts/bump_version.py after:X.Y.Z`, and push `dev`.
  Pushing the merge as a person means `auto-bump-dev.yml` will add a bump after it, which is harmless.
- **A release that did not happen.** `auto-tag.yml` fails in its `bot-head` job, naming a `-devN` version on `main`: the release pull request was merged by rebase.
  Nothing was tagged.
  The `release-bot` team's member runs `uv run python scripts/bump_version.py X.Y.Z` on `main` (the version without its suffix) and pushes it directly with the `release-bot` team's bypass; the workflow then tags it as it is.
- **`auto-bump-dev.yml` warns that its push was rejected.** A person pushed first; that push started the workflow again.
- **A re-run of any of these** is safe: each step checks what already exists, and none moves or reuses a tag.

## What the repository owner sets

The workflows read one secret and need settings that only the owner can change; none is made from here.

**The bot jobs run repository code with the release token in their git configuration.**
`auto-bump-dev.yml`, `auto-tag.yml` and `sync-dev.yml` check out with `AUTO_TAG_PAT` and then run `scripts/bump_version.py` and `scripts/sync_dev_merge.py` from the checkout.
Whoever can change those files, or the workflows, on a branch the bot runs for can use the token.
So the protection below is load-bearing, not tidiness: branch protection on `dev` and `main` that nobody outside the `release-bot` team can bypass, code owner review on `.github/workflows/`, `scripts/bump_version.py` and `scripts/sync_dev_merge.py` (`.github/CODEOWNERS` names them), and the environment below.

- The secret `AUTO_TAG_PAT`: a token with contents write on this repository, held by the single member of the `release-bot` team.
  That team is the only bypass actor on the three rulesets (`release-dev`, `release-main` and `release-tags` for `v*`), so the token's pushes do not need a person's approval.
  The token must also be allowed to create `image-nemar-python-v*` tags so that the image workflow starts from the push.
  Its member is a person's account today; moving the token to a dedicated machine account is an owner item.
- An environment named `release` that **holds the secret** (not the repository), with deployment branches and tags limited to `main`, `dev` and `v*` tags.
  The three bot jobs declare `environment: release`; a repository secret would be readable by any workflow on any branch a writer pushes, and a pushed `v*` tag runs that tag's own copy of `sync-dev.yml`.
- `main`: a pull request required, with the checks `lint` (from `lint.yml`), `static`, `launcher (python 3.9)`, `launcher (python 3.12)`, `recipes` (from `ci.yml`), `bump-validator` and `release-gate` required; **merge commits only** (no squash, no rebase); code owner review required.
- `dev`: a pull request required, with the checks `lint` (from `lint.yml`), `static`, `launcher (python 3.9)`, `launcher (python 3.12)`, `recipes` (from `ci.yml`) and `bump-validator` required; the `release-bot` team may bypass for the bump commits. `docker backend (end to end)` runs but is not required; code owner review required.
- The four checks `recipes shard 1` through `recipes shard 4` and the check `recipes end to end` run as optional checks on both branches. The required `recipes` check depends on all five succeeding.
- A tag rule on `v*` that only the `release-bot` team may create, update or delete.
- A tag rule on `nemar-runner-v*` that only the owners may create, update or delete (not set yet; an owner item on nemarOrg/nemar-process#9), and code owner review on `scripts/build_runner_bundle.py`, `deploy/runner/` and `runner/nemar_runner/install.py`: a workstation trusts a bundle that this workflow signed for such a tag, so who can push the tag and who can change what it builds are who can change what runs on a workstation.
  Whether releases are immutable, and the tag rulesets that go with them, are part of the owner items recorded on nemarOrg/nemar-process#9.

Merging the pull request that introduced this automation does not tag anything, because it does not change `pyproject.toml`.
The first release from `dev` is the first one that carries a version of its own (`v0.1.1` when `dev` starts at `0.1.1-dev1`).
A push to `main` that edits `pyproject.toml` without changing the version, before then (merging an epic that adds a dependency, say), tags the version it finds, `v0.1.0`, as it is and creates its release.

Tapis application registration is a separate operator step ([operator.md](operator.md)).
