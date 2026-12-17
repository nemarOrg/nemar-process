"""The release workflows, read: triggers, tag namespaces, privileges, tokens, pins, guards.

test_workflow_runs.py runs the steps; these pin the properties no run can show, such as which
events start a workflow, which permission a job holds and which action a step trusts.
"""

from __future__ import annotations

import base64
import fnmatch
import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import docker_support
import pytest
import release_support
from nemar_runner import install
from release_support import (
    BOT_EMAIL,
    WORKFLOWS,
    evaluate,
    job_runs,
    load,
    render,
    run_steps,
    triggers,
)
from repo_paths import CI_WORKFLOW, IMAGE_WORKFLOW, ROOT
from test_workflow_runs import World

BOT_JOBS = {("auto-bump-dev.yml", "bump"), ("auto-tag.yml", "tag"), ("sync-dev.yml", "sync")}
NEW = (
    "auto-bump-dev.yml",
    "auto-tag.yml",
    "sync-dev.yml",
    "bump-validator.yml",
    "release-gate.yml",
)
EVERY = sorted(p.name for p in WORKFLOWS.glob("*.yml"))
SHA_PIN = re.compile(r"^\s*(?:-\s+)?uses:\s+([\w./-]+)@([0-9a-f]{40})\s+#\s+v\d")
SKIP_MARKERS = re.compile(r"skip[ -]ci|ci[ -]skip|no[ -]ci|skip[ -]actions|actions[ -]skip", re.I)
RUNNER_WORKFLOW = "runner-release.yml"
OTHER_ARTIFACT_TAGS = ("image-nemar-python-v1.2.3", "nemar-launch-v0.1.0", "nemar-runner-v0.1.0")
# the workflow that releases each artifact: the only one whose tag trigger may match its tags
TAG_OWNERS = {
    "image-nemar-python-v1.2.3": IMAGE_WORKFLOW.name,
    "nemar-launch-v0.1.0": None,
    "nemar-runner-v0.1.0": RUNNER_WORKFLOW,
}
RELEASE_STEP = "Create the GitHub release if it does not exist"
IMAGE_TAG_STEP = "Tag the image release"
LINT = "lint.yml"
DRIFT = "nemar-cli-drift.yml"
# The checks the rulesets `release-dev` and `release-main` require once the owner has added `static` and
# removed the three RETIRED_CHECKS (the rulesets read 2026-11-17, before that edit, listed the three and not
# `static`). A name that stops reporting leaves every pull request waiting for it, so each is reported by
# exactly one job.
REQUIRED_ON_DEV = (
    "lint",
    "static",
    "launcher (python 3.9)",
    "launcher (python 3.12)",
    "recipes",
    "bump-validator",
)
REQUIRED_ON_MAIN = (*REQUIRED_ON_DEV, "release-gate")
# The jobs `lint` and `static` absorbed: no job of any workflow may report one of these names again.
RETIRED_CHECKS = ("actionlint", "images", "deploy (tapis definitions and observer)")
# The step-level condition the two checks use to run a later group after an earlier one failed.
ALWAYS = "${{ !cancelled() }}"
LAUNCHER_CHANGED = "needs.changes.outputs.launcher == 'true'"
RECIPES_CHANGED = "needs.changes.outputs.recipes == 'true'"
IMAGES_OR_WORKFLOWS_CHANGED = (
    "needs.changes.outputs.images == 'true' || needs.changes.outputs.workflows == 'true'"
)
DEPLOY_CHANGED = "needs.changes.outputs.deploy == 'true'"
# The first step of the deploy group of `static`: the steps before it are the images group.
DEPLOY_GROUP_START = "Read the nemar-cli pin of the Tapis client"
BRANCHES_THAT_START_ONLY_LINT = ("feature/x", "feature/issue-7-epic-y", "fix/z", "probe/q")
GUARD = f"github.event.head_commit.author.email != '{BOT_EMAIL}'"


def text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def steps(name: str, job: str) -> list[dict]:
    return load(name)["jobs"][job]["steps"]


def step_named(name: str, job: str, step_name: str) -> dict:
    return next(s for s in steps(name, job) if s.get("name") == step_name)


def glob_to_regex(glob: str) -> re.Pattern[str]:
    """A GitHub Actions filter pattern as a regular expression that must match the whole name:
    `*` is any run without `/`, `**` any run, `?` and `+` apply to the character before them, and
    everything else is literal."""
    out: list[str] = []
    i = 0
    while i < len(glob):
        char = glob[i]
        if glob[i : i + 2] == "**":
            out.append(".*")
            i += 1
        elif char == "*":
            out.append("[^/]*")
        elif char in "?+":
            out.append(char)
        elif char == "[":
            end = glob.index("]", i)
            out.append(glob[i : end + 1])
            i = end
        else:
            out.append(re.escape(char))
        i += 1
    return re.compile("".join(out))


def tag_globs(name: str) -> list[str]:
    on = triggers(load(name))
    push = on.get("push") if isinstance(on, dict) else None
    return list((push or {}).get("tags", []))


def matches(glob: str, name: str) -> bool:
    return glob_to_regex(glob).fullmatch(name) is not None


def display_names(key: str, job: dict) -> list[str]:
    """The names the checks list shows for one job: its `name` or its key, once per leg of a one-axis
    matrix (a name with any other expression is returned as written)."""
    template = job.get("name", key)
    axes = set(re.findall(r"\$\{\{\s*matrix\.(\w+)\s*\}\}", template))
    matrix = job.get("strategy", {}).get("matrix", {})
    # an `exclude` or an `include` changes which legs exist: the legs are then not read from the axis
    if len(axes) != 1 or {"exclude", "include"} & set(matrix):
        return [template]
    if not isinstance(matrix.get(next(iter(axes)), None), list):
        return [template]
    (axis,) = axes
    return [
        re.sub(r"\$\{\{\s*matrix\." + axis + r"\s*\}\}", str(value), template)
        for value in matrix[axis]
    ]


def job_names(document: dict) -> list[str]:
    return [n for key, job in document["jobs"].items() for n in display_names(key, job)]


def contains_key(node, key: str) -> bool:
    if isinstance(node, dict):
        return key in node or any(contains_key(v, key) for v in node.values())
    if isinstance(node, list):
        return any(contains_key(v, key) for v in node)
    return False


def count_key(node, key: str) -> int:
    """How many times `key` is a mapping key anywhere in `node`."""
    if isinstance(node, dict):
        return sum((k == key) + count_key(v, key) for k, v in node.items())
    if isinstance(node, list):
        return sum(count_key(v, key) for v in node)
    return 0


def run_lines(job: dict) -> list[str]:
    """The command lines of every `run` of a job: stripped, with the blank and comment lines dropped."""
    lines = []
    for step in job["steps"]:
        for line in step.get("run", "").splitlines():
            if line.strip() and not line.strip().startswith("#"):
                lines.append(line.strip())
    return lines


# triggers and tag namespaces -------------------------------------------------------------------


def test_the_dev_workflow_starts_only_on_a_push_to_dev():
    assert triggers(load("auto-bump-dev.yml")) == {"push": {"branches": ["dev"]}}


def test_the_release_workflow_starts_only_on_a_push_to_main_that_changes_the_version_file():
    assert triggers(load("auto-tag.yml")) == {
        "push": {"branches": ["main"], "paths": ["pyproject.toml"]}
    }


def test_the_sync_workflow_starts_only_on_a_release_tag():
    assert triggers(load("sync-dev.yml")) == {"push": {"tags": ["v[0-9]+.[0-9]+.[0-9]+"]}}


def test_the_validator_starts_on_every_pull_request_and_the_gate_on_those_into_main():
    # `edited` is what re-evaluates a pull request whose base was changed
    types = ["opened", "synchronize", "reopened", "edited"]
    assert triggers(load("bump-validator.yml")) == {"pull_request": {"types": types}}
    assert triggers(load("release-gate.yml")) == {
        "pull_request": {"branches": ["main"], "types": types}
    }


def test_ci_runs_on_pushes_to_main_and_dev_and_on_every_pull_request():
    on = triggers(load("ci.yml"))
    assert on["push"]["branches"] == ["main", "dev"]
    # bare: a path or branch filter on a workflow with required checks leaves them waiting forever
    assert "pull_request" in on
    assert on["pull_request"] is None
    assert not {"paths", "paths-ignore"} & set(on["push"])
    assert set(on) == {"push", "pull_request"}


def test_no_new_workflow_runs_with_the_authority_of_the_base_branch_or_of_another_workflow():
    for name in NEW:
        on = triggers(load(name))
        assert not {"pull_request_target", "workflow_run", "workflow_dispatch"} & set(on), name


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("v0.1.1", True),
        ("v10.20.30", True),
        ("v1.2", False),
        ("v1.2.3.x", False),
        ("v1.2.3-rc1", False),
        ("v1.2.3-dev4", False),
        ("1.2.3", False),
        ("xv1.2.3", False),
        ("image-nemar-python-v1.2.3", False),
        ("nemar-launch-v0.1.0", False),
    ],
)
def test_the_release_tag_glob_matches_release_tags_and_nothing_else(name, expected):
    (glob,) = tag_globs("sync-dev.yml")
    assert matches(glob, name) is expected


def test_the_glob_reader_agrees_with_the_image_workflows_own_glob():
    # a check on the reader itself: the image tag glob matches its tags and not ours
    assert matches("image-nemar-python-v*", "image-nemar-python-v1.2.3")
    assert not matches("image-nemar-python-v*", "v1.2.3")
    assert not matches("image-nemar-python-v*", "nemar-launch-v0.1.0")


@pytest.mark.parametrize("name", EVERY)
def test_no_workflow_starts_on_the_tags_of_an_artifact_it_does_not_release(name):
    for glob in tag_globs(name):
        for tag in OTHER_ARTIFACT_TAGS:
            if TAG_OWNERS[tag] != name:
                assert not matches(glob, tag), (name, glob, tag)


@pytest.mark.parametrize("name", EVERY)
def test_no_workflow_starts_on_every_tag(name):
    on = triggers(load(name))
    push = on.get("push") if isinstance(on, dict) else None
    if isinstance(push, dict) or push is None:
        return
    pytest.fail(f"{name}: a bare `push:` starts on every branch and tag")


def test_the_image_workflows_tag_trigger_is_unchanged():
    on = triggers(load(IMAGE_WORKFLOW.name))
    assert on["push"]["tags"] == ["image-nemar-python-v*"]
    assert on["push"]["branches"] == ["dev"]
    for tag in ("v1.2.3", "nemar-launch-v0.1.0"):
        assert not matches("image-nemar-python-v*", tag)


def test_the_image_workflow_attaches_digest_records_only_on_tags_after_signing():
    release = load(IMAGE_WORKFLOW.name)["jobs"]["release"]
    assert release["if"] == "startsWith(github.ref, 'refs/tags/')"
    assert release["needs"] == ["publish", "sign"]


@pytest.mark.parametrize("job", ["publish", "sign"])
def test_the_image_and_sif_upload_jobs_have_a_180_minute_timeout(job):
    assert load(IMAGE_WORKFLOW.name)["jobs"][job]["timeout-minutes"] == 180


# `runs-on` of the image legs: a condition, then the self-hosted label, else the hosted image.
SELF_HOSTED_RUNS_ON = re.compile(
    r"\$\{\{ (?P<condition>.+) && fromJSON\('\[\"self-hosted\",\"nemar-process-gpu\"\]'\) "
    r"\|\| 'ubuntu-24\.04' \}\}"
)


def test_a_push_to_dev_runs_the_image_test_on_the_self_hosted_runner_and_publishes_nothing():
    document = load(IMAGE_WORKFLOW.name)
    dev = {
        "github.event_name": "push",
        "github.ref": "refs/heads/dev",
        "needs.image-inputs.result": "success",
        "needs.image-inputs.outputs.cpu": "true",
    }
    pull = {"github.event_name": "pull_request", "github.ref": "refs/pull/7/merge"}
    # `test` runs for a dev push, on the self-hosted label; a pull request keeps the hosted runner
    assert job_runs(document, "test", dev)
    found = SELF_HOSTED_RUNS_ON.fullmatch(document["jobs"]["test"]["runs-on"])
    assert found is not None, document["jobs"]["test"]["runs-on"]
    assert evaluate(found["condition"], dev) is True
    assert evaluate(found["condition"], pull) is False
    # an allowlist: an event other than a push or a dispatch keeps the hosted runner
    for event in ("pull_request_target", "merge_group", "workflow_run", "schedule"):
        assert evaluate(found["condition"], {"github.event_name": event}) is False, event
    assert evaluate(found["condition"], {"github.event_name": "workflow_dispatch"}) is True
    # nothing that pushes, signs or releases: `publish` does not run, and `sign` and `release` need it
    assert not job_runs(document, "publish", dev)
    assert document["jobs"]["sign"]["needs"] == "publish"
    assert "publish" in document["jobs"]["release"]["needs"]
    assert not job_runs(document, "release", dev)
    # the image tag still reaches `publish`
    tag = {"github.event_name": "push", "github.ref": "refs/tags/image-nemar-python-v1.2.3"}
    assert job_runs(document, "publish", tag)


@pytest.mark.parametrize(
    ("event", "ref", "result", "cpu", "cuda", "expected"),
    [
        ("pull_request", "refs/pull/7/merge", "success", "true", "false", ["cpu", "cuda"]),
        ("pull_request", "refs/pull/7/merge", "success", "false", "false", []),
        ("push", "refs/heads/dev", "success", "true", "true", ["cpu", "cuda"]),
        ("push", "refs/heads/dev", "success", "true", "false", ["cpu"]),
        ("push", "refs/heads/dev", "success", "false", "false", []),
        ("push", "refs/heads/dev", "failure", "", "", ["cpu", "cuda"]),
        ("push", "refs/tags/image-nemar-python-v1.2.3", "success", "true", "", ["cpu", "cuda"]),
        ("workflow_dispatch", "refs/heads/main", "success", "true", "", ["cpu", "cuda"]),
    ],
)
def test_cuda_matrix_limits_only_dev_pushes(event, ref, result, cpu, cuda, expected):
    workflow = load(IMAGE_WORKFLOW.name)
    context = {
        "github.event_name": event,
        "github.ref": ref,
        "needs.image-inputs.result": result,
        "needs.image-inputs.outputs.cpu": cpu,
        "needs.image-inputs.outputs.cuda": cuda,
    }
    classification = workflow["jobs"]["image-inputs"]
    assert "if" not in classification
    assert classification["outputs"]["cpu"] == "${{ steps.paths.outputs.cpu || 'true' }}"
    for step in classification["steps"]:
        assert evaluate(step["if"], context) == (event == "pull_request" or ref == "refs/heads/dev")
    assert workflow["jobs"]["test"]["needs"] == "image-inputs"
    matrix = workflow["jobs"]["test"]["strategy"]["matrix"]["flavor"]
    flavors = (
        evaluate(matrix.removeprefix("${{").removesuffix("}}"), context)
        if job_runs(workflow, "test", context)
        else []
    )
    assert flavors == expected


def test_the_image_workflow_is_byte_identical_to_the_base_it_was_branched_from():
    ref = os.environ.get("NEMAR_IMAGE_WORKFLOW_BASE")
    if not ref:
        pytest.skip(
            "set NEMAR_IMAGE_WORKFLOW_BASE to a git ref (origin/main) to compare: the file may "
            "legitimately change in other pull requests, so CI does not pin it"
        )
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:.github/workflows/{IMAGE_WORKFLOW.name}"],
        capture_output=True,
        check=False,
    )
    assert shown.returncode == 0, shown.stderr.decode()
    assert IMAGE_WORKFLOW.read_bytes() == shown.stdout


# the image workflow's provenance guards (PX-10) ---------------------------------------------------

IMAGE_SIGNING_IDENTITY = (
    r"^https://github\.com/nemarOrg/nemar-process/\.github/workflows/image-nemar-python\.yml"
    r"@refs/(tags/image-nemar-python-v[0-9]+\.[0-9]+\.[0-9]+|heads/main)$"
)
IMAGE_VERSION_STEP = "Read the version from the tag or the dispatch input"
IMAGE_DEV_STEP = "Name the dev build"


def image_steps(job: str) -> list[dict]:
    return steps(IMAGE_WORKFLOW.name, job)


def build_arguments(job: str) -> dict[str, str]:
    (build,) = [s for s in image_steps(job) if "docker/build-push-action" in s.get("uses", "")]
    pairs = (line.split("=", 1) for line in build["with"]["build-args"].splitlines() if line)
    return dict(pairs)


def test_the_image_workflows_publish_guard_signing_identity_and_privileges_are_unchanged():
    workflow = load(IMAGE_WORKFLOW.name)
    assert workflow["env"]["SIGNING_IDENTITY"] == IMAGE_SIGNING_IDENTITY
    guard = step_named(IMAGE_WORKFLOW.name, "publish", "Refuse a commit that is not on main")
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main' in guard["run"]
    assert "exit 1" in guard["run"]
    publish = workflow["jobs"]["publish"]
    assert "github.event_name != 'pull_request'" in publish["if"]
    assert "startsWith(github.ref, 'refs/tags/image-nemar-python-v')" in publish["if"]
    assert "github.ref == 'refs/heads/main'" in publish["if"]
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert workflow["jobs"]["sign"]["permissions"] == {
        "contents": "read",
        "packages": "write",
        "id-token": "write",
    }
    assert workflow["jobs"]["release"]["permissions"] == {"contents": "write"}
    assert workflow["permissions"] == {"contents": "read"}


def test_the_version_step_checks_pyproject_the_dev_suffix_and_the_git_tag_after_the_guard():
    publish = image_steps("publish")
    names = [s.get("name") for s in publish]
    assert names.index("Refuse a commit that is not on main") < names.index(IMAGE_VERSION_STEP)
    run = publish[names.index(IMAGE_VERSION_STEP)]["run"]
    # the tag-derived or dispatched version is the one pyproject.toml has at this commit
    assert 'git show "${GITHUB_SHA}:pyproject.toml"' in run
    assert "tomllib" in run
    assert '[ "$project" != "$version" ]' in run
    # a dev version is not a release
    assert '[[ "$project" == *-dev* ]]' in run
    assert "^[0-9]+\\.[0-9]+\\.[0-9]+$" in run
    # the git tag exists and names this commit
    assert 'git rev-parse --verify --quiet "refs/tags/v${version}^{commit}"' in run
    assert '[ "$tagged" != "$GITHUB_SHA" ]' in run
    assert run.count("exit 1") >= 4
    # and all of it before anything is pushed
    for later in ("docker/login-action", "docker/build-push-action"):
        assert names.index(IMAGE_VERSION_STEP) < next(
            i for i, s in enumerate(publish) if later in s.get("uses", "")
        )


def test_only_the_publish_job_builds_a_release_and_the_test_job_builds_a_dev_build():
    published = build_arguments("publish")
    assert published["NEMAR_PROCESS_BUILD"] == "release"
    assert published["NEMAR_PROCESS_VERSION"] == "${{ steps.version.outputs.version }}"
    assert published["NEMAR_PROCESS_COMMIT"] == "${{ github.sha }}"
    tested = build_arguments("test")
    assert tested["NEMAR_PROCESS_BUILD"] == "dev"
    assert tested["NEMAR_PROCESS_VERSION"] == "${{ steps.devbuild.outputs.version }}"
    assert tested["NEMAR_PROCESS_COMMIT"] == "${{ github.sha }}"
    for job in ("test", "sign", "release"):
        for step in image_steps(job):
            assert "NEMAR_PROCESS_BUILD=release" not in str(step), (job, step.get("name"))
    assert "SOURCE_COMMIT" not in text(IMAGE_WORKFLOW.name)


def test_the_dev_build_version_is_a_dev_version_whatever_the_version_file_says():
    step = next(s for s in image_steps("test") if s.get("name") == IMAGE_DEV_STEP)
    assert step["id"] == "devbuild"
    assert "${base}-dev0" in step["run"]
    assert "*-dev[0-9]*" in step["run"]


# the flavor matrix leaves the signing and publish path as it was (PX-06) -------------------------------

# The text of the guards as the base held them, before the image workflow became a matrix over the
# `cpu` and `cuda` flavors. A flavor changes which image a leg builds, never who may publish it, so
# each of these is equal to the base byte for byte.
BASE_GUARD_RUN = """set -euo pipefail
if ! git merge-base --is-ancestor "$GITHUB_SHA" origin/main; then
  echo "::error::${GITHUB_SHA} is not reachable from main: only a commit of main is published"
  exit 1
fi
"""
BASE_PUBLISH_IF = (
    "github.event_name != 'pull_request' && (startsWith(github.ref, "
    "'refs/tags/image-nemar-python-v') || github.ref == 'refs/heads/main')"
)
BASE_VERSION_RUN_LINES = (
    "set -euo pipefail",
    'if [ "$REF_TYPE" = "tag" ]; then',
    'version="${REF_NAME#image-nemar-python-v}"',
    'if ! [[ "$version" =~ ^[0-9]+\\.[0-9]+\\.[0-9]+$ ]]; then',
    'project="$(git show "${GITHUB_SHA}:pyproject.toml" | python3 -c \'import sys, tomllib; '
    'print(tomllib.loads(sys.stdin.read())["project"]["version"])\')"',
    'if [[ "$project" == *-dev* ]]; then',
    'if [ "$project" != "$version" ]; then',
    'tagged="$(git rev-parse --verify --quiet "refs/tags/v${version}^{commit}" || true)"',
    'if [ "$tagged" != "$GITHUB_SHA" ]; then',
    'echo "version=${version}" >> "$GITHUB_OUTPUT"',
)


def test_the_publish_guard_if_and_version_step_are_the_bases_text_whatever_the_flavor():
    workflow = load(IMAGE_WORKFLOW.name)
    publish = workflow["jobs"]["publish"]
    assert publish["if"] == BASE_PUBLISH_IF
    assert publish["needs"] == "test"
    guard = step_named(IMAGE_WORKFLOW.name, "publish", "Refuse a commit that is not on main")
    assert guard["run"] == BASE_GUARD_RUN
    assert set(guard) == {"name", "run"}  # no `if`, no `env`: nothing a flavor can switch off
    version = step_named(IMAGE_WORKFLOW.name, "publish", IMAGE_VERSION_STEP)
    for line in BASE_VERSION_RUN_LINES:
        assert line in version["run"], line
    assert version["run"].count("exit 1") == 4
    assert set(version) == {"name", "id", "env", "run"}


def test_the_image_workflow_cannot_be_called_by_another_workflow():
    # a `workflow_call` trigger would let a caller run the publish and sign jobs under its own ref and
    # inputs; the image workflow starts only on a pull request, a version tag and a manual dispatch
    on = triggers(load(IMAGE_WORKFLOW.name))
    assert "workflow_call" not in on
    assert set(on) == {"pull_request", "push", "workflow_dispatch"}


def test_the_flavor_matrix_never_widens_who_can_publish_or_sign():
    workflow = load(IMAGE_WORKFLOW.name)
    # the trigger, the default permission, the three jobs' privileges and the release condition
    # (a push to dev reaches `test` only when there are image inputs)
    on = triggers(workflow)
    assert on["push"] == {
        "branches": ["dev"],
        "tags": ["image-nemar-python-v*"],
    }
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert jobs["publish"]["permissions"] == {"contents": "read", "packages": "write"}
    assert jobs["sign"]["permissions"] == {
        "contents": "read",
        "packages": "write",
        "id-token": "write",
    }
    assert jobs["release"]["permissions"] == {"contents": "write"}
    assert jobs["release"]["if"] == "startsWith(github.ref, 'refs/tags/')"
    assert jobs["release"]["needs"] == ["publish", "sign"]
    assert jobs["sign"]["needs"] == "publish"
    # a job that has no `if` of its own runs only if every job it needs ran: the matrix did not add one
    assert "if" not in jobs["sign"]
    # the publish and sign legs are the same two flavors, so a flavor cannot be signed that was not
    # published (and the reverse)
    publish_legs = [leg["flavor"] for leg in jobs["publish"]["strategy"]["matrix"]["include"]]
    assert publish_legs == list(jobs["sign"]["strategy"]["matrix"]["flavor"]) == ["cpu", "cuda"]


# The steps of publish and sign that may depend on the runner, each by its exact name and condition:
# housekeeping that neither checks, pushes nor signs anything. Every other step's condition is the flavor.
RUNNER_CONDITIONED = {
    "Free disk space for the CUDA build": "matrix.flavor == 'cuda' && runner.environment == 'github-hosted'",
    "Free disk space for the CUDA image": "matrix.flavor == 'cuda' && runner.environment == 'github-hosted'",
    "Keep the Docker configuration in this job (self-hosted)": "runner.environment == 'self-hosted'",
    "Keep the Docker, Apptainer and Sigstore configuration in this job (self-hosted)": (
        "runner.environment == 'self-hosted'"
    ),
    "Remove what this leg made on the self-hosted runner": (
        "always() && runner.environment == 'self-hosted'"
    ),
}


def test_no_step_of_the_publish_or_sign_job_is_conditioned_on_anything_but_the_flavor():
    jobs = load(IMAGE_WORKFLOW.name)["jobs"]
    for job in ("publish", "sign"):
        for step in jobs[job]["steps"]:
            if "if" in step:
                allowed = {"matrix.flavor == 'cuda'", "matrix.flavor == 'cpu'"}
                if step.get("name") in RUNNER_CONDITIONED:
                    allowed = {RUNNER_CONDITIONED[step["name"]]}
                assert step["if"] in allowed, (job, step.get("name"), step["if"])
    # the housekeeping steps run no guard: none of them fails the job on a check, logs in or pushes
    for job in ("publish", "sign"):
        for step in jobs[job]["steps"]:
            if step.get("name") in RUNNER_CONDITIONED:
                run = step.get("run", "")
                for word in ("login", "push", "cosign", "merge-base", "check_"):
                    assert word not in run, (job, step["name"], word)


def test_the_sign_job_still_signs_after_the_pushed_digest_passed_its_smoke_test():
    names = [s.get("name", "") for s in image_steps("sign")]
    first_sign = names.index("Sign the image digest and verify the signature")
    smokes = [
        i for i, n in enumerate(names) if n.startswith("Smoke test the pushed image by digest")
    ]
    assert len(smokes) == 2  # one per flavor, each behind its own `if`
    assert all(i < first_sign for i in smokes)


# the build record check leaves who can publish and sign as it was (REL-4) ---------------------------------

# The two steps the check adds, one in `test` and one in `sign`, take nothing from a trigger and add no
# job: whether a job runs is decided by the `if` of `publish`, which `sign` and `release` need.


def image_context(event: str, ref: str) -> dict[str, str]:
    return {"github.event_name": event, "github.ref": ref}


@pytest.mark.parametrize(
    ("event", "ref"),
    [
        ("pull_request", "refs/pull/7/merge"),
        ("workflow_dispatch", "refs/heads/feature/x"),
        ("workflow_dispatch", "refs/heads/dev"),
        ("push", "refs/tags/v1.2.3"),
    ],
)
def test_a_pull_request_a_dispatch_off_main_and_a_plain_version_tag_publish_and_sign_nothing(
    event, ref
):
    workflow = load(IMAGE_WORKFLOW.name)
    assert not release_support.job_runs(workflow, "publish", image_context(event, ref))
    # `sign` has no condition of its own and needs `publish`, so it cannot run when `publish` did not
    assert "if" not in workflow["jobs"]["sign"]
    assert workflow["jobs"]["sign"]["needs"] == "publish"


@pytest.mark.parametrize(
    ("event", "ref"),
    [
        ("workflow_dispatch", "refs/heads/main"),
        ("push", "refs/tags/image-nemar-python-v1.2.3"),
    ],
)
def test_a_dispatch_on_main_and_an_image_tag_still_publish(event, ref):
    assert release_support.job_runs(load(IMAGE_WORKFLOW.name), "publish", image_context(event, ref))


def test_the_build_record_steps_have_no_extra_trigger_or_permission():
    workflow = load(IMAGE_WORKFLOW.name)
    assert list(workflow["jobs"]) == ["image-inputs", "test", "publish", "sign", "release"]
    assert set(triggers(workflow)) == {"pull_request", "push", "workflow_dispatch"}
    for job, name in (
        ("test", "Check the build record and labels against the dev build"),
        ("sign", "Check the pushed digest's build record against the version step"),
    ):
        found = [s for s in image_steps(job) if s.get("name") == name]
        assert len(found) == 1, (job, name)  # the loop below must not pass for want of the step
        (step,) = found
        assert set(step) <= {"name", "env", "run"}, name
        assert "secrets." not in str(step)
        assert "permissions" not in step


MANIFEST_ATTEST = "Attest the pipeline manifest on the image digest"
MANIFEST_VERIFY = "Verify the pipeline manifest attestation"
MANIFEST_COMPARE = "Compare the verified pipeline manifest predicate"
MANIFEST_DIGEST = "Check that the attestation left the image digest unchanged"
MANIFEST_TYPE = "https://nemar.org/attestations/pipeline-manifest/v1"
IMAGE_BY_DIGEST = '"ghcr.io/nemarorg/nemar-python@${IMAGE_DIGEST}"'


def manifest_step(name):
    step = step_named(IMAGE_WORKFLOW.name, "sign", name)
    assert set(step) <= {"name", "env", "run"}
    return step["run"]


def test_pipeline_manifest_attestation_targets_the_pushed_image_digest():
    run = manifest_step(MANIFEST_ATTEST)
    assert (
        f"docker run --rm --network none --entrypoint cat {IMAGE_BY_DIGEST}"
        " /opt/nemar/pipeline-manifest.json > pipeline-manifest.json"
    ) in run
    assert f"cosign attest --yes --type {MANIFEST_TYPE}" in run
    assert f"--predicate predicate.json {IMAGE_BY_DIGEST}" in run
    assert 'if before != os.environ["IMAGE_DIGEST"]:' in run


def test_pipeline_manifest_verification_uses_the_image_signing_identity():
    run = manifest_step(MANIFEST_VERIFY)
    assert f"cosign verify-attestation --type {MANIFEST_TYPE}" in run
    assert '--certificate-identity-regexp "$SIGNING_IDENTITY"' in run
    assert "--certificate-oidc-issuer https://token.actions.githubusercontent.com" in run
    assert f"{IMAGE_BY_DIGEST} > verified-attestations.jsonl" in run


@pytest.mark.parametrize("case", ["equal", "different", "empty"])
def test_pipeline_manifest_verification_requires_the_exact_predicate(tmp_path, case):
    run = manifest_step(MANIFEST_COMPARE)
    predicate = {
        "manifest_text": "{}",
        "manifest_sha256": "a" * 64,
        "sif_digest": "sha256:" + "b" * 64,
    }
    (tmp_path / "predicate.json").write_text(json.dumps(predicate), encoding="utf-8")
    if case == "different":
        predicate["manifest_text"] = '{ "other": true }'
    statement = json.dumps({"predicate": predicate}).encode()
    envelope = json.dumps({"payload": base64.b64encode(statement).decode()})
    (tmp_path / "verified-attestations.jsonl").write_text(
        "" if case == "empty" else envelope + "\n", encoding="utf-8"
    )
    done = subprocess.run(
        ["bash", "-c", run], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert (done.returncode == 0) == (case == "equal"), done.stderr
    if case != "equal":
        assert "the verified pipeline manifest predicate differs" in done.stderr


def test_pipeline_manifest_attestation_checks_that_the_digest_did_not_change():
    run = manifest_step(MANIFEST_DIGEST)
    assert 'open("image-before-attestation.json")' in run
    assert (
        'oras manifest fetch --descriptor "ghcr.io/nemarorg/nemar-python:${VERSION}-${FLAVOR}"'
        in run
    )
    assert 'if [[ "$after" != "$before" ]]; then' in run
    assert "exit 1" in run


def test_the_manifest_is_verified_before_the_digest_record_is_written():
    names = [s.get("name") for s in image_steps("sign")]
    ordered = [
        "Sign the SIF artifact digest and verify the signature",
        MANIFEST_ATTEST,
        MANIFEST_VERIFY,
        MANIFEST_COMPARE,
        MANIFEST_DIGEST,
        "Write the digest record",
    ]
    positions = [names.index(name) for name in ordered]
    assert positions == sorted(positions)
    assert 'record["manifest_sha256"] = ' in manifest_step("Write the digest record")


# the runner release workflow (S4) ----------------------------------------------------------------------

RUNNER_GLOB = "nemar-runner-v[0-9]+.[0-9]+.[0-9]+"
RUNNER_GUARD = "Refuse a commit that is not on main"
RUNNER_VERSION = "Read the version from the tag and check it against the runner"
WORKFLOW_PATH = "https://github.com/nemarOrg/nemar-process/.github/workflows/runner-release.yml"


def runner_jobs() -> dict:
    return load(RUNNER_WORKFLOW)["jobs"]


def runner_commands(job: str) -> str:
    return "\n".join(s.get("run", "") for s in runner_jobs()[job]["steps"])


def test_the_runner_workflow_starts_only_on_a_pushed_runner_release_tag():
    assert triggers(load(RUNNER_WORKFLOW)) == {"push": {"tags": [RUNNER_GLOB]}}


@pytest.mark.parametrize(
    "tag",
    [
        "nemar-runner-v0.1.0",
        "nemar-runner-v10.20.30",
        "nemar-runner-v0.1",
        "nemar-runner-v0.1.0.1",
        "nemar-runner-v0.1.0-rc1",
        "nemar-runner-v",
        "nemar-runner-0.1.0",
        "xnemar-runner-v0.1.0",
        "nemar-runner-v0.1.0/x",
        "v0.1.0",
        "image-nemar-python-v0.1.0",
        "nemar-launch-v0.1.0",
    ],
)
def test_the_trigger_and_the_installers_identity_accept_the_same_tags(tag):
    # the certificate of a run names `...runner-release.yml@refs/tags/<tag>`: the tags that start the
    # workflow are exactly the tags the installer's identity accepts
    (glob,) = tag_globs(RUNNER_WORKFLOW)
    identity = f"{WORKFLOW_PATH}@refs/tags/{tag}"
    assert matches(glob, tag) is bool(re.search(install.IDENTITY_REGEXP, identity)), tag


def test_the_workflow_file_and_the_installers_constants_name_the_same_identity():
    workflow = load(RUNNER_WORKFLOW)
    assert workflow["env"]["SIGNING_IDENTITY"] == install.IDENTITY_REGEXP
    assert workflow["env"]["OIDC_ISSUER"] == install.OIDC_ISSUER
    assert workflow["env"]["SIGNING_REPOSITORY"] == install.WORKFLOW_REPOSITORY
    assert workflow["env"]["SIGNING_TRIGGER"] == install.WORKFLOW_TRIGGER
    # and the path inside the identity is this file
    assert f".github/workflows/{RUNNER_WORKFLOW}".replace(".", r"\.") in install.IDENTITY_REGEXP
    assert (WORKFLOWS / RUNNER_WORKFLOW).is_file()


def test_only_the_signing_job_has_the_oidc_token_and_only_the_release_job_can_write_contents():
    workflow = load(RUNNER_WORKFLOW)
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert set(jobs) == {"build", "sign", "release"}
    assert "permissions" not in jobs["build"]  # the default: contents read
    assert jobs["sign"]["permissions"] == {"contents": "read", "id-token": "write"}
    assert jobs["release"]["permissions"] == {"contents": "write"}
    for name, body in jobs.items():
        grants = body.get("permissions", {})
        assert (grants.get("id-token") == "write") is (name == "sign"), name
        assert (grants.get("contents") == "write") is (name == "release"), name
        assert set(grants) <= {"contents", "id-token"}, name


def test_the_signing_job_runs_no_code_of_the_repository():
    steps = runner_jobs()["sign"]["steps"]
    assert not any("actions/checkout" in s.get("uses", "") for s in steps)
    commands = runner_commands("sign")
    for forbidden in ("scripts/", "uv ", "python", "bash ", "sh ", "git "):
        assert forbidden not in commands, forbidden
    uses = [s["uses"].split("@")[0] for s in steps if "uses" in s]
    assert uses == [
        "actions/download-artifact",
        "sigstore/cosign-installer",
        "actions/upload-artifact",
    ]
    for name in ("build", "release"):
        assert "id-token" not in str(runner_jobs()[name]), name


def test_the_signing_job_signs_the_built_file_and_checks_its_own_signature_against_the_identity():
    commands = runner_commands("sign")
    assert commands.index("cosign sign-blob") < commands.index("cosign verify-blob")
    assert 'cosign sign-blob --bundle "${file}.sigstore.json" --yes "$file"' in commands
    verify = commands[commands.index("cosign verify-blob") :]
    assert '--bundle "${file}.sigstore.json"' in verify
    assert '--certificate-identity-regexp "$SIGNING_IDENTITY"' in verify
    assert '--certificate-oidc-issuer "$OIDC_ISSUER"' in verify
    # the same two certificate fields the installer asks for
    assert '--certificate-github-workflow-repository "$SIGNING_REPOSITORY"' in verify
    assert '--certificate-github-workflow-trigger "$SIGNING_TRIGGER"' in verify
    assert install.KEYLESS.flags[-4:] == (
        "--certificate-github-workflow-repository",
        "nemarOrg/nemar-process",
        "--certificate-github-workflow-trigger",
        "push",
    )
    assert "set -euo pipefail" in commands
    built = next(
        s for s in runner_jobs()["build"]["steps"] if "upload-artifact" in s.get("uses", "")
    )
    fetched = next(
        s for s in runner_jobs()["sign"]["steps"] if "download-artifact" in s.get("uses", "")
    )
    assert built["with"]["name"] == fetched["with"]["name"]
    assert runner_jobs()["sign"]["needs"] == "build"


def test_the_signing_job_checks_that_cosign_refuses_a_wrong_workflow_repository():
    steps = runner_jobs()["sign"]["steps"]
    names = [s.get("name") for s in steps]
    negative = "Check that cosign refuses a wrong workflow repository"
    assert negative in names
    # after the verification it contrasts with, and before anything is uploaded
    assert names.index("Sign the bundle and verify the signature") < names.index(negative)
    upload = next(i for i, s in enumerate(steps) if "upload-artifact" in s.get("uses", ""))
    assert names.index(negative) < upload
    run = steps[names.index(negative)]["run"]
    assert "set -euo pipefail" in run
    assert 'if cosign verify-blob "$file" --bundle "${file}.sigstore.json"' in run
    assert '--certificate-github-workflow-repository "nemarOrg/not-nemar-process"' in run
    # the rest of the command is the real one: only the repository is wrong
    assert '--certificate-identity-regexp "$SIGNING_IDENTITY"' in run
    assert '--certificate-oidc-issuer "$OIDC_ISSUER"' in run
    assert '--certificate-github-workflow-trigger "$SIGNING_TRIGGER"' in run
    assert install.WORKFLOW_REPOSITORY != "nemarOrg/not-nemar-process"
    # a verification that succeeds fails the job
    assert "; then" in run
    assert "exit 1" in run
    assert run.index("exit 1") > run.index("; then")


def test_the_build_job_guards_come_first_and_the_bundle_is_built_with_the_script():
    steps = runner_jobs()["build"]["steps"]
    names = [s.get("name") for s in steps]
    assert names.index(RUNNER_GUARD) < names.index(RUNNER_VERSION)
    checkout = steps[0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["fetch-depth"] == 0  # main must be there to compare with
    assert checkout["with"]["persist-credentials"] is False
    guard = steps[names.index(RUNNER_GUARD)]["run"]
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main' in guard
    assert "exit 1" in guard
    version = steps[names.index(RUNNER_VERSION)]["run"]
    assert 'git show "${GITHUB_SHA}:runner/nemar_runner/__init__.py"' in version
    assert '[ "$runner" != "$version" ]' in version
    assert "^[0-9]+\\.[0-9]+\\.[0-9]+$" in version
    commands = runner_commands("build")
    assert "uv run --no-project python scripts/build_runner_bundle.py --out dist/" in commands
    assert "scripts/build_runner_bundle.py --check" in commands
    assert commands.index("--check") < commands.index("--out dist/")
    assert commands.index("exit 1") < commands.index("build_runner_bundle.py")


def test_the_release_job_attaches_without_overwriting_and_leaves_latest_alone():
    release = runner_jobs()["release"]
    assert release["needs"] == ["build", "sign"]
    assert not any("actions/checkout" in s.get("uses", "") for s in release["steps"])
    commands = runner_commands("release")
    assert "gh release upload" in commands
    assert "--clobber" not in commands
    assert "--latest=false" in commands
    assert "--verify-tag" in commands
    assert 'gh release upload "$TAG" "$file" "${file}.sigstore.json"' in commands
    for other in ("build", "sign"):
        assert not re.search(r"\bgh\s", runner_commands(other)), other
    used = set(re.findall(r"secrets\.([A-Za-z_]+)", text(RUNNER_WORKFLOW)))
    assert used == {"GITHUB_TOKEN"}


def test_creating_the_image_release_leaves_the_source_release_latest():
    attach = step_named(
        IMAGE_WORKFLOW.name, "release", "Attach the files to the release of the tag"
    )
    (create_release,) = (
        line.strip()
        for line in attach["run"].splitlines()
        if line.lstrip().startswith("gh release create ")
    )
    assert "--latest=false" in create_release.split()


def test_the_runner_workflow_names_no_other_artifacts_tags_in_a_command():
    for job in runner_jobs():
        commands = runner_commands(job)
        assert "image-nemar-python-v" not in commands
        assert "nemar-launch-v" not in commands


def runner_prefix() -> dict:
    """The build job cut to the two steps that decide whether a tag may be signed."""
    steps = runner_jobs()["build"]["steps"]
    chosen = [s for s in steps if s.get("name") in (RUNNER_GUARD, RUNNER_VERSION)]
    assert [s["name"] for s in chosen] == [RUNNER_GUARD, RUNNER_VERSION]
    return {"jobs": {"build": {"steps": chosen}}}


def runner_release(world: World, sha: str, tag_name: str, ref_type: str = "tag"):
    context = {"github.ref_type": ref_type, "github.ref_name": tag_name}
    return run_steps(
        runner_prefix(), "build", world.clone(detach=sha), context, world.env(GITHUB_SHA=sha)
    )


def runner_commit(
    world: World, version: str, branch: str = "main", text: str = "a commit\n"
) -> str:
    init = f'"""the runner"""\n\n__version__ = "{version}"\n'
    return world.commit(branch, text=text, files={"runner/nemar_runner/__init__.py": init})


@pytest.fixture
def runner_world(tmp_path) -> tuple[World, str]:
    world = World(tmp_path)
    return world, runner_commit(world, "0.3.1")


def test_a_runner_tag_on_main_that_names_the_runners_version_is_built(runner_world):
    world, sha = runner_world
    outcome = runner_release(world, sha, "nemar-runner-v0.3.1")
    assert outcome.failed is None, outcome.log
    assert outcome.outputs["version"] == {"version": "0.3.1"}


def test_a_runner_tag_on_a_commit_that_is_not_on_main_is_refused_before_the_version_is_read(
    tmp_path,
):
    world = World(tmp_path)
    runner_commit(world, "0.3.1")
    side = runner_commit(world, "0.3.1", branch="topic", text="not on main\n")
    outcome = runner_release(world, side, "nemar-runner-v0.3.1")
    assert outcome.failed is not None
    assert outcome.failed.name == RUNNER_GUARD
    assert not outcome.ran(RUNNER_VERSION)
    assert "is not reachable from main" in outcome.log


@pytest.mark.parametrize(
    "tag", ["nemar-runner-v0.3.2", "nemar-runner-v0.3.0", "nemar-runner-v1.0.0"]
)
def test_a_tag_that_disagrees_with_the_runners_version_signs_nothing(runner_world, tag):
    world, sha = runner_world
    outcome = runner_release(world, sha, tag)
    assert outcome.failed is not None
    assert outcome.failed.name == RUNNER_VERSION
    assert "__version__ is '0.3.1'" in outcome.log
    assert "version" not in outcome.outputs.get("version", {})


@pytest.mark.parametrize(
    "tag",
    [
        "nemar-runner-v0.3",
        "nemar-runner-v0.3.1-rc1",
        "nemar-runner-v0.3.1.0",
        "nemar-runner-vx.y.z",
        "v0.3.1",
        "nemar-runner-v",
    ],
)
def test_a_tag_that_is_not_a_runner_release_tag_signs_nothing(runner_world, tag):
    world, sha = runner_world
    outcome = runner_release(world, sha, tag)
    assert outcome.failed is not None
    assert outcome.failed.name == RUNNER_VERSION


def test_a_branch_is_not_a_release(runner_world):
    world, sha = runner_world
    outcome = runner_release(world, sha, "main", ref_type="branch")
    assert outcome.failed is not None
    assert "this workflow runs for a tag only" in outcome.log


def test_a_runner_with_no_version_line_signs_nothing(tmp_path):
    world = World(tmp_path)
    sha = world.commit(
        "main", text="no runner here\n", files={"runner/nemar_runner/__init__.py": "x = 1\n"}
    )
    outcome = runner_release(world, sha, "nemar-runner-v0.3.1")
    assert outcome.failed is not None
    assert outcome.failed.name == RUNNER_VERSION


# privileges and tokens -------------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n in EVERY if n != IMAGE_WORKFLOW.name])
def test_every_workflow_declares_read_only_contents_by_default(name):
    assert load(name)["permissions"] == {"contents": "read"}


def test_contents_write_is_held_by_the_three_bot_jobs_and_no_other_job():
    holders = set()
    for name in EVERY:
        if name == IMAGE_WORKFLOW.name:
            continue  # its own release job is pinned by tests/images/test_workflow.py
        if name == RUNNER_WORKFLOW:
            continue  # its own release job is pinned by the runner release tests below
        for job, body in load(name)["jobs"].items():
            if body.get("permissions", {}).get("contents") == "write":
                holders.add((name, job))
    assert holders == BOT_JOBS


def test_bot_jobs_grant_only_contents_write():
    for name, job in BOT_JOBS:
        assert load(name)["jobs"][job]["permissions"] == {"contents": "write"}, name


def test_no_release_workflow_grants_a_permission_beyond_contents():
    for name in NEW:
        document = load(name)
        grants = [document.get("permissions", {})]
        grants += [job.get("permissions", {}) for job in document["jobs"].values()]
        for grant in grants:
            assert isinstance(grant, dict), (name, grant)  # never write-all or read-all
            assert set(grant) <= {"contents"}, (name, grant)
            assert set(grant.values()) <= {"read", "write"}, (name, grant)


def test_only_the_bot_jobs_read_the_bot_token_and_no_other_secret_is_used():
    for name in NEW:
        body = text(name)
        used = set(re.findall(r"secrets\.([A-Za-z_]+)", body))
        if any(name == n for n, _ in BOT_JOBS):
            assert used == {"AUTO_TAG_PAT"}, name
        else:
            assert not used, (name, used)


def test_every_job_that_reads_the_bot_token_runs_in_the_release_environment():
    # the environment limits which refs can reach the secret (docs/release.md); a job without it
    # would read a repository secret that any branch of a writer could print
    found = set()
    for name in EVERY:
        for job, body in load(name)["jobs"].items():
            if "secrets.AUTO_TAG_PAT" in str(body):
                assert body.get("environment") == "release", (name, job)
                found.add((name, job))
    assert found == BOT_JOBS


def test_every_bot_checkout_pushes_with_the_bot_token():
    for name, job in BOT_JOBS:
        checkout = steps(name, job)[0]
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"]["token"] == "${{ secrets.AUTO_TAG_PAT }}", name


def test_release_uses_the_bot_token_and_bot_jobs_never_list_pull_requests():
    release = step_named("auto-tag.yml", "tag", RELEASE_STEP)
    assert release["env"]["GH_TOKEN"] == "${{ secrets.AUTO_TAG_PAT }}"
    for name, job in BOT_JOBS:
        assert not any(re.search(r"\bgh\s+pr\s+list\b", s.get("run", "")) for s in steps(name, job))


def test_the_validator_and_the_gate_run_untrusted_code_without_credentials():
    checkout = steps("bump-validator.yml", "bump-validator")[0]
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"


@pytest.mark.parametrize("name", EVERY)
def test_every_action_is_pinned_to_a_commit_with_a_version_comment(name):
    uses = [
        line
        for line in text(name).splitlines()
        if re.match(r"^\s*(?:-\s+)?uses:", line) and "uses: ./" not in line
    ]
    for line in uses:
        assert SHA_PIN.match(line), f"{name}: not pinned to a commit: {line.strip()}"


def test_the_new_workflows_use_only_actions_that_ci_already_pins():
    known = set(re.findall(r"uses:\s+(\S+@[0-9a-f]{40})", text("ci.yml")))
    for name in NEW:
        for used in re.findall(r"uses:\s+(\S+@[0-9a-f]{40})", text(name)):
            assert used in known, (name, used)


def test_the_tools_a_release_gate_runs_are_the_versions_ci_runs():
    ci, gate = load("ci.yml")["env"], load("release-gate.yml")["env"]
    for key in gate:
        assert gate[key] == ci[key], key


def test_the_test_image_and_its_mirror_are_one_digest_and_each_sif_build_tries_both():
    """public.ecr.aws can refuse an anonymous pull for a quota the runner shares (#107): the SIF build
    then tries Docker Hub's copy of the same digest, under the same cache key, as the Docker end to end
    does (tests/docker_support.py)."""
    for name in ("ci.yml", "release-gate.yml"):
        workflow = load(name)
        env = workflow["env"]
        key = env["TEST_IMAGE_KEY"]
        assert key == docker_support.IMAGE_HEX
        sources = ["docker://{}@sha256:{}".format(r, key) for r in docker_support.REPOSITORIES]
        assert [env["TEST_IMAGE"], env["TEST_IMAGE_MIRROR"]] == sources
        (build,) = [
            s
            for job in workflow["jobs"].values()
            for s in job["steps"]
            if s.get("name") == "Build the test image"
        ]
        assert 'for source in "$TEST_IMAGE" "$TEST_IMAGE_MIRROR"; do' in build["run"]
        assert 'apptainer build --force .cache/runtime.sif "$source" && exit 0' in build["run"]
        (cache,) = [
            s
            for job in workflow["jobs"].values()
            for s in job["steps"]
            if s.get("name") == "Cache the test image"
        ]
        assert cache["with"]["key"] == (
            "sif-${{ env.TEST_IMAGE_KEY }}-apptainer-${{ env.APPTAINER_VERSION }}"
        )
    assert [conftest_source(n) for n in ("TEST_IMAGE", "TEST_IMAGE_MIRROR")] == sources


def conftest_source(name: str) -> str:
    """A string constant of tests/conftest.py, read from its text (importing it by name could find
    another module called ``conftest``)."""
    text = (Path(__file__).resolve().parents[1] / "conftest.py").read_text(encoding="utf-8")
    found = re.search(r"^{} = \(\n((?:\s+\"[^\"]*\"\n)+)\)".format(name), text, re.MULTILINE)
    assert found is not None, name
    return "".join(re.findall(r'"([^"]*)"', found.group(1)))


def test_the_docker_end_to_end_has_a_limit_the_image_pull_ends_well_inside():
    (docker,) = [
        s
        for s in load("release-gate.yml")["jobs"]["release-gate"]["steps"]
        if "test_docker_launch.py" in s.get("run", "")
    ]
    assert docker["timeout-minutes"] == 20
    assert load("ci.yml")["jobs"]["docker"]["timeout-minutes"] == 30
    # the pull's deadline leaves the launches at least five minutes of the shorter limit
    assert docker_support.DEADLINE_SECONDS <= (20 - 5) * 60


SUITES_WITHOUT_THE_RUNNER_STACK = ("tests/release", "tests/images", "tests/recipes")


SHELL_WORD = re.compile(r""""[^"]*"|'[^']*'|\S+""")
SHELL_SEPARATORS = {"&&", "||", ";", "|"}


def marker_deselects_the_runner_stack(expression: str) -> bool:
    """Whether a `-m` expression is a plain conjunction with `not runner_stack` as one of its terms."""
    if not (len(expression) >= 2 and expression[0] == expression[-1] and expression[0] in "\"'"):
        return False
    terms = [t.strip() for t in expression[1:-1].split(" and ")]
    if any(" or " in t or "(" in t or ")" in t for t in terms):
        return False
    return "not runner_stack" in terms


def pytest_run_leaves_out_the_runner_stack(words: list[str]) -> bool:
    """One pytest command (the words after `pytest`), read so that anything unexpected fails."""
    paths, deselected = [], False
    rest = iter(words)
    for word in rest:
        if word in ("-m", "-k"):
            value = next(rest, "")
            if word == "-m":
                deselected = marker_deselects_the_runner_stack(value)
        elif not word.startswith("-"):
            paths.append(word)
    for path in paths:
        if path[0] in "\"'" or path.startswith(("./", "/")) or ".." in path:
            return False
    if deselected:
        return True
    if not paths:
        return False
    for path in paths:
        if path in SUITES_WITHOUT_THE_RUNNER_STACK or path.startswith(
            tuple(p + "/" for p in SUITES_WITHOUT_THE_RUNNER_STACK)
        ):
            continue
        if path.endswith(".py") and not path.endswith("test_runner_stack.py"):
            continue
        return False
    return True


def gate_line_leaves_out_the_runner_stack(line: str) -> bool:
    """A pytest line of the gate either cannot collect `runner_stack` or deselects it, and fails closed.

    Every word after `pytest` that is not an option or the value of `-m` or `-k` is a path. A command is
    safe when its marker expression is a conjunction holding `not runner_stack`, or when every path is
    one of the suites without the runner stack or a single test file that is not the runner stack's.
    Paths that are quoted, relative to `.`, absolute or hold `..`, and a line continued with a
    backslash, are refused.
    """
    if "pytest" not in line:
        return True
    if line.rstrip().endswith("\\"):
        return False
    commands, current = [], []
    for word in SHELL_WORD.findall(line):
        if word in SHELL_SEPARATORS:
            commands.append(current)
            current = []
        else:
            current.append(word)
    commands.append(current)
    for command in commands:
        if "pytest" in command:
            after = command[command.index("pytest") + 1 :]
            if not pytest_run_leaves_out_the_runner_stack(after):
                return False
        elif any("pytest" in w for w in command):
            return False  # pytest under another name (`python -m pytest`, a path): read it by hand
    return True


def test_the_release_gate_runs_what_the_card_says_and_forbids_skipping_the_container_tests():
    job = load("release-gate.yml")["jobs"]["release-gate"]
    commands = "\n".join(s.get("run", "") for s in job["steps"]) + "\n"
    for needed in (
        "uv lock --check",
        "actionlint -color=false .github/workflows/*.yml",
        "uv run pytest tests/release -q",
        # the suites as ci.yml splits them: one pytest over the whole tree cannot collect
        # with ci.yml's markers: the runner stack needs a nemar-cli checkout, bun and the tiny-recipe
        # SIF, so it runs only in ci.yml's launcher leg on 3.12, never in the gate
        'uv run pytest -q --ignore=tests/images -m "not docker and not runner_stack"\n',
        "uv run pytest -q tests/images",
        "uv run --frozen --group runtime --extra cpu pytest -q tests/recipes",
        "uv run --frozen --group runtime --extra cpu pytest -q tests/e2e "
        '-m "not apptainer and not docker and not runner_stack"\n',
        # the docker tests run in no required check of ci.yml (its docker job is not required), so the
        # gate runs them in a step of their own, where a missing daemon fails instead of skipping
        "uv run --frozen pytest tests/e2e/test_docker_launch.py -m docker\n",
    ):
        assert needed in commands, needed
    (docker,) = [s for s in job["steps"] if "test_docker_launch.py" in s.get("run", "")]
    assert docker["run"] == "uv run --frozen pytest tests/e2e/test_docker_launch.py -m docker"
    assert docker["env"] == {"NEMAR_REQUIRE_DOCKER": "1"}
    assert "continue-on-error" not in docker
    assert "if" not in docker
    ci_jobs = load("ci.yml")["jobs"]
    assert any(
        line.endswith('--ignore=tests/images -m "not docker and not runner_stack"')
        for line in run_lines(ci_jobs["launcher"])
    )
    assert ci_jobs["recipes-e2e"]["env"]["NEMAR_REQUIRE_RUNTIME"] == "1"
    assert run_lines(ci_jobs["recipes-e2e"]) == [
        "uv run --frozen --group runtime --extra cpu pytest tests/e2e "
        '-m "not apptainer and not docker and not runner_stack"',
    ]
    for line in commands.splitlines():
        assert gate_line_leaves_out_the_runner_stack(line), line
    for unsafe in (
        "uv run pytest -q tests",
        "uv run pytest -q",
        "uv run pytest tests/e2e -m docker",
        "uv run pytest -q tests/release ./tests/e2e",
        "uv run pytest -q tests/release/../e2e",
        'uv run pytest -q tests/release "tests/e2e"',
        "uv run pytest -q tests/release \\",
        'uv run pytest -q tests -m "runner_stack or not runner_stack"',
        "uv run pytest tests/release -q && uv run pytest -q tests",
    ):
        assert not gate_line_leaves_out_the_runner_stack(unsafe), unsafe
    assert not re.search(r"uv run pytest -q\s*$", commands, re.M)  # the unsplit run that fails
    recipes = next(s for s in job["steps"] if "tests/recipes" in s.get("run", ""))
    assert recipes["env"]["NEMAR_REQUIRE_RUNTIME"] == "1"
    assert job["env"]["NEMAR_REQUIRE_APPTAINER"] == "1"
    assert job["env"]["NEMAR_REQUIRE_ACTIONLINT"] == "1"
    assert "apptainer.deb" in commands  # installed the way ci.yml installs it
    assert "sha256sum -c" in commands
    assert job["name"] == "release-gate"
    assert load("bump-validator.yml")["jobs"]["bump-validator"]["name"] == "bump-validator"


def test_ci_lints_every_workflow_with_the_pinned_actionlint():
    job = load(LINT)["jobs"]["lint"]
    commands = "\n".join(s.get("run", "") for s in job["steps"])
    assert "actionlint -color=false .github/workflows/*.yml" in commands
    assert "sha256sum -c" in commands
    assert "${ACTIONLINT_VERSION}" in commands


# the checks a pull request shows (CI-1): one run of each, and none of them hidden ------------------------


def test_a_push_to_a_feature_branch_starts_lint_and_nothing_heavy():
    lint = triggers(load(LINT))
    ci = triggers(load("ci.yml"))["push"]["branches"]
    drift = triggers(load(DRIFT))["push"]["branches"]
    for branch in ("main", "dev", *BRANCHES_THAT_START_ONLY_LINT):
        assert any(matches(glob, branch) for glob in lint["push"]["branches"]), branch
    for branch in ("main", "dev"):
        assert any(matches(glob, branch) for glob in ci), branch
    for branch in BRANCHES_THAT_START_ONLY_LINT:
        assert not any(matches(glob, branch) for glob in ci), branch
        assert not any(matches(glob, branch) for glob in drift), branch


def test_lint_starts_on_every_push_and_every_pull_request_and_is_one_job_with_no_job_level_if():
    # A push to any branch gives a feature branch its checks; a bare `pull_request` (any base, no path
    # filter) gives a pull request from a fork its checks without a maintainer pushing anything. A same
    # repository pull request thus shows the name from two real runs. There is no job-level `if`: a job
    # skipped by its `if` reports "skipped", which satisfies a required check, so a skipped run of a
    # name beside a failed run of it would leave GitHub to resolve the name from two runs. The only `if`
    # in the file is the step-level one the next test pins.
    document = load(LINT)
    assert triggers(document) == {"push": {"branches": ["**"]}, "pull_request": None}
    assert document["permissions"] == {"contents": "read"}
    assert not contains_key(document, "continue-on-error")
    assert count_key(document, "if") == 2  # the two actionlint steps, and nothing else
    assert list(document["jobs"]) == ["lint"]
    for name, job in document["jobs"].items():
        assert "name" not in job, name  # the check is named by the job key the rulesets list
        assert "if" not in job, name
        assert "continue-on-error" not in job, name
        assert "permissions" not in job, name
        assert "timeout-minutes" not in job, name
    commands = "\n".join(s.get("run", "") for s in document["jobs"]["lint"]["steps"]) + "\n"
    for command in (
        "uv run ruff check .\n",
        "uv run ruff format --check .\n",
        "uv run ty check\n",
        "uv run ty check --python-version 3.9 launcher observer\n",
    ):
        assert command in commands, command
    # a fork's run needs nothing beyond the read-only token: no secret, no write, no other trigger
    assert not re.findall(r"secrets\.[A-Za-z_]+", text(LINT))
    assert not {"pull_request_target", "workflow_run", "workflow_dispatch"} & set(
        triggers(document)
    )


def test_lint_pins_the_tools_ci_pins():
    ci, lint = load("ci.yml")["env"], load(LINT)["env"]
    assert set(lint) == {"UV_VERSION", "ACTIONLINT_VERSION", "ACTIONLINT_SHA256"}
    for key, value in lint.items():
        assert value == ci[key], key


def test_lint_runs_actionlint_last_and_even_after_a_failed_ruff_or_ty_step():
    # The former `actionlint` job is the last two steps of `lint`: the install and the run, each with
    # exactly the condition that runs a step after an earlier one failed. A condition only decides that a
    # step runs; any failed step fails the job, so none of this can make `lint` pass. The steps before
    # them (ruff, ruff format, ty, ty on the floor) have no `if`: a failure there stops nothing that
    # matters, and the two steps after it run anyway.
    lint_steps = load(LINT)["jobs"]["lint"]["steps"]
    *before, install, run = lint_steps
    assert install["name"] == "Install actionlint"
    assert install["if"] == ALWAYS
    assert "sha256sum -c -" in install["run"]
    assert "${ACTIONLINT_VERSION}" in install["run"]
    assert run["if"] == ALWAYS
    assert run["run"] == "actionlint -color=false .github/workflows/*.yml"
    for step in (install, run):
        assert "continue-on-error" not in step
    assert [s for s in before if "if" in s] == []
    commands = [s.get("run") for s in before if "run" in s]
    assert commands == [
        "uv sync --frozen",
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run ty check",
        "uv run ty check --python-version 3.9 launcher observer",
    ]


def test_a_superseded_pull_request_or_feature_push_run_is_canceled_and_a_main_or_dev_push_never():
    concurrency = load(LINT)["concurrency"]
    group, cancel = concurrency["group"], concurrency["cancel-in-progress"]
    main = {"github.ref": "refs/heads/main", "github.sha": "aaa111"}
    dev = {"github.ref": "refs/heads/dev", "github.sha": "bbb222"}
    feature = {"github.ref": "refs/heads/feature/x", "github.sha": "ccc333"}
    pull = {"github.ref": "refs/pull/7/merge", "github.sha": "ddd444"}
    # a push to main or dev is its own group, so a newer push neither cancels nor replaces it
    assert render(group, main) == "lint-aaa111"
    assert render(group, dev) == "lint-bbb222"
    assert render(cancel, main) == "false"
    assert render(cancel, dev) == "false"
    # a feature branch and a pull request share one group per branch or pull request, and a newer run wins
    assert render(group, feature) == "lint-refs/heads/feature/x"
    assert render(group, pull) == "lint-refs/pull/7/merge"
    assert render(cancel, feature) == "true"
    assert render(cancel, pull) == "true"
    # the push run and the pull request run of one branch are different groups, so neither cancels the other
    assert render(group, feature) != render(group, pull)


def test_no_job_reports_a_retired_check_name():
    # `actionlint` is a step of `lint`, `images` and `deploy (tapis definitions and observer)` are groups
    # of `static`: a job that reported one again would be a second entry the rulesets no longer list.
    # Read by job id and by display name, in every workflow, lint.yml and ci.yml included.
    for name in EVERY:
        for key, job in load(name)["jobs"].items():
            assert key not in RETIRED_CHECKS, (name, key)
            assert not set(RETIRED_CHECKS) & set(display_names(key, job)), (name, key)


def test_no_workflow_but_lint_has_a_job_named_lint_or_actionlint():
    # a required name never gets a second job, whatever condition it carries
    for name in EVERY:
        if name == LINT:
            continue
        for key, job in load(name)["jobs"].items():
            assert key not in {"lint", "actionlint"}, (name, key)
            assert not {"lint", "actionlint"} & set(display_names(key, job)), (name, key)


def test_no_job_id_or_display_name_is_shared_by_the_workflows_that_report_on_one_commit():
    # the pull-request, branch-push and dev or main push workflows: a name on two of them would be a
    # second entry of the same check on one commit
    labels = Counter()
    for name in ("ci.yml", LINT, DRIFT, "bump-validator.yml", "release-gate.yml"):
        for key, job in load(name)["jobs"].items():
            labels.update({key, *display_names(key, job)})
    assert {label: n for label, n in labels.items() if n > 1} == {}


def test_every_required_check_is_reported_by_exactly_one_job():
    counts = Counter(name for workflow in EVERY for name in job_names(load(workflow)))
    for name in REQUIRED_ON_MAIN:
        assert counts[name] == 1, (name, counts[name])
    assert set(job_names(load(LINT))) == {"lint"}
    ci_names = set(job_names(load("ci.yml")))
    assert set(REQUIRED_ON_DEV) - {"lint", "bump-validator"} <= ci_names
    assert ci_names - set(REQUIRED_ON_DEV) == {
        "changes",
        "docker backend (end to end)",
        "podman (rootless)",
        "recipes end to end",
        *(f"recipes shard {group}" for group in range(1, 5)),
    }
    assert set(RETIRED_CHECKS) & set(REQUIRED_ON_MAIN) == set()


def test_the_launcher_matrix_keeps_both_pythons_and_the_docker_job_follows_it():
    jobs = load("ci.yml")["jobs"]
    matrix = jobs["launcher"]["strategy"]["matrix"]
    assert set(matrix) == {"python"}  # no `exclude` or `include` can drop or add a leg
    assert matrix["python"] == ["3.9", "3.12"]
    keys = list(jobs)
    assert keys[keys.index("launcher") + 1] == "docker"  # tests/runner slices the text between them


def test_launcher_ci_requires_drift_against_the_manifest_pin():
    launcher = load("ci.yml")["jobs"]["launcher"]
    env = launcher["env"]
    assert env["NEMAR_REQUIRE_MANIFEST_DRIFT"] == "1"
    with (ROOT / "tests/contract/nemar-cli-manifest-pin.json").open() as file:
        pin = json.load(file)
    (read_pin,) = (step for step in launcher["steps"] if step.get("id") == "manifest-pin")
    assert "tests/contract/nemar-cli-manifest-pin.json" in read_pin["run"]
    (checkout,) = (
        step
        for step in launcher["steps"]
        if step.get("with", {}).get("ref") == "${{ steps.manifest-pin.outputs.ref }}"
    )
    assert read_pin["if"] == checkout["if"] == "${{ " + LAUNCHER_CHANGED + " }}"
    config = checkout["with"]
    assert config["repository"] == pin["repository"]
    assert env["NEMAR_CLI_MANIFEST_DIR"] == "${{ github.workspace }}/" + config["path"]
    assert config["sparse-checkout"].splitlines() == [
        "/" + entry["source"] for entry in pin["copies"].values()
    ]


def names_of_fold() -> tuple[str, ...]:
    return (
        "Check out nemar-cli in full at the pinned commit (the stack runs from it)",
        "Install the stack's dependencies",
        "Build the tiny image into a SIF",
        "The runner against the local stack",
    )


def test_the_runner_stack_end_to_end_runs_in_the_launcher_leg_on_3_12_and_cannot_skip():
    jobs = load("ci.yml")["jobs"]
    launcher = jobs["launcher"]
    found = [
        s for s in launcher["steps"] if "pytest tests/e2e/test_runner_stack.py" in s.get("run", "")
    ]
    assert len(found) == 1
    (step,) = found
    assert step["name"] == "The runner against the local stack"
    on_3_12 = "${{ " + LAUNCHER_CHANGED + " && matrix.python == '3.12' }}"
    assert step["if"] == on_3_12
    assert "continue-on-error" not in step
    # exactly this command: no marker deselects it and nothing after it can turn its failure into success
    assert step["run"] == "uv run --frozen pytest tests/e2e/test_runner_stack.py -q -rs"
    assert launcher["env"]["NEMAR_REQUIRE_APPTAINER"] == "1"  # a missing Apptainer fails it
    assert step["env"]["NEMAR_CLI_DIR"] == "${{ github.workspace }}/.nemar-cli-stack"
    assert set(step["env"]) == {"NEMAR_CLI_DIR", "NEMAR_E2E_SIF_DIR"}
    for each in launcher["steps"]:  # no step softens the job's requirement for itself
        assert "NEMAR_REQUIRE_APPTAINER" not in each.get("env", {}), each.get("name")
    assert launcher["timeout-minutes"] == 45
    # the other steps of the fold, each only on the 3.12 leg, and a full (not sparse) checkout
    names = [s.get("name") for s in launcher["steps"]]
    for fold in names_of_fold()[:3]:
        (fold_step,) = [s for s in launcher["steps"] if s.get("name") == fold]
        assert fold_step["if"] == on_3_12, fold
        assert names.index(fold) < names.index(step["name"]), fold
    (checkout,) = [
        s for s in launcher["steps"] if s.get("name", "").startswith("Check out nemar-cli in full")
    ]
    assert checkout["with"]["path"] == ".nemar-cli-stack"
    assert "sparse-checkout" not in checkout["with"]
    assert "runner-stack" not in jobs
    for key, job in jobs.items():
        if key != "launcher":
            assert "test_runner_stack" not in str(job), key
    # the gates step still leaves the marker to the fold, so the file runs once and with Apptainer
    gates = next(s for s in launcher["steps"] if s.get("name") == "Gates")
    assert 'not runner_stack"' in gates["run"]
    assert gates["run"] == (
        "uv sync --frozen\n"
        "uv run pytest --cov=launcher --cov-fail-under=85 --ignore=tests/images "
        '-m "not docker and not runner_stack"\n'
    )
    # no command of the fold or of the gates is followed by `|| ...`, which would hide its failure
    for each in launcher["steps"]:
        if each.get("name") in {*names_of_fold(), "Gates"}:
            assert "||" not in each.get("run", ""), each["name"]


def test_required_jobs_stay_present_and_ci_gates_their_expensive_steps():
    ci = load("ci.yml")
    assert not contains_key(ci, "continue-on-error")
    # Explicit status functions let dependency failures reach the required checks.
    assert {name: job["if"] for name, job in ci["jobs"].items() if "if" in job} == {
        "launcher": ALWAYS,
        "docker": LAUNCHER_CHANGED,
        "podman": LAUNCHER_CHANGED,
        "static": ALWAYS,
        "recipe-shards": RECIPES_CHANGED,
        "recipes-e2e": RECIPES_CHANGED,
        "recipes": "${{ always() }}",
    }
    for name in ("ci.yml", LINT, "bump-validator.yml", "release-gate.yml"):
        document = load(name)
        for event in triggers(document).values():
            assert not {"paths", "paths-ignore"} & set(event or {}), name
        if name != "ci.yml":
            for key, job in document["jobs"].items():
                assert "if" not in job, (name, key)
    assert ci["permissions"] == {"contents": "read"}
    launcher_suffixes = {
        "Build the test image": " && steps.sif-cache.outputs.cache-hit != 'true'",
        "Launcher tests on 3.9": " && matrix.python == '3.9'",
        "Fence and standalone tests on 3.13": " && matrix.python == '3.9'",
        "Gates": " && matrix.python == '3.12'",
        **dict.fromkeys(names_of_fold(), " && matrix.python == '3.12'"),
    }
    for step in ci["jobs"]["launcher"]["steps"][1:]:
        suffix = launcher_suffixes.get(step.get("name", ""), "")
        assert step["if"] == "${{ " + LAUNCHER_CHANGED + suffix + " }}"
    recipes = ci["jobs"]["recipes"]["steps"]
    assert "if" not in recipes[0]
    for step in recipes[1:]:
        assert step["if"] == "${{ " + RECIPES_CHANGED + " }}"


@pytest.mark.parametrize("job", ["launcher", "static", "recipes"])
def test_required_checks_fail_when_change_classification_fails(job, tmp_path):
    ci = load("ci.yml")
    definition = ci["jobs"][job]
    assert definition["if"] == ("${{ always() }}" if job == "recipes" else ALWAYS)
    guard = definition["steps"][0]
    assert "if" not in guard
    assert "continue-on-error" not in guard
    for result, code in (("failure", 1), ("skipped", 1), ("success", 0)):
        command = render(guard["run"], {"needs.changes.result": result})
        outcome = subprocess.run(
            ["bash", "-e", "-c", command],
            cwd=tmp_path,
            env={"PATH": os.environ["PATH"]},
            check=False,
        )
        assert outcome.returncode == code


def test_recipes_checks_both_results_before_combining_coverage():
    job = load("ci.yml")["jobs"]["recipes"]
    assert job["needs"] == ["changes", "recipe-shards", "recipes-e2e"]
    assert job["steps"][0]["run"] == 'test "${{ needs.changes.result }}" = success'
    assert job["steps"][1]["run"] == (
        'test "${{ needs.recipe-shards.result }}" = success\n'
        'test "${{ needs.recipes-e2e.result }}" = success\n'
    )
    download = next(
        s for s in job["steps"] if s.get("uses", "").startswith("actions/download-artifact@")
    )
    assert download["with"] == {"pattern": "coverage-recipes-*", "merge-multiple": True}
    report = step_named("ci.yml", "recipes", "Coverage of the recipes, the four shards combined")
    assert job["steps"].index(download) < job["steps"].index(report)
    assert report["run"].splitlines() == [
        """test "$(find . -maxdepth 1 -type f -name '.coverage.recipes-*' | wc -l)" -eq 4""",
        "uv run --frozen coverage combine",
        "uv run --frozen coverage report --fail-under=85",
    ]


def test_recipe_shards_split_one_suite_into_four_groups():
    job = load("ci.yml")["jobs"]["recipe-shards"]
    strategy = job["strategy"]
    assert strategy["fail-fast"] is False
    matrix = strategy["matrix"]
    assert matrix == {"group": [1, 2, 3, 4]}
    assert job["env"]["NEMAR_REQUIRE_RUNTIME"] == "1"
    assert job["env"]["NEMAR_REQUIRE_RELEASED_REPLAY"] == "1"
    shard = step_named("ci.yml", "recipe-shards", "Recipe tests, one shard of four")
    assert shard["run"] == (
        "uv run --frozen --group runtime --extra cpu pytest tests/recipes --cov=recipes --cov-report= "
        f"--splits {len(matrix['group'])} "
        "--group ${{ matrix.group }} --splitting-algorithm least_duration "
        "--durations-path tests/recipes/durations.json"
    )
    upload = next(
        s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert job["steps"].index(shard) < job["steps"].index(upload)
    assert upload["with"] == {
        "name": "coverage-recipes-${{ matrix.group }}",
        "path": ".coverage.recipes-${{ matrix.group }}",
        "include-hidden-files": True,
        "if-no-files-found": "error",
        "retention-days": 1,
    }


def test_recipe_shard_durations_map_node_ids_to_seconds():
    durations = json.loads((ROOT / "tests/recipes/durations.json").read_text(encoding="utf-8"))
    assert isinstance(durations, dict)
    assert durations
    for nodeid, seconds in durations.items():
        assert nodeid.startswith("tests/recipes/"), nodeid
        assert "::" in nodeid, nodeid
        assert type(seconds) in (float, int), nodeid
        assert math.isfinite(seconds), nodeid
        assert seconds >= 0, nodeid


# `static`: the former `images` and `deploy` jobs as one required check -------------------------------

# Every command line of the two jobs `static` replaced (their `run` scripts, comments dropped), by the
# group it belongs to. A command dropped from `static` would stop being checked on a pull request while
# the required check stayed green.
ACTIONLINT_INSTALL = (
    "set -euo pipefail",
    'cd "$RUNNER_TEMP"',
    'curl -fsSL -o actionlint.tar.gz "https://github.com/rhysd/actionlint/releases/download/'
    'v${ACTIONLINT_VERSION}/actionlint_${ACTIONLINT_VERSION}_linux_amd64.tar.gz"',
    'echo "${ACTIONLINT_SHA256}  actionlint.tar.gz" | sha256sum -c -',
    "tar -xzf actionlint.tar.gz actionlint",
    "sudo install -m 0755 actionlint /usr/local/bin/actionlint",
    "actionlint --version",
)
IMAGES_GROUP_COMMANDS = (
    *ACTIONLINT_INSTALL,
    "uv sync --frozen",
    "uv lock --check",
    "uv run pytest tests/images --cov=recipes --cov=scripts",
)
WORKFLOW_GROUP_COMMAND = (
    "uv run --frozen pytest tests/release/test_workflows.py tests/release/test_workflow_runs.py"
)
DEPLOY_GROUP_COMMANDS = (
    'echo "ref=$(python3 -c \'import json; print(json.load(open("tests/contract/'
    'nemar-cli-tapis-pin.json"))["ref"])\')" >> "$GITHUB_OUTPUT"',
    'echo "ref=$(python3 -c \'import json; print(json.load(open("tests/contract/'
    'nemar-cli-observation-pin.json"))["ref"])\')" >> "$GITHUB_OUTPUT"',
    "uv sync --frozen",
    "uv run python scripts/derive_tapis_schemas.py --check",
    "uv run python scripts/build_launcher_zip.py --check",
    "uv run python scripts/build_observer_zip.py --check",
    "uv run pytest tests/deploy tests/observer --cov=observer --cov-fail-under=85",
    "uv run --no-project --python 3.9 --with pytest --with jsonschema pytest tests/observer",
)


def test_static_runs_every_command_of_the_images_and_deploy_jobs_it_replaced():
    job = load("ci.yml")["jobs"]["static"]
    lines = run_lines({"steps": job["steps"][4:]})
    assert lines == [*IMAGES_GROUP_COMMANDS, WORKFLOW_GROUP_COMMAND, *DEPLOY_GROUP_COMMANDS]
    # both groups sync the lock, so a group that lost its sync would fail here and not in a run
    assert lines.count("uv sync --frozen") == 2


def test_static_is_one_job_named_static_that_nothing_can_skip_or_soften():
    job = load("ci.yml")["jobs"]["static"]
    assert set(job) == {
        "needs",
        "if",
        "runs-on",
        "env",
        "steps",
    }  # no `name`, `continue-on-error`, `timeout-minutes`
    assert job["needs"] == "changes"
    assert job["runs-on"] == "ubuntu-24.04"
    env = job["env"]
    # the five keys of the two jobs, by the group that reads them; the three switches that make a skipped
    # comparison a failure are "1", and the two checkout paths are the ones the steps below create
    assert env == {
        "NEMAR_REQUIRE_ACTIONLINT": "1",
        "NEMAR_REQUIRE_TAPIS_DRIFT": "1",
        "NEMAR_CLI_TAPIS_DIR": "${{ github.workspace }}/.nemar-cli-tapis",
        "NEMAR_REQUIRE_OBSERVATION_DRIFT": "1",
        "NEMAR_CLI_OBSERVATION_DIR": "${{ github.workspace }}/.nemar-cli-observation",
    }
    for step in job["steps"]:
        assert "continue-on-error" not in step, step.get("name")
        assert "||" not in step.get("run", ""), step.get("name")  # a `|| true` would hide a failure


def test_static_always_checks_hygiene_and_documentation():
    _, checkout, setup, docs, *_ = steps("ci.yml", "static")
    assert checkout["uses"].startswith("actions/checkout@")
    assert setup["uses"].startswith("astral-sh/setup-uv@")
    assert all("if" not in step for step in (checkout, setup, docs))
    assert docs["env"]["RECIPE_DOCS_CHANGED"] == "${{ needs.changes.outputs.recipe_docs }}"
    run = docs["run"]
    for path in (
        "tests/test_hygiene.py",
        "tests/deploy/test_tapis_docs.py",
        "tests/e2e/test_launch_runner_env.py::test_the_documented_start_line_is_the_one_tapisjob_app_uses",
        "tests/images/test_workflow.py::test_the_documented_signing_identity_is_the_workflows",
        "tests/images/test_workflow.py::test_the_size_gate_is_the_constant_the_docs_name",
        "tests/images/test_workflow.py::test_the_docs_say_both_flavors_publish_a_signed_sif_and_no_host_builds_one",
        "tests/images/test_workflow.py::test_the_docs_say_where_the_image_jobs_run",
    ):
        assert path in run.split('if [ "$RECIPE_DOCS_CHANGED" = true ]; then')[0].split()
    assert 'if [ "$RECIPE_DOCS_CHANGED" = true ]; then' in run
    assert "--group runtime --extra cpu pytest tests/recipes/test_decisions_size.py" in run
    assert "tests/recipes/test_dataquality.py::test_no_product_holds_the_retired_qc_summary" in run


def test_static_names_every_check_by_the_group_it_came_from_and_runs_the_deploy_group_after_a_failure():
    steps = load("ci.yml")["jobs"]["static"]["steps"]
    names = [s.get("name") for s in steps]
    assert names.count(DEPLOY_GROUP_START) == 1
    start = names.index(DEPLOY_GROUP_START)
    for step in steps[4:start]:
        condition = "${{ !cancelled() && (" + IMAGES_OR_WORKFLOWS_CHANGED + ") }}"
        if step.get("run", "").strip() == WORKFLOW_GROUP_COMMAND:
            condition = "${{ !cancelled() && needs.changes.outputs.workflows == 'true' }}"
        assert step["if"] == condition, step.get("name") or step.get("uses")
    # The deploy group still runs after an earlier failure, when there are deploy inputs.
    for step in steps[start:]:
        assert step["if"] == "${{ !cancelled() && " + DEPLOY_CHANGED + " }}", step["name"]
    # every step that checks something says which former job it came from
    checks = [s for s in steps[4:] if "pytest" in s.get("run", "") or "--check" in s.get("run", "")]
    assert len(checks) == 4
    for step in checks:
        assert step["name"].startswith(("images: ", "workflows: ", "deploy: ")), step["name"]
    assert [s["name"].split(":")[0] for s in checks] == ["images", "workflows", "deploy", "deploy"]
    assert steps.index(checks[1]) < start <= steps.index(checks[2])
    # the ids the two nemar-cli checkouts of the deploy group read their pins from
    assert [s.get("id") for s in steps if "id" in s] == ["pin", "observation-pin"]


@pytest.mark.parametrize("name", ["ci.yml", LINT])
def test_no_step_or_default_of_ci_or_lint_changes_the_shell_a_run_step_uses(name):
    # With no `shell` key a run step uses `bash -e {0}`, so a failing command in the middle of a script
    # fails the step. `shell: bash {0}` on a step, or `defaults: run: shell: bash {0}` on the workflow or
    # a job, drops `-e`: a failing `--check` script followed by a passing command would leave `static`
    # or `lint` green. Neither key may appear.
    document = load(name)
    assert not contains_key(document, "defaults"), name
    for key, job in document["jobs"].items():
        for step in job["steps"]:
            assert "shell" not in step, (name, key, step.get("name") or step.get("run"))


def test_ci_cancels_a_superseded_pull_request_run_and_never_a_push_run():
    concurrency = load("ci.yml")["concurrency"]
    assert concurrency == {
        "group": "ci-${{ github.event.pull_request.number || github.sha }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    pull = {"github.event_name": "pull_request", "github.event.pull_request.number": "7"}
    push = {"github.event_name": "push", "github.sha": "abc123"}
    assert render(concurrency["group"], {**pull, "github.sha": "abc123"}) == "ci-7"
    assert render(concurrency["cancel-in-progress"], pull) == "true"
    # a push run is its own group (pushes to dev and main never cancel each other) and is never canceled
    assert render(concurrency["group"], push) == "ci-abc123"
    assert render(concurrency["cancel-in-progress"], push) == "false"


def test_the_nemar_cli_advisories_are_a_workflow_of_their_own_that_never_fails():
    document = load(DRIFT)
    on = triggers(document)
    # no pull_request_target, workflow_run or schedule: only these three
    assert set(on) == {"pull_request", "push", "workflow_dispatch"}
    paths = on["pull_request"]["paths"]
    assert paths == [
        ".github/workflows/nemar-cli-drift.yml",
        "tests/contract/**",
        "launcher/schema/**",
        "runner/schema/**",
        "observer/schema/**",
        "tests/observer/fixtures/**",
        "deploy/tapis/**",
        "recipes/nemar_process/common/contract/**",
    ]
    for pattern in paths:  # a path that matches no file would never start the workflow
        files = ROOT.glob(pattern.removesuffix("/**") + "/**/*" if "**" in pattern else pattern)
        assert any(p.is_file() for p in files), pattern
    assert on["push"] == {"branches": ["dev"]}
    assert document["permissions"] == {"contents": "read"}
    assert document["name"] == "nemar-cli drift (advisory)"
    assert set(document["jobs"]) == {
        "nemar-cli-latest",
        "nemar-cli-observation-latest",
        "nemar-cli-tapis-latest",
        "nemar-cli-progress-latest",
        "nemar-cli-manifest-pin",
        "nemar-cli-runner-facts-latest",
    }
    for name, job in document["jobs"].items():
        assert job["continue-on-error"] is True, name
    assert not set(document["jobs"]) & set(load("ci.yml")["jobs"])


@pytest.mark.parametrize("name", [LINT, DRIFT])
def test_the_workflows_split_out_of_ci_use_only_pinned_actions_and_no_secret(name):
    known = set(re.findall(r"uses:\s+(\S+@[0-9a-f]{40})", text("ci.yml")))
    used = re.findall(r"uses:\s+(\S+@[0-9a-f]{40})", text(name))
    assert used
    assert set(used) <= known, name
    assert not re.findall(r"secrets\.[A-Za-z_]+", text(name)), name


# guards and what a bump may carry --------------------------------------------------------------


def test_the_two_workflows_that_push_to_their_own_trigger_skip_the_bots_commits():
    for name, job in (("auto-bump-dev.yml", "bump"), ("auto-tag.yml", "tag")):
        condition = " ".join(str(load(name)["jobs"][job]["if"]).split())
        assert GUARD in condition, name


def test_the_dev_job_also_skips_a_bump_commit_and_the_opt_out():
    condition = " ".join(str(load("auto-bump-dev.yml")["jobs"]["bump"]["if"]).split())
    assert "!startsWith(github.event.head_commit.message, 'chore: bump version to')" in condition
    assert "!contains(github.event.head_commit.message, '[skip-bump]')" in condition


def test_the_release_job_has_no_guard_but_the_author_so_a_strip_still_happens_for_any_message():
    condition = " ".join(str(load("auto-tag.yml")["jobs"]["tag"]["if"]).split())
    assert condition == GUARD


def test_no_workflow_pushes_commits_with_ci_skip_markers_to_dev_or_main():
    for name in EVERY:
        for job in load(name)["jobs"].values():
            commands = "\n".join(run_lines(job))
            if re.search(r"\bgit push\b.*(?:refs/heads/)?(?:dev|main)\b", commands):
                assert SKIP_MARKERS.search(commands) is None, name


def test_the_bot_jobs_commit_as_the_bot_and_never_force_a_push():
    for name, _ in BOT_JOBS:
        body = text(name)
        assert 'git config user.email "' + BOT_EMAIL + '"' in body, name
        assert 'git config user.name "nemar-bot"' in body, name
        pushes = [line for line in body.splitlines() if re.search(r"\bgit push\b", line)]
        assert pushes, name
        for line in pushes:
            assert not re.search(r"\s(-f|--force\S*|\+\S+)(\s|$)", line), line


def test_the_release_creates_a_tag_before_the_release_and_attaches_nothing():
    names = [s.get("name") for s in steps("auto-tag.yml", "tag")]
    assert names.index("Strip the -devN suffix and push it to main") < names.index(
        "Tag the release commit"
    )
    assert names.index("Tag the release commit") < names.index(RELEASE_STEP)
    run = step_named("auto-tag.yml", "tag", "Tag the release commit")["run"]
    assert 'git tag -a "v$RELEASE"' in run
    release = step_named("auto-tag.yml", "tag", RELEASE_STEP)["run"]
    assert "gh release view" in release  # a re-run creates a release that is missing, once
    assert "--verify-tag" in release
    assert "--generate-notes" in release
    assert "--clobber" not in release
    assert "gh release upload" not in text("auto-tag.yml")


def test_the_bot_pushes_the_source_tag_and_keeps_artifact_tags_in_their_own_steps():
    run = step_named("auto-tag.yml", "tag", "Tag the release commit")["run"]
    assert 'git push origin "refs/tags/v$RELEASE"' in run
    for name in ("auto-tag.yml", "sync-dev.yml"):
        commands = "\n".join(
            s.get("run", "")
            for j in load(name)["jobs"].values()
            for s in j["steps"]
            if s.get("name") != IMAGE_TAG_STEP
        )
        assert "image-nemar-python-v" not in commands
        assert "nemar-launch-v" not in commands
    assert "nemar-launch-v" not in step_named("auto-tag.yml", "tag", IMAGE_TAG_STEP)["run"]


def test_the_image_tag_step_runs_unconditionally_after_the_source_release_with_the_bot_token():
    job_steps = steps("auto-tag.yml", "tag")
    names = [step.get("name") for step in job_steps]
    assert IMAGE_TAG_STEP in names
    assert names.index(RELEASE_STEP) < names.index(IMAGE_TAG_STEP)
    assert "if" not in step_named("auto-tag.yml", "tag", IMAGE_TAG_STEP)
    assert job_steps[0]["with"]["token"] == "${{ secrets.AUTO_TAG_PAT }}"
    assert job_steps[0]["with"].get("persist-credentials", True) is True


@pytest.fixture
def image_tag_release(tmp_path) -> tuple[World, str, Path]:
    world = World(tmp_path)
    release_commit = world.commit("main", version="0.2.0")
    world.remote("tag", "-a", "v0.2.0", release_commit, "-m", "Release v0.2.0")
    world.commit("main", text="main moved after v0.2.0\n")
    return world, release_commit, world.clone("main")


def test_the_bot_pushes_an_annotated_image_tag_on_the_source_tag_commit(image_tag_release):
    world, release_commit, checkout = image_tag_release
    tag = "refs/tags/image-nemar-python-v0.2.0"
    outcome = run_steps(load("auto-tag.yml"), "tag", checkout, {}, world.env())
    assert outcome.failed is None, outcome.log
    assert outcome.ran(IMAGE_TAG_STEP)
    assert world.remote("cat-file", "-t", tag) == "tag"
    assert world.remote("rev-parse", f"{tag}^{{commit}}") == release_commit
    assert (
        world.remote("for-each-ref", "--format=%(contents:subject)", tag) == "Image release v0.2.0"
    )
    assert world.gh_calls()[-1].startswith("release create v0.2.0 --verify-tag ")


def test_an_existing_image_tag_on_the_release_commit_is_left_alone(image_tag_release):
    world, release_commit, checkout = image_tag_release
    tag = "image-nemar-python-v0.2.0"
    world.remote("tag", "-a", tag, release_commit, "-m", "Existing image release")
    existing = world.remote("rev-parse", f"refs/tags/{tag}")
    outcome = run_steps(load("auto-tag.yml"), "tag", checkout, {}, world.env())
    assert outcome.failed is None, outcome.log
    assert outcome.ran(IMAGE_TAG_STEP)
    assert world.remote("rev-parse", f"refs/tags/{tag}") == existing
    assert not world.git("tag", "--list", tag, cwd=checkout)


def test_an_existing_image_tag_on_another_commit_fails_without_moving_it(image_tag_release):
    world, _, checkout = image_tag_release
    tag = "image-nemar-python-v0.2.0"
    other_commit = world.remote("rev-parse", "main")
    world.remote("tag", tag, other_commit)
    outcome = run_steps(load("auto-tag.yml"), "tag", checkout, {}, world.env())
    assert outcome.failed is not None, outcome.log
    assert outcome.failed.name == IMAGE_TAG_STEP
    assert f"{tag} points to {other_commit}, but v0.2.0 points to" in outcome.failed.output
    assert world.remote("rev-parse", f"refs/tags/{tag}") == other_commit


def test_the_sync_checks_the_tag_name_again_and_never_creates_dev():
    guard = step_named("sync-dev.yml", "sync", "Check the tag, and that dev exists")["run"]
    assert "^v[0-9]+\\.[0-9]+\\.[0-9]+$" in guard
    assert "git merge-base --is-ancestor" in guard
    body = text("sync-dev.yml")
    assert "push origin dev" in body
    assert "push origin main" not in body
    assert "refs/heads/dev" not in body  # nothing here can create the branch


def test_the_sync_and_the_dev_bump_do_not_share_a_concurrency_group():
    # a waiting run is replaced by a newer one in its group: a sync must not be replaced by a bump
    groups = {
        n: load(n)["jobs"][j]["concurrency"]["group"]
        for n, j in (
            ("auto-bump-dev.yml", "bump"),
            ("sync-dev.yml", "sync"),
            ("auto-tag.yml", "tag"),
        )
    }
    assert len(set(groups.values())) == 3
    for name, job in BOT_JOBS:
        assert load(name)["jobs"][job]["concurrency"]["cancel-in-progress"] is False
        assert "concurrency" not in load(name)  # on the job, so a skipped run takes no slot


def test_the_bump_script_is_the_only_writer_of_the_version():
    for name in NEW:
        body = text(name)
        assert "sed -i" not in body, name
        assert "uv lock" not in body.replace("uv lock --check", ""), name
    for name, _ in BOT_JOBS:
        assert "scripts/bump_version.py" in text(name)


# lint ------------------------------------------------------------------------------------------


def test_actionlint_passes_on_every_workflow():
    binary = os.environ.get("ACTIONLINT") or shutil.which("actionlint")
    if binary is None:
        if os.environ.get("NEMAR_REQUIRE_ACTIONLINT") == "1":
            pytest.fail("actionlint is required here and is not on PATH")
        pytest.skip("actionlint is not on PATH; CI installs a pinned release and requires it")
    done = subprocess.run(
        [binary, "-color=false", *[str(WORKFLOWS / n) for n in EVERY]],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_ci_is_one_of_the_linted_workflows():
    assert CI_WORKFLOW.name in EVERY
    assert set(NEW) <= set(EVERY)


def test_the_validator_runs_the_base_branchs_copy_of_the_checker():
    job = load("bump-validator.yml")["jobs"]["bump-validator"]
    commands = "\n".join(s.get("run", "") for s in job["steps"])
    assert 'git show "origin/$BASE_REF:scripts/bump_version.py"' in commands
    assert "python3 scripts/bump_version.py" not in commands  # never the pull request's own
    assert commands.count('python3 "$RUNNER_TEMP/bump_version.py"') == 2


def test_the_bot_head_job_holds_no_token_and_no_write():
    job = load("auto-tag.yml")["jobs"]["bot-head"]
    assert "permissions" not in job  # the workflow's contents: read
    assert "environment" not in job
    assert "secrets" not in str(job)
    assert job["steps"][0]["with"]["persist-credentials"] is False
    condition = " ".join(str(job["if"]).split())
    assert condition == GUARD.replace("!=", "==")


def codeowners_rules(text: str) -> list[tuple[str, list[str]]]:
    """The CODEOWNERS rules in file order, as (pattern, owners); comments and blank lines dropped."""
    rules = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            pattern, *owners = line.split()
            rules.append((pattern, owners))
    return rules


def codeowners_segments_match(pattern: list[str], path: list[str]) -> bool:
    """Segment by segment: `**` takes zero or more segments, anything else one segment (fnmatch)."""
    if not pattern:
        return not path
    if pattern[0] == "**":
        return any(codeowners_segments_match(pattern[1:], path[i:]) for i in range(len(path) + 1))
    return (
        bool(path)
        and fnmatch.fnmatchcase(path[0], pattern[0])
        and codeowners_segments_match(pattern[1:], path[1:])
    )


def codeowners_pattern_covers(pattern: str, path: str) -> bool:
    """Whether a CODEOWNERS pattern covers a repository path (no leading slash), GitHub CODEOWNERS style.

    A pattern with a leading or inner `/` is anchored at the root, one without matches at any depth; a
    trailing `/` covers what is inside the directory; a matched directory covers everything under it,
    except that a last segment of a bare `*` (`docs/*`) covers only the files directly in the directory;
    `**` matches zero or more directories.
    """
    anchored = pattern.startswith("/") or "/" in pattern.rstrip("/")
    segments = pattern.strip("/").split("/")
    if not anchored:
        segments = ["**", *segments]
    directory_only = pattern.endswith("/")
    direct_files_only = segments[-1] == "*"
    parts = path.split("/")
    for end in range(1, len(parts) + 1):
        if not codeowners_segments_match(segments, parts[:end]):
            continue
        if end == len(parts) and not directory_only:
            return True  # the path itself
        if end < len(parts) and not direct_files_only:
            return True  # a directory above the path
    return False


def owners_of(path: str, text: str) -> list[str]:
    """The owners of `path`: those of the LAST rule that covers it, as GitHub reads the file."""
    found: list[str] = []
    for pattern, owners in codeowners_rules(text):
        if codeowners_pattern_covers(pattern, path):
            found = owners
    return found


PROTECTED_BY_CODE_OWNERS = (
    # the scripts and workflows the bot runs with its token
    ".github/workflows/auto-tag.yml",
    ".github/CODEOWNERS",
    "scripts/bump_version.py",
    "scripts/sync_dev_merge.py",
    # what a runner bundle builds and installs
    "scripts/build_runner_bundle.py",
    "deploy/runner/boot.py",
    "deploy/runner/nemar-runner.service",
    "runner/nemar_runner/install.py",
)


@pytest.mark.parametrize("path", PROTECTED_BY_CODE_OWNERS)
def test_the_last_codeowners_rule_for_each_protected_path_names_the_admins(path):
    owners = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert (ROOT / path).exists(), path
    assert owners_of(path, owners) == ["@nemarOrg/admins"], path


def test_a_later_codeowners_rule_overrides_an_earlier_one():
    owners = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    mutated = owners + "/runner/ @someone\n"
    assert owners_of("runner/nemar_runner/install.py", mutated) == ["@someone"]
    assert owners_of("runner/nemar_runner/install.py", owners + "* @someone\n") == ["@someone"]
    assert owners_of("deploy/runner/boot.py", owners + "boot.py @someone\n") == ["@someone"]
    assert owners_of("scripts/bump_version.py", owners + "/runner/ @someone\n") == [
        "@nemarOrg/admins"
    ]
    # GitHub's `docs/*` covers the files directly in docs/ only, and `/**/` zero or more directories
    flat = owners.replace("/deploy/runner/ @nemarOrg/admins", "/deploy/* @nemarOrg/admins")
    assert flat != owners
    assert owners_of("deploy/runner/boot.py", flat) == []
    assert owners_of("deploy/x.py", "/deploy/* @a\n") == ["@a"]
    assert owners_of("runner/install.py", "/runner/**/install.py @a\n") == ["@a"]
    assert owners_of("runner/nemar_runner/install.py", "/runner/**/install.py @a\n") == ["@a"]
    assert owners_of("deploy/runner/boot.py", "* @a\n") == ["@a"]


def test_the_dev_bump_checks_out_the_pushed_commit_and_pushes_it_to_dev():
    checkout = steps("auto-bump-dev.yml", "bump")[0]
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    run = step_named("auto-bump-dev.yml", "bump", "Bump dev to the next -devN")["run"]
    assert "git push origin HEAD:refs/heads/dev" in run
    assert 'git ls-remote --tags origin "refs/tags/v$base"' in run


def test_the_sync_merge_goes_through_the_version_only_resolver():
    run = step_named("sync-dev.yml", "sync", "Merge main into dev")["run"]
    assert 'python3 scripts/sync_dev_merge.py "chore: sync dev with main after $TAG"' in run
    assert "git merge" not in run
