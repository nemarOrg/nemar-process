"""The advisory jobs of ``nemar-cli-drift.yml`` that compare a pin with nemar-cli's ``dev``: their
shell logic, run with a stand-in ``gh``.

Each job warns, without failing, when a file it watches differs between the pinned commit and
``dev``. The one real hazard is silence of the wrong kind: when a request fails or a tree comes back
truncated the job must SAY it could not compare, never "unchanged". The scripts are taken from the
workflow itself and run with ``bash``; ``gh`` is a stand-in executable on ``PATH`` (the GitHub API is
outside this repository) that answers with one tree per ref.
"""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import tapis_support as ts
import yaml

WORKFLOW = yaml.safe_load(
    (ts.ROOT / ".github" / "workflows" / "nemar-cli-drift.yml").read_text(encoding="utf-8")
)
CONTRACT = ts.ROOT / "tests" / "contract"


def sources(value: object) -> list[str]:
    """Every file of nemar-cli that a pin says is copied here: its ``source`` entries, at any depth."""
    if isinstance(value, dict):
        own = [value["source"]] if "source" in value else []
        return own + [path for item in value.values() for path in sources(item)]
    if isinstance(value, list):
        return [path for item in value for path in sources(item)]
    return []


def pin(name: str) -> dict:
    return json.loads((CONTRACT / name).read_text(encoding="utf-8"))


# Each job, its pin, and the files it watches: every copy the pin names, so that a pattern that misses
# one fails here, and the modules that a job watches and that nothing is copied from.
JOBS = {
    "nemar-cli-observation-latest": (
        "nemar-cli-observation-pin.json",
        sources(pin("nemar-cli-observation-pin.json")),
    ),
    "nemar-cli-tapis-latest": (
        "nemar-cli-tapis-pin.json",
        # this pin copies nothing: it names the files the agreement test reads
        [
            *pin("nemar-cli-tapis-pin.json")["files"].values(),
            "backend/src/services/tapis/errors.ts",
        ],
    ),
    "nemar-cli-progress-latest": (
        "nemar-cli-progress-pin.json",
        [
            *sources(pin("nemar-cli-progress-pin.json")),
            *sources(pin("nemar-cli-runner-pin.json")),  # pinned at the same commit
            "shared/contract/compute-progress.ts",
            "shared/compute-checkpoints.ts",
            "shared/compute-recipes.ts",
            "shared/compute-naming.ts",
            "shared/contract/plugin-manifest.ts",
        ],
    ),
}
EACH_JOB = pytest.mark.parametrize("name", JOBS)
EACH_FILE = pytest.mark.parametrize(
    ("name", "watched"), [(name, path) for name, (_, paths) in JOBS.items() for path in paths]
)
# near misses of the patterns, which no job watches
UNWATCHED = ("README.md", "shared/contract/compute.tsx", "shared/contract/compute-progress.tsx")


def test_the_watched_files_are_read_from_the_pins():
    counts = {name: len(set(paths)) for name, (_, paths) in JOBS.items()}
    assert counts == {
        "nemar-cli-observation-latest": 3,
        "nemar-cli-tapis-latest": 4,
        "nemar-cli-progress-latest": 26,
    }


def script(name: str) -> str:
    (step,) = [s for s in WORKFLOW["jobs"][name]["steps"] if "run" in s]
    return step["run"]


def pinned_ref(name: str) -> str:
    return pin(JOBS[name][0])["ref"]


def tree_of(name: str) -> dict[str, str]:
    return dict.fromkeys((*JOBS[name][1], *UNWATCHED), "a" * 40)


def run_job(
    tmp_path: Path,
    name: str,
    pinned: dict[str, str] | None,
    dev: dict[str, str] | None,
    *,
    truncated: str = "",
):
    """Run the job's script with a ``gh`` that answers with the tree of each ref (path to blob), or
    fails for a ref whose tree is None the way the API does."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ref = pinned_ref(name)
    for rev, blobs in ((ref, pinned), ("dev", dev)):
        if blobs is not None:
            entries = [{"path": p, "type": "blob", "sha": sha} for p, sha in blobs.items()]
            entries.append({"path": "shared", "type": "tree", "sha": rev})
            (tmp_path / rev).write_text(
                json.dumps({"truncated": truncated == rev, "tree": entries}), encoding="utf-8"
            )
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'case "$1 $2" in\n'
        f'  "api repos/nemarOrg/nemar-cli/git/trees/{ref}?recursive=1") cat "{tmp_path}/{ref}" ;;\n'
        f'  "api repos/nemarOrg/nemar-cli/git/trees/dev?recursive=1") cat "{tmp_path}/dev" ;;\n'
        "  *) false ;;\n"
        "esac || { echo 'gh: Not Found (HTTP 404)' >&2; exit 1; }\n",
        encoding="utf-8",
    )
    gh.chmod(gh.stat().st_mode | stat.S_IXUSR)
    # The scripts run python3, which is this interpreter.
    (bin_dir / "python3").symlink_to(sys.executable)
    done = subprocess.run(
        ["bash", "-e", "-c", script(name)],
        cwd=str(ts.ROOT),
        capture_output=True,
        text=True,
        env={
            **WORKFLOW["env"],
            "PATH": "{}:/usr/bin:/bin".format(bin_dir),
            "HOME": str(tmp_path),
        },
        check=False,
    )
    assert done.returncode == 0, done.stderr  # advisory, whatever it found
    return done.stdout


def says_it_could_not_compare(said: str, name: str) -> bool:
    return (
        "::warning" in said
        and "could not be compared" in said
        and pinned_ref(name)[:12] in said
        and "unchanged" not in said
    )


@EACH_JOB
def test_the_same_blobs_are_unchanged_whatever_else_moved(tmp_path, name):
    pinned = tree_of(name)
    dev = pinned | dict.fromkeys(UNWATCHED, "b" * 40) | {"elsewhere.ts": "c" * 40}
    said = run_job(tmp_path, name, pinned, dev)
    assert "unchanged since the pin" in said
    assert "::warning" not in said


@EACH_FILE
@pytest.mark.parametrize("change", ["edited", "missing on dev", "missing at the pin"])
def test_a_watched_file_that_differs_is_a_warning_naming_it_alone(tmp_path, name, watched, change):
    pinned = tree_of(name)
    dev = pinned | {"README.md": "b" * 40}
    if change == "edited":
        dev[watched] = "b" * 40
    elif change == "missing on dev":
        del dev[watched]
    else:
        del pinned[watched]
    said = run_job(tmp_path, name, pinned, dev)
    assert "moved past the pin" in said
    assert f"Changed since {pinned_ref(name)[:12]}: {watched} . " in said
    assert "unchanged" not in said


@EACH_JOB
@pytest.mark.parametrize("failed", ["pin", "dev"])
def test_a_failed_request_is_said_and_never_reported_as_unchanged(tmp_path, name, failed):
    tree = tree_of(name)
    said = run_job(
        tmp_path, name, None if failed == "pin" else tree, None if failed == "dev" else tree
    )
    assert says_it_could_not_compare(said, name), said


@EACH_JOB
@pytest.mark.parametrize("truncated", ["pin", "dev"])
def test_a_truncated_tree_is_said_and_never_reported_as_unchanged(tmp_path, name, truncated):
    tree = tree_of(name)
    rev = pinned_ref(name) if truncated == "pin" else "dev"
    said = run_job(tmp_path, name, tree, tree, truncated=rev)
    assert says_it_could_not_compare(said, name), said


@EACH_JOB
def test_a_pin_with_no_watched_file_is_said_and_never_reported_as_unchanged(tmp_path, name):
    other = {"README.md": "a" * 40}
    said = run_job(tmp_path, name, other, other)
    assert says_it_could_not_compare(said, name), said


@EACH_JOB
def test_the_job_stays_advisory_read_only_and_pinned(name):
    spec = WORKFLOW["jobs"][name]
    assert spec["continue-on-error"] is True
    assert WORKFLOW["permissions"] == {"contents": "read"}
    (checkout,) = [s for s in spec["steps"] if "uses" in s]
    assert len(checkout["uses"].split("@")[1]) == 40
    # Values reach the script as shell variables, never as ${{ }} text pasted into it.
    assert "${{" not in script(name) + WORKFLOW["env"]["CHANGED_ON_DEV"]
    assert spec["env"] == {"GH_TOKEN": "${{ github.token }}"}


def test_no_job_reads_the_compare_api_or_names_a_retired_branch():
    """The compare API lists at most 300 files, so a change past them read as "unchanged"."""
    text = yaml.safe_dump(WORKFLOW)
    assert "/compare/" not in text
    assert "epic" not in text
