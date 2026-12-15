"""The runner-fact lists the recipes vendor must not drift from nemar-cli's.

nemar-cli's ``shared/contract/derivative-public-view.ts`` (card D6 of the derivative-store-direct plan)
names the product file that holds a job's runner facts (``PRIVATE_FILES``) and the JSON members and
table columns that state one (``RUNNER_FACT_KEYS``, ``RUNNER_FACT_PARENTED``, ``RUNNER_FACT_COLUMNS``).
The recipes copy the four lists into ``recipes/nemar_process/common/contract/runner-facts.json``
(``common/runner_facts.py`` reads it), pinned in ``tests/contract/nemar-cli-runner-facts-pin.json``.
The source is TypeScript, so the copy is what bun prints for the four lists: ``JSON.stringify`` with
two-space indentation and a final newline.

* The copy is the pinned bytes: no checkout needed, always runs.
* The copy is what bun prints for nemar-cli's module at the pinned commit (``git show <ref>:<path>``,
  run by bun from a temporary directory: the module imports nothing), when a checkout is available
  (``NEMAR_CLI_RUNNER_FACTS_DIR``, else ``NEMAR_CLI_DIR``, else a ``nemar-cli`` directory beside this
  checkout or its worktree directory) and bun is on ``PATH``. Locally, without them, it skips with a
  loud message; under ``NEMAR_REQUIRE_RUNNER_FACTS_DRIFT=1`` or ``NEMAR_REQUIRE_DRIFT=1`` the skip is a
  failure (CI checks out exactly the pinned commit).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NoReturn

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIN = json.loads((ROOT / "tests" / "contract" / "nemar-cli-runner-facts-pin.json").read_text())
LISTS = PIN["lists"]
COPY = ROOT / LISTS["copy"]
REQUIRE = "1" in (
    os.environ.get("NEMAR_REQUIRE_RUNNER_FACTS_DRIFT"),
    os.environ.get("NEMAR_REQUIRE_DRIFT"),
)


def nemar_cli_checkout() -> Path | None:
    given = os.environ.get("NEMAR_CLI_RUNNER_FACTS_DIR") or os.environ.get("NEMAR_CLI_DIR")
    candidates = (
        [Path(given)] if given else [ROOT.parent / "nemar-cli", ROOT.parent.parent / "nemar-cli"]
    )
    for candidate in candidates:
        if (candidate / ".git").exists():
            return candidate
    return None


def not_run(message: str) -> NoReturn:
    """The drift check could not run: a failure where it is required, a loud skip elsewhere."""
    if REQUIRE:
        pytest.fail(message)
    pytest.skip(message)


def at_ref(path: str) -> bytes:
    """A file of nemar-cli at the pinned commit, or skip (locally) or fail (where required) loudly."""
    checkout = nemar_cli_checkout()
    if checkout is None:
        not_run(
            "DRIFT CHECK NOT RUN: no nemar-cli checkout found. Set NEMAR_CLI_RUNNER_FACTS_DIR to one "
            "that contains commit {}.".format(PIN["ref"][:12])
        )
    shown = subprocess.run(
        ["git", "-C", str(checkout), "show", "{}:{}".format(PIN["ref"], path)],
        capture_output=True,
        check=False,
    )
    if shown.returncode != 0:
        not_run(
            "DRIFT CHECK NOT RUN: {} has no commit {} (fetch it, or bump the pin).".format(
                checkout.name, PIN["ref"][:12]
            )
        )
    return shown.stdout


def printed_by_bun(module: bytes) -> bytes:
    """What bun prints for the four lists of ``module``, run from a temporary directory."""
    bun = shutil.which("bun")
    if bun is None:
        not_run("DRIFT CHECK NOT RUN: bun is not on PATH.")
    names = ", ".join("{0}: m.{0}".format(name) for name in LISTS["names"])
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "derivative-public-view.ts"
        source.write_bytes(module)
        script = 'import * as m from "{}"; console.log(JSON.stringify({{{}}}, null, 2));'.format(
            source.as_posix(), names
        )
        done = subprocess.run(
            [bun, "--no-install", "-e", script],
            capture_output=True,
            check=False,
            cwd=directory,
        )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-2000:]
    return done.stdout


def test_the_pin_names_a_full_commit_and_the_copy():
    assert re.fullmatch(r"[0-9a-f]{40}", PIN["ref"])
    assert PIN["repository"] == "nemarOrg/nemar-cli"
    assert LISTS["source"] == "shared/contract/derivative-public-view.ts"
    assert LISTS["copy"] == "recipes/nemar_process/common/contract/runner-facts.json"
    assert LISTS["names"] == [
        "PRIVATE_FILES",
        "RUNNER_FACT_KEYS",
        "RUNNER_FACT_PARENTED",
        "RUNNER_FACT_COLUMNS",
    ]


def test_the_copy_is_the_pinned_bytes():
    data = COPY.read_bytes()
    assert len(data) == LISTS["bytes"]
    assert hashlib.sha256(data).hexdigest() == LISTS["sha256"]


def test_the_copy_holds_the_four_lists_and_nothing_else():
    found = json.loads(COPY.read_text(encoding="utf-8"))
    assert list(found) == LISTS["names"]
    assert found["PRIVATE_FILES"] == ["_runner.json"]
    assert all(set(entry) == {"parent", "member"} for entry in found["RUNNER_FACT_PARENTED"])


def test_the_copy_is_what_nemar_clis_lists_print_at_the_pinned_ref():
    assert COPY.read_bytes() == printed_by_bun(at_ref(LISTS["source"]))


def test_the_recipes_read_the_copy():
    from nemar_process.common import runner_facts

    found = json.loads(COPY.read_text(encoding="utf-8"))
    assert frozenset(found["RUNNER_FACT_KEYS"]) == runner_facts.RUNNER_FACT_KEYS
    assert {
        (entry["parent"], entry["member"]) for entry in found["RUNNER_FACT_PARENTED"]
    } == runner_facts.RUNNER_FACT_PARENTED
    assert frozenset(found["RUNNER_FACT_COLUMNS"]) == runner_facts.RUNNER_FACT_COLUMNS
    assert tuple(found["PRIVATE_FILES"]) == runner_facts.PRIVATE_FILES
    assert runner_facts.path("nemarica").endswith(runner_facts.PRIVATE_FILES[0])
