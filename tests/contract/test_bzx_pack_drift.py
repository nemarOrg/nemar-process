"""The ``.bzx`` packing rule's vectors must not drift from nemar-cli's (nemar-cli ADR 0176 decision 6).

nemar-cli writes NEMAR's one packing rule (``shared/contract/bzx-pack.ts``) with its vectors
(``shared/contract/bzx-pack-vectors.json``) and their fixtures (``shared/contract/bzx-pack-fixtures/``).
nemar-process copies the vectors and the fixtures byte for byte into ``tests/contract/``, pinned by
digest in the ``bzx_pack`` entry of ``tests/contract/nemar-cli-progress-pin.json``, at that pin's one
nemar-cli commit; ``tests/recipes/test_bzx_pack.py`` replays them against ``common/bzx.py``, and the
view-digest vectors its reader replays are the pin's own ``view_digest_vectors``
(``tests/contract/test_progress_drift.py``).

* The copies are the pinned bytes, and every fixture a vector names is pinned with the digest the
  vector states: no checkout needed, always runs.
* The copies are nemar-cli's files at the pinned commit (``git show <ref>:<path>``), and the pin lists
  every fixture nemar-cli has there, when a checkout is available (``NEMAR_CLI_PROGRESS_DIR``, else
  ``NEMAR_CLI_DIR``, else a ``nemar-cli`` directory beside this checkout or its worktree directory).
  Locally, without one, it skips with a loud message; under ``NEMAR_REQUIRE_PROGRESS_DRIFT=1`` or
  ``NEMAR_REQUIRE_DRIFT=1`` the skip is a failure (CI checks out exactly the pinned commit, the
  progress contract's checkout).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import NoReturn

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROGRESS_PIN = json.loads((ROOT / "tests" / "contract" / "nemar-cli-progress-pin.json").read_text())
LAUNCH_PIN = json.loads((ROOT / "tests" / "contract" / "nemar-cli-pin.json").read_text())
PIN = PROGRESS_PIN["bzx_pack"]
REF = PROGRESS_PIN["ref"]
VECTORS = PIN["vectors"]
FIXTURES = PIN["fixtures"]
FIXTURES_DIRECTORY = "shared/contract/bzx-pack-fixtures"
REQUIRE = "1" in (
    os.environ.get("NEMAR_REQUIRE_PROGRESS_DRIFT"),
    os.environ.get("NEMAR_REQUIRE_DRIFT"),
)


def nemar_cli_checkout() -> Path | None:
    given = os.environ.get("NEMAR_CLI_PROGRESS_DIR") or os.environ.get("NEMAR_CLI_DIR")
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


def git(*arguments: str) -> bytes:
    """``git -C <checkout> <arguments>`` at the pinned commit, or skip (locally) or fail (where
    required) loudly when there is no checkout or it lacks the commit."""
    checkout = nemar_cli_checkout()
    if checkout is None:
        not_run(
            "DRIFT CHECK NOT RUN: no nemar-cli checkout found. Set NEMAR_CLI_PROGRESS_DIR to one "
            "that contains commit {}.".format(REF[:12])
        )
    done = subprocess.run(
        ["git", "-C", str(checkout), *arguments], capture_output=True, check=False
    )
    if done.returncode != 0:
        not_run(
            "DRIFT CHECK NOT RUN: {} has no commit {} (fetch it, or bump the pin).".format(
                checkout.name, REF[:12]
            )
        )
    return done.stdout


def test_the_vectors_are_pinned_at_the_progress_pins_one_commit():
    """One nemar-cli pin (docs/contracts.md): the entry names no commit, checkout or requirement of its
    own, and the launch pin holds no second entry for it."""
    assert re.fullmatch(r"[0-9a-f]{40}", REF)
    assert "ref" not in PIN
    assert "view_digest" not in PIN
    assert "bzx_pack" not in LAUNCH_PIN
    assert VECTORS["source"] == "shared/contract/bzx-pack-vectors.json"
    assert VECTORS["copy"] == "tests/contract/bzx-pack-vectors.json"


def test_the_copies_are_the_pinned_bytes():
    data = (ROOT / VECTORS["copy"]).read_bytes()
    assert len(data) == VECTORS["bytes"]
    assert hashlib.sha256(data).hexdigest() == VECTORS["sha256"]
    for fixture in FIXTURES:
        copy = (ROOT / fixture["copy"]).read_bytes()
        assert hashlib.sha256(copy).hexdigest() == fixture["sha256"], fixture["copy"]
        assert Path(fixture["copy"]).name == Path(fixture["source"]).name
        assert fixture["source"].startswith(FIXTURES_DIRECTORY + "/")


def test_the_packer_states_the_vectors_it_reproduces():
    """The packing rule's version a signal's record states is the digest of the vectors copied here."""
    import importlib.util

    if importlib.util.find_spec("nemar_process") is None:
        pytest.skip("the recipes are not importable here")
    from nemar_process.common import bzx

    assert VECTORS["sha256"] == bzx.VECTORS_SHA256


def test_every_fixture_a_vector_names_is_pinned_with_the_vectors_digest():
    vectors = json.loads((ROOT / VECTORS["copy"]).read_text(encoding="utf-8"))
    pinned = {Path(fixture["copy"]).name: fixture["sha256"] for fixture in FIXTURES}
    named = {
        Path(vector["fixture"]).name: vector["fixture_sha256"] for vector in vectors["vectors"]
    }
    assert named == pinned
    copied = sorted(
        path.name for path in (ROOT / "tests" / "contract" / "bzx-pack-fixtures").iterdir()
    )
    assert copied == sorted(pinned)


def test_the_copies_match_nemar_cli_at_the_pinned_ref():
    theirs = git("show", "{}:{}".format(REF, VECTORS["source"]))
    assert hashlib.sha256(theirs).hexdigest() == VECTORS["sha256"]
    assert (ROOT / VECTORS["copy"]).read_bytes() == theirs
    for fixture in FIXTURES:
        source = git("show", "{}:{}".format(REF, fixture["source"]))
        assert (ROOT / fixture["copy"]).read_bytes() == source, fixture["source"]


def test_the_view_digest_vectors_the_reader_replays_are_the_progress_pins_copy():
    """The I-JSON refusals ``tests/recipes/test_bzx_pack.py`` replays against the packer's reader are
    the copy the same pin holds as ``view_digest_vectors``, which ``test_progress_drift.py`` compares
    with nemar-cli at the same commit."""
    entry = PROGRESS_PIN["view_digest_vectors"]
    assert entry["copy"] == "tests/contract/neuroschema-views/view-digest.v1.json"
    data = (ROOT / entry["copy"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]


def test_the_pin_lists_every_fixture_nemar_cli_has_at_the_pinned_ref():
    listed = git("ls-tree", "--name-only", REF, FIXTURES_DIRECTORY + "/").decode("utf-8")
    assert sorted(listed.split()) == sorted(fixture["source"] for fixture in FIXTURES)
