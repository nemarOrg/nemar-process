"""The pipeline manifest schema and vectors are copied byte for byte from nemar-cli."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIN = json.loads((ROOT / "tests/contract/nemar-cli-manifest-pin.json").read_bytes())


@pytest.mark.parametrize("name", PIN["copies"])
def test_the_manifest_copy_matches_its_pin(name):
    entry = PIN["copies"][name]
    data = (ROOT / entry["copy"]).read_bytes()
    assert len(data) == entry["bytes"], entry["copy"]
    assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["copy"]


@pytest.mark.parametrize("name", PIN["copies"])
def test_the_manifest_copy_matches_nemar_cli(name):
    entry = PIN["copies"][name]
    given = os.environ.get("NEMAR_CLI_MANIFEST_DIR") or os.environ.get("NEMAR_CLI_DIR")
    candidates = (
        [Path(given)] if given else [ROOT.parent / "nemar-cli", ROOT.parent.parent / "nemar-cli"]
    )
    for checkout in candidates:
        if (checkout / ".git").exists():
            shown = subprocess.run(
                ["git", "-C", str(checkout), "show", f"{PIN['ref']}:{entry['source']}"],
                capture_output=True,
                check=False,
            )
            if shown.returncode == 0:
                assert (ROOT / entry["copy"]).read_bytes() == shown.stdout, entry["copy"]
                return
    message = f"Set NEMAR_CLI_MANIFEST_DIR to a checkout with commit {PIN['ref']}."
    if "1" in (
        os.environ.get("NEMAR_REQUIRE_MANIFEST_DRIFT"),
        os.environ.get("NEMAR_REQUIRE_DRIFT"),
    ):
        pytest.fail(message)
    pytest.skip(message)
