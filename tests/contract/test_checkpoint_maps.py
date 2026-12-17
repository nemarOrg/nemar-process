"""Each recipe declares a complete map under the pipeline manifest contract.

Since 0.10.78, nemar-cli reads the map from the image's manifest. The pinned progress
vectors still exercise the launcher's counting rules. Read the recipes' literals so
these checks can run in the development environment without the recipe runtime.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "recipes/nemar_process"
SCHEMA = json.loads((PACKAGE / "common/contract/pipeline-manifest.v1.schema.json").read_bytes())
CHECKPOINTS = SCHEMA["$defs"]["checkpoint"]["properties"]["checkpoint"]["enum"]
RECIPES = {
    "nemar-floor": PACKAGE / "nemar_floor/steps.py",
    "nemar-ica": PACKAGE / "nemar_ica/steps.py",
}


def literal(path: Path, name: str):
    """The value of the module-level assignment ``name = <literal>`` in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("{} has no literal {}".format(path.name, name))


def assert_checkpoint_map(checkpoints, expected_steps):
    names = [name for name, _ in checkpoints]
    assert all(name in CHECKPOINTS for name in names), names
    assert names == [name for name in CHECKPOINTS if name in names], names
    counts = Counter(step for _, steps in checkpoints for step in steps)
    assert counts == Counter(dict.fromkeys(expected_steps, 1))


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_the_recipe_map_covers_each_step_once_in_declarable_checkpoints(recipe):
    path = RECIPES[recipe]
    steps = (*literal(path, "STEP_ORDER"), *literal(path, "PRE_CHECKS"))
    if recipe == "nemar-floor":
        steps += literal(path, "ZARR_STEPS")
    else:
        steps += literal(RECIPES["nemar-floor"], "STEP_ORDER")
        steps += tuple(name for name, _ in literal(path, "PLUGINS"))
    assert_checkpoint_map(literal(path, "CHECKPOINTS"), steps)


def test_the_checkpoint_map_refuses_out_of_order_checkpoints():
    with pytest.raises(AssertionError):
        assert_checkpoint_map((("quality", ("qc",)), ("import", ("load",))), ("qc", "load"))


def test_nemar_ica_plugin_versions_have_source_digests():
    pins = literal(RECIPES["nemar-ica"], "PLUGINS")
    digests = json.loads((ROOT / "tests/recipes/plugin_digests.json").read_bytes())
    assert {f"{name}@{version}" for name, version in pins} <= set(digests)
