"""Each recipe's checkpoint map is the one nemar-cli's registry holds for its version (ADR 0134).

The maps are literals beside ``STEP_ORDER`` in ``recipes/nemar_process/<recipe>/steps.py``; nemar-cli's
registry (``shared/compute-recipes.ts``) holds the same map for the same recipe version, and the pinned
counting vectors (``tests/contract/compute-progress-vectors.json``) carry both. The files are read as
text (``ast``), so this test needs neither eegprep nor a nemar-cli checkout: a recipe whose version or map
changes fails here until nemar-cli's registry and vectors are changed and the progress pin is bumped.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VECTORS = json.loads((ROOT / "tests" / "contract" / "compute-progress-vectors.json").read_text())
RECIPES = {
    "nemar-floor": ROOT / "recipes" / "nemar_process" / "nemar_floor" / "steps.py",
    "nemar-ica": ROOT / "recipes" / "nemar_process" / "nemar_ica" / "steps.py",
}
BUMP = "bump the progress pin (docs/contracts.md) after nemar-cli's registry and vectors change"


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


def as_contract(checkpoints) -> list:
    return [{"checkpoint": name, "steps": list(steps)} for name, steps in checkpoints]


def test_the_vectors_name_exactly_the_registered_recipes():
    assert set(VECTORS["maps"]) == set(RECIPES)


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_each_map_and_version_is_the_pinned_registrys(recipe):
    path = RECIPES[recipe]
    pinned = VECTORS["maps"][recipe]
    assert literal(path, "RECIPE_VERSION") == pinned["version"], BUMP
    assert as_contract(literal(path, "CHECKPOINTS")) == pinned["checkpoints"], BUMP


def zarr_steps(path: Path) -> list:
    """The steps of the record on the Zarr input only (``ZARR_STEPS``), or none for a recipe that
    declares none."""
    if "\nZARR_STEPS" not in path.read_text(encoding="utf-8"):
        return []
    return list(literal(path, "ZARR_STEPS"))


def mapped(path: Path) -> list:
    """The map's steps without its pre-checks, which are step ids of the table and not of the record, and
    without its plugin steps (nemar-cli's ``RECIPE_PLUGIN_STEPS``), which ``STEP_ORDER`` does not list."""
    from nemar_launch.checkpoints import RECIPE_PLUGIN_STEPS

    left_out = set(literal(path, "PRE_CHECKS")) | set(RECIPE_PLUGIN_STEPS)
    return [s for _name, group in literal(path, "CHECKPOINTS") for s in group if s not in left_out]


def test_the_floors_map_covers_its_step_order_then_its_zarr_steps_in_order():
    """The Zarr input's own steps (``ZARR_STEPS``: ``signal``, from 1.0.0-b6) are steps of its record that
    ``STEP_ORDER`` does not list: the map counts them after the floor's last step."""
    path = RECIPES["nemar-floor"]
    assert zarr_steps(path) == ["signal"]
    assert mapped(path) == list(literal(path, "STEP_ORDER")) + zarr_steps(path)


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_every_zarr_step_counts_at_quality_and_is_not_a_step_of_step_order(recipe):
    path = RECIPES[recipe]
    quality = dict(literal(path, "CHECKPOINTS")).get("quality", ())
    for step in zarr_steps(path):
        assert step in quality
        assert step not in literal(path, "STEP_ORDER")
        assert step not in literal(path, "PRE_CHECKS")


def test_nemar_ica_declares_no_zarr_step_and_maps_none_of_the_floors():
    """nemar-ica writes no signal (nemar-cli ADR 0176 decision 2): the floor's Zarr steps are not in its
    map, which is the floor's ``STEP_ORDER`` then its own."""
    assert zarr_steps(RECIPES["nemar-ica"]) == []
    ica = {s for _name, group in literal(RECIPES["nemar-ica"], "CHECKPOINTS") for s in group}
    assert not ica & set(zarr_steps(RECIPES["nemar-floor"]))


def test_the_ica_map_covers_the_floors_steps_then_its_own_in_order():
    floor = literal(RECIPES["nemar-floor"], "STEP_ORDER")
    own = literal(RECIPES["nemar-ica"], "STEP_ORDER")
    assert mapped(RECIPES["nemar-ica"]) == list(floor) + list(own)


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_every_pre_check_counts_at_preprocess_and_is_not_a_record_step(recipe):
    path = RECIPES[recipe]
    preprocess = dict(literal(path, "CHECKPOINTS"))["preprocess"]
    for step in literal(path, "PRE_CHECKS"):
        assert step in preprocess
        assert step not in literal(path, "STEP_ORDER")


def test_nemar_ica_pins_the_registrys_plugin_steps_in_the_maps_order():
    """nemar-cli's process-drift test reads ``PLUGINS`` strictly once a ``steps.py`` declares it: its
    names, in order, are the registry's plugin steps (``RECIPE_PLUGIN_STEPS``) and its map's `quality`
    steps, and each pin is a version whose source tree is recorded (tests/recipes/plugin_digests.json)."""
    from nemar_launch.checkpoints import RECIPE_PLUGIN_STEPS

    path = RECIPES["nemar-ica"]
    pins = literal(path, "PLUGINS")
    names = [name for name, _version in pins]
    assert names == list(RECIPE_PLUGIN_STEPS)
    assert names == list(dict(literal(path, "CHECKPOINTS"))["quality"]), BUMP
    assert (
        names
        == {c["checkpoint"]: c["steps"] for c in VECTORS["maps"]["nemar-ica"]["checkpoints"]}[
            "quality"
        ]
    )
    digests = json.loads((ROOT / "tests" / "recipes" / "plugin_digests.json").read_text())
    assert {"{}@{}".format(name, version) for name, version in pins} <= set(digests)


def test_the_floor_runs_no_plugin():
    from nemar_launch.checkpoints import RECIPE_PLUGIN_STEPS

    path = RECIPES["nemar-floor"]
    assert "\nPLUGINS" not in path.read_text(encoding="utf-8")
    mapped_steps = {step for _name, group in literal(path, "CHECKPOINTS") for step in group}
    assert not mapped_steps & set(RECIPE_PLUGIN_STEPS)
