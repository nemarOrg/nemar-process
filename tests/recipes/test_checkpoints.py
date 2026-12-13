"""The recipes' checkpoint maps through the real registry, and what ``Recipe`` refuses (ADR 0134).

``tests/contract/test_checkpoint_maps.py`` compares the literal maps with the pinned vectors as text;
this module checks them through ``REGISTRY`` (variants included), that the step ids the recipes name
are all in their maps, and that ``Recipe`` refuses a map the progress contract cannot carry.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from nemar_process.common.recipe import Recipe, check_checkpoints, flatten
from nemar_process.nemar_floor import steps as floor_steps
from nemar_process.nemar_ica import steps as ica_steps
from nemar_process.recipes import REGISTRY

ROOT = Path(__file__).resolve().parents[2]
VECTORS = json.loads((ROOT / "tests" / "contract" / "compute-progress-vectors.json").read_text())
RECORD_STEP = "record"


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_value_of_a_recipe_reports_the_pinned_map(name):
    recipe = REGISTRY[name]
    pinned = [(c["checkpoint"], tuple(c["steps"])) for c in VECTORS["maps"][name]["checkpoints"]]
    assert list(recipe.checkpoints) == pinned
    assert recipe.version == VECTORS["maps"][name]["version"]
    for variant in recipe.variants:
        assert variant.checkpoints == recipe.checkpoints


def without_pre_checks(checkpoints, pre_checks) -> tuple:
    return tuple(step for step in flatten(checkpoints) if step not in pre_checks)


def test_the_floors_map_is_its_step_order_its_zarr_steps_and_its_pre_check():
    assert (
        without_pre_checks(floor_steps.CHECKPOINTS, floor_steps.PRE_CHECKS)
        == floor_steps.STEP_ORDER + floor_steps.ZARR_STEPS
    )
    assert set(floor_steps.PRE_CHECKS) <= set(dict(floor_steps.CHECKPOINTS)["preprocess"])
    assert set(floor_steps.ZARR_STEPS) <= set(dict(floor_steps.CHECKPOINTS)["quality"])


def test_each_input_of_the_floor_states_the_steps_its_map_counts():
    """On a dataset directory the record's steps are ``STEP_ORDER``; on the Zarr input they are
    ``STEP_ORDER`` then ``ZARR_STEPS`` (``signal``), whose id is the signal writer's."""
    from nemar_process.common import signal
    from nemar_process.nemar_floor import recipe as floor_recipe
    from nemar_process.nemar_floor import zarr_recipe

    assert tuple(s.step_id for s in floor_recipe.dataset_steps()) == floor_steps.STEP_ORDER
    assert (
        tuple(s.step_id for s in zarr_recipe.dataset_steps())
        == floor_steps.STEP_ORDER + floor_steps.ZARR_STEPS
    )
    assert floor_steps.ZARR_STEPS == (signal.STEP_ID,)


def test_the_ica_map_is_the_floors_steps_then_its_own():
    """Then its quality plugin, a step of the table and the record that STEP_ORDER does not list."""
    from nemar_launch.checkpoints import RECIPE_PLUGIN_STEPS

    mapped = without_pre_checks(ica_steps.CHECKPOINTS, ica_steps.PRE_CHECKS)
    assert mapped == floor_steps.STEP_ORDER + ica_steps.STEP_ORDER + RECIPE_PLUGIN_STEPS
    assert dict(ica_steps.CHECKPOINTS)["quality"] == RECIPE_PLUGIN_STEPS
    assert set(ica_steps.PRE_CHECKS) <= set(dict(ica_steps.CHECKPOINTS)["preprocess"])
    preprocess = dict(ica_steps.CHECKPOINTS)["preprocess"]
    assert "qc" in preprocess  # the floor's qc, re-run as preparation, is not ica's quality
    assert dict(floor_steps.CHECKPOINTS)["quality"] == ("qc", "signal")


@pytest.mark.parametrize("module", [floor_steps, ica_steps])
def test_step_order_stays_a_literal_tuple(module):
    """nemar-cli's drift test reads STEP_ORDER from the source text: it must stay a literal."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    found = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "STEP_ORDER" for t in node.targets)
    ]
    assert len(found) == 1
    assert isinstance(found[0].value, ast.Tuple)
    assert all(isinstance(e, ast.Constant) for e in found[0].value.elts)


STEP_ID = re.compile(
    r"""guarded\(\s*"([^"]+)"\s*\)"""
    r"""|Recording(?:Error|Skipped)\(\s*[A-Z_]+\s*,\s*"([^"]+)\""""
)


def test_every_step_a_recipe_names_is_in_a_map_or_is_record():
    """A step id written in a recipe (``guarded("...")``, ``RecordingError(CODE, "...")``) that no map
    holds would count against the first checkpoint: every literal one is mapped, or is ``record``."""
    mapped = set(flatten(floor_steps.CHECKPOINTS)) | set(flatten(ica_steps.CHECKPOINTS))
    found: set[str] = set()
    for path in (ROOT / "recipes" / "nemar_process").rglob("*.py"):
        for match in STEP_ID.finditer(path.read_text(encoding="utf-8")):
            found.add(match.group(1) or match.group(2))
    assert found, "the scan found no step id: the pattern no longer matches the recipes"
    assert found - mapped <= {RECORD_STEP}, sorted(found - mapped - {RECORD_STEP})


def test_the_scan_sees_a_step_that_is_not_mapped():
    text = 'with errors.guarded("zap"):\n    pass\nraise RecordingError(LOAD_FAILED, "zip")\n'
    assert {m.group(1) or m.group(2) for m in STEP_ID.finditer(text)} == {"zap", "zip"}


FLOOR = floor_steps.CHECKPOINTS


@pytest.mark.parametrize(
    ("checkpoints", "words"),
    [
        ((), "between 1 and 8"),
        ((("stored", ("load",)),), "stored"),
        ((("quality", ("qc",)), ("import", ("load",))), "standard order"),
        ((("import", ("load",)), ("import", ("drift",))), "standard order"),
        ((("loading", ("load",)),), "not a standard"),
        ((("import", ()),), "no step"),
        ((("import", ("load",)), ("preprocess", ("load",))), "more than one"),
        ((("import", ("lo ad",)),), "not a step word"),
    ],
)
def test_a_map_the_contract_cannot_carry_is_refused(checkpoints, words):
    with pytest.raises(ValueError, match=words):
        check_checkpoints(checkpoints)


def test_a_recipe_with_a_bad_map_is_refused_when_it_is_made():
    recipe = REGISTRY["nemar-floor"]
    with pytest.raises(ValueError, match="stored"):
        replace(recipe, variants=(), checkpoints=(("stored", ("load",)),))


def test_a_variant_with_another_map_is_refused():
    recipe = REGISTRY["nemar-floor"]
    variant = replace(recipe.variants[0], checkpoints=FLOOR[:1])
    with pytest.raises(ValueError, match="same checkpoints"):
        replace(recipe, variants=(variant,))


def test_a_recipe_without_a_map_is_still_a_recipe():
    recipe = REGISTRY["nemar-floor"]
    plain = replace(recipe, variants=(), checkpoints=())
    assert isinstance(plain, Recipe)
    assert plain.checkpoints == ()


def test_an_archive_run_writes_no_signal_and_still_reaches_every_checkpoint(tmp_path):
    """The floor's map counts the Zarr input's ``signal`` at ``quality`` for both inputs (a variant reports
    progress at the same checkpoints), and the archive input never runs it: the command on the fixture dataset
    writes no ``.bzx`` and no ``signal`` step, and its recording passes ``import``, ``preprocess`` and
    ``quality`` by the launcher's counting rules (nemar-cli's), the last one with ``signal`` unseen."""
    from nemar_launch import checkpoints as rules
    from nemar_process import cli as command
    from recipe_support import DATASET

    out = tmp_path / "product"
    code = command.main(["run", "nemar-floor", "--dataset-dir", str(DATASET), "--out", str(out)])
    assert code == 0
    assert not list(out.rglob("*.bzx"))
    table = (out / "desc-nemarfloor_recordings.tsv").read_text(encoding="utf-8")
    rows = rules.parse_recordings_table(table)
    assert rows
    assert all(row["status"] == "succeeded" for row in rows)
    record = json.loads(
        next(out.glob("sub-*/eeg/*_desc-nemarfloor_signalJourney.json")).read_text()
    )
    assert "signal" not in [step["stepId"] for step in record["processingSteps"]]
    assert "signal" in dict(floor_steps.CHECKPOINTS)["quality"]
    counts = rules.count_recordings(rows, floor_steps.CHECKPOINTS)
    assert list(counts) == ["import", "preprocess", "quality"]
    for name, counted in counts.items():
        assert counted == {"passed": len(rows), "failed": 0, "skipped": 0, "total": len(rows)}, name
