"""The engine rule of nemar-ica's stored floor (``floor_source.engine_admitted``, ``FLOOR_ENGINE_EQUIVALENTS``).

A stored floor is admitted when its engine is the run's, or one the declared table names as equivalent to the
run's; any other engine, and an empty or missing one, refuses the run ``floor_engine_differs`` (ADR "A floor
from a declared-equivalent eegprep engine is admitted; the per-recording replay stays the guard"). The rule is
held here on its own and through ``admit``, with the stored floor built from a real decisions document's
dataset fields; the replay that still guards every recording is ``test_ica_from_floor.py``'s.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest
from nemar_process.common import versions
from nemar_process.common.recipe import Identity, RunRefused
from nemar_process.nemar_ica import floor_source, steps

PIN = "0.6.0+67ee52f33b7566f96b15b3549a1a0949cf9f1e51"  # develop at 67ee52f3, the images' pin
NEW = "0.5.0+4e98308309cce706970d890834a763eadae7dca1"  # sccn/eegprep#1139's merge
OLD = "0.5.0+172b4d483ba64782a42a27fcc928162a39708db7"  # sccn/eegprep#1061's merge


def engine(version: object, package: object = "eegprep") -> dict:
    return {"package": package, "version": version}


def test_the_table_declares_the_67ee52f_and_1139_pins_equivalent_to_the_1061_pin_and_nothing_else():
    assert dict(floor_source.FLOOR_ENGINE_EQUIVALENTS) == {
        "eegprep@" + PIN: frozenset({"eegprep@" + OLD}),
        "eegprep@" + NEW: frozenset({"eegprep@" + OLD}),
    }
    assert isinstance(floor_source.FLOOR_ENGINE_EQUIVALENTS, MappingProxyType)


def test_the_engine_of_the_run_is_admitted():
    assert floor_source.engine_admitted(engine(NEW), engine(NEW))
    assert floor_source.engine_admitted(engine("0.4.0"), engine("0.4.0"))


def test_an_engine_the_table_declares_equivalent_is_admitted():
    assert floor_source.engine_admitted(engine(OLD), engine(PIN))
    assert floor_source.engine_admitted(engine(OLD), engine(NEW))


@pytest.mark.parametrize(
    ("floor", "run"),
    [
        pytest.param(engine("0.4.0"), engine(NEW), id="another version"),
        pytest.param(engine(NEW), engine(OLD), id="the declaration is not symmetric"),
        pytest.param(engine(NEW), engine(PIN), id="the previous pin under this one, not declared"),
        pytest.param(engine(PIN), engine(NEW), id="this pin under the previous one"),
        pytest.param(engine(OLD), engine("0.5.0"), id="the bare version of the run"),
        pytest.param(engine("0.5.0"), engine(NEW), id="the bare version of the floor"),
        pytest.param(engine(OLD, "eegprep-lean"), engine(NEW), id="another package"),
        pytest.param(engine(OLD + " "), engine(NEW), id="the declared version and a space"),
        pytest.param(engine(OLD.upper()), engine(NEW), id="the declared version in upper case"),
    ],
)
def test_any_other_engine_is_refused(floor, run):
    assert not floor_source.engine_admitted(floor, run)


@pytest.mark.parametrize(
    "floor",
    [
        pytest.param(engine(""), id="empty version"),
        pytest.param(engine(OLD, ""), id="empty package"),
        pytest.param({"package": "eegprep"}, id="no version"),
        pytest.param({"version": OLD}, id="no package"),
        pytest.param({}, id="empty engine"),
        pytest.param(None, id="no engine"),
        pytest.param(engine(None), id="null version"),
        pytest.param({**engine(OLD), "commit": "x"}, id="another key"),
    ],
)
def test_an_empty_or_missing_engine_is_refused(floor):
    assert not floor_source.engine_admitted(floor, engine(NEW))
    assert not floor_source.engine_admitted(floor, engine(OLD))


def test_an_empty_engine_is_not_admitted_as_an_empty_run_engine():
    assert not floor_source.engine_admitted(engine(""), engine(""))
    assert floor_source.engine_string(engine("")) is None


IDENTITY = Identity(
    dataset_id="on007823",
    dataset_version="v1.0.0",
    source_commit=None,
    image_digest=None,
    run_id="r",
)


def stored(version: str) -> floor_source.StoredFloor:
    """A stored floor whose recipe, dataset and input are the run's and whose engine is ``version``."""
    found = {
        "recipe": {"id": steps.FLOOR_RECIPE_ID, "version": steps.FLOOR_VERSION},
        "engine": engine(version),
        "dataset": {"id": "on007823", "version": "v1.0.0", "source_commit": None},
        "input": "bids",
        "recordings": [],
    }
    return floor_source.StoredFloor(found, "0" * 64, 1)


RUN = versions.distribution_version("eegprep")


def test_admit_takes_the_runs_engine_and_refuses_another():
    assert floor_source.admit(stored(RUN), IDENTITY, "bids") is not None
    with pytest.raises(RunRefused) as caught:
        floor_source.admit(stored("0.4.0"), IDENTITY, "bids")
    assert caught.value.word == floor_source.ENGINE_DIFFERS


def test_admit_takes_a_floor_of_the_engine_declared_equivalent_to_the_runs():
    """The runtime environment's eegprep is the pin (``pyproject.toml``, develop at 67ee52f3); a move of the
    pin fails here until the table is proven again for the new pin."""
    assert RUN == PIN
    assert floor_source.admit(stored(OLD), IDENTITY, "bids") is not None
