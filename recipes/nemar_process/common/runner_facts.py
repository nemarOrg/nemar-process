"""The runner file: every runner fact of a job, in one private file at the product root.

A runner fact is the runner's hardware identity or capacity (a GPU's name, a memory cap or limit, a
width chosen from the runner's memory, a measurement of the GPU's memory) or a thread count or pin
the run used. The device facts are not: which kind of device ran a step, why, and whether it was a
fallback stay in the records (``device``, ``device_requested``, ``device_reason``, ``fallback``,
``devices``, each fallback's ``event``).

From the signals release on (nemar-cli ADR 0176; card NP2 of the derivative-store-direct plan), no
product file but one holds a runner fact: every one the run measured or set is written to
``desc-{label}_runner.json`` (``path``), one per job, which goes whole to the private records bucket.
No other file names that file's digest or size, so the public copy of a product is the product
without it, and every plan hash and content digest still verifies on that copy. Nothing is redacted
after the run: the facts are taken out of each block before anything hashes it (``split``).

Which member names state a runner fact is nemar-cli's list (``shared/contract/derivative-public-view.ts``:
``RUNNER_FACT_KEYS``, ``RUNNER_FACT_PARENTED``, ``RUNNER_FACT_COLUMNS`` and ``PRIVATE_FILES``),
vendored as ``contract/runner-facts.json`` and pinned by ``tests/contract/nemar-cli-runner-facts-pin.json``
(docs/contracts.md); it is never edited here.

The file, ``nemar.runner-facts.v1``, holds the recipe and its version, ``jobs`` (one entry per job: its
run id and the facts of the whole job, the engine's thread pin and pools among them), and
``recordings``: the facts of each recording that wrote a product, by the recording's path as the
recordings table states it, each at the path its block has in the recording's record. A run is one
job; a merge of product directories (``aggregate``) lists the jobs of its inputs and their recordings.

A process collects the facts of its recordings as they are written (``note_recording``); a worker
of a run of several recordings at once hands each recording's facts to the run's process
(``taken``, ``take``), which writes the file once, after the table (``write``).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nemar_process.common import files, naming

LISTS_PATH = Path(__file__).resolve().parent / "contract" / "runner-facts.json"
LISTS: dict[str, Any] = json.loads(LISTS_PATH.read_text(encoding="utf-8"))
RUNNER_FACT_KEYS: frozenset[str] = frozenset(LISTS["RUNNER_FACT_KEYS"])
RUNNER_FACT_PARENTED: frozenset[tuple[str, str]] = frozenset(
    (entry["parent"], entry["member"]) for entry in LISTS["RUNNER_FACT_PARENTED"]
)
RUNNER_FACT_COLUMNS: frozenset[str] = frozenset(LISTS["RUNNER_FACT_COLUMNS"])
PRIVATE_FILES: tuple[str, ...] = tuple(LISTS["PRIVATE_FILES"])

FORMAT = "nemar.runner-facts.v1"
SUFFIX = "runner"


def path(label: str) -> str:
    """The runner file of a recipe's product, at its root: ``desc-{label}_runner.json``."""
    return naming.dataset_path(label, SUFFIX, "json")


def is_private(location: str) -> bool:
    """Whether a product file is a private one (nemar-cli's ``isPrivate``): it ends with a suffix of
    ``PRIVATE_FILES``."""
    return any(location.endswith(suffix) for suffix in PRIVATE_FILES)


def is_fact(member: str, parent: str | None) -> bool:
    """Whether a JSON member of this name, in an object that is the value of ``parent`` (None for the
    root and for an item of a list), states a runner fact: nemar-cli's rule, matched exactly."""
    return member in RUNNER_FACT_KEYS or (parent, member) in RUNNER_FACT_PARENTED


def split(value: Any, parent: str | None = None) -> tuple[Any, Any]:
    """``value`` without its runner facts, and the facts it held at the same paths (None for none).

    Every member ``is_fact`` names is taken out, at any depth, with its whole value. An object keeps
    the order of the members it keeps; the facts of an item of a list are stated under the item's
    position as text. Neither ``value`` nor what it holds is changed: both results are copies.
    """
    if isinstance(value, Mapping):
        kept: dict[str, Any] = {}
        facts: dict[str, Any] = {}
        for name, inner in value.items():
            if is_fact(name, parent):
                facts[name] = copy.deepcopy(inner)
                continue
            public, private = split(inner, name)
            kept[name] = public
            if private is not None:
                facts[name] = private
        return kept, (facts or None)
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        by_position: dict[str, Any] = {}
        for position, item in enumerate(value):
            public, private = split(item, None)
            items.append(public)
            if private is not None:
                by_position[str(position)] = private
        return items, (by_position or None)
    return copy.deepcopy(value), None


def holds_fact(value: Any, parent: str | None = None) -> bool:
    """Whether a JSON value holds a member ``is_fact`` names, at any depth."""
    return split(value, parent)[1] is not None


@dataclass
class Collected:
    """What one process of a job knows of the job's runner facts: the job's own (set when the run
    begins) and those of each recording that wrote a product, by its path."""

    job: dict[str, Any] = field(default_factory=dict)
    recordings: dict[str, dict[str, Any]] = field(default_factory=dict)


_COLLECTED = Collected()


def begin(job: Mapping[str, Any]) -> None:
    """A run starts with its job's facts and no recording's."""
    global _COLLECTED
    _COLLECTED = Collected(job=copy.deepcopy(dict(job)))


def job() -> dict[str, Any]:
    """A copy of the facts of this process's job."""
    return copy.deepcopy(_COLLECTED.job)


def note_recording(location: str, facts: Mapping[str, Any] | None) -> None:
    """The runner facts of a recording whose product was written, by its path; none is no entry."""
    if facts:
        _COLLECTED.recordings[location] = copy.deepcopy(dict(facts))


def taken(location: str) -> dict[str, Any] | None:
    """A recording's facts, taken out of this process (a worker hands them to the run's process)."""
    return _COLLECTED.recordings.pop(location, None)


def take(location: str, facts: Mapping[str, Any] | None) -> None:
    """A worker's recording's facts, into the run's process."""
    note_recording(location, facts)


def recordings() -> dict[str, dict[str, Any]]:
    """A copy of the facts of every recording this process holds, by path."""
    return copy.deepcopy(_COLLECTED.recordings)


def document(
    recipe_id: str,
    recipe_version: str,
    jobs: Iterable[Mapping[str, Any]],
    by_recording: Mapping[str, Mapping[str, Any]],
    kept: Iterable[str],
) -> dict[str, Any]:
    """The runner file: the recipe, every job's facts, and the facts of the recordings ``kept`` (the
    paths of the table's rows that succeeded) in path order. Every member of it is plain JSON."""
    wanted = set(kept)
    return {
        "format": FORMAT,
        "recipe": {"id": recipe_id, "version": recipe_version},
        "jobs": [copy.deepcopy(dict(entry)) for entry in jobs],
        "recordings": {
            location: copy.deepcopy(dict(by_recording[location]))
            for location in sorted(by_recording)
            if location in wanted
        },
    }


def write(out: Path, label: str, content: Mapping[str, Any]) -> str:
    """Write the runner file into ``out`` and return its location in the product."""
    location = path(label)
    files.write_json(out / location, dict(content))
    return location


class RunnerFileUnreadable(ValueError):
    """An input's runner file that is not one (``read``)."""


def read(file: Path, recipe_id: str, recipe_version: str) -> dict[str, Any]:
    """An input product's runner file, held to its format and to the recipe that is merging it;
    ``RunnerFileUnreadable`` otherwise (``OSError`` when it cannot be read)."""
    try:
        found = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RunnerFileUnreadable("not JSON") from error
    if (
        not isinstance(found, dict)
        or found.get("format") != FORMAT
        or found.get("recipe") != {"id": recipe_id, "version": recipe_version}
        or not isinstance(found.get("jobs"), list)
        or not all(isinstance(entry, dict) for entry in found["jobs"])
        or not isinstance(found.get("recordings"), dict)
        or not all(isinstance(entry, dict) for entry in found["recordings"].values())
    ):
        raise RunnerFileUnreadable("not a runner file of this recipe version")
    return found
