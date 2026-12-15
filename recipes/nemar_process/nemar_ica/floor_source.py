"""Where ``nemar-ica``'s floor comes from: the stored ``nemar-floor`` product, or the floor run in the job.

Given ``--floor-decisions`` (the stored floor's ``desc-nemarfloor_decisions.json``, or the directory of
its product), nemar-ica reads the file once, while the arguments are parsed (``read``), and holds it to
the run before anything is created (``admit``, from ``options.bind``): a file that cannot be read or does
not hold to itself, a floor of a version not in ``steps.FLOOR_VERSIONS_ACCEPTED``, an engine that is
neither the run's nor declared equivalent to it (``FLOOR_ENGINE_EQUIVALENTS``), another dataset or another
input refuses the whole run with one fixed word (``RunRefused``; the command prints ``run_refused: <word>``,
exits 2 and writes nothing):

=========================== ===========================================================================
word                        when
=========================== ===========================================================================
``floor_decisions_unusable`` the file is missing, unreadable, not its canonical form or contradicts
                            itself (``decisions.read_dataset``; with a directory, ``read_product``, which
                            also holds the recordings table beside it)
``floor_version_refused``   its recipe is not ``nemar-floor`` at a version of ``steps.FLOOR_VERSIONS_ACCEPTED``
``floor_engine_differs``    its engine (eegprep's version with the commit) is neither this run's nor one
                            that ``FLOOR_ENGINE_EQUIVALENTS`` declares equivalent to this run's
``floor_dataset_differs``   its dataset id, version or source commit is not the run's
``floor_input_differs``     it read another input (``bids`` or ``zarr``) than the run reads
=========================== ===========================================================================

Each recording then takes its own document from the file (``document_for``) and the floor is replayed on
it (``replayed``: ``nemar_floor.replay``, the floor's own steps given the floor's decisions) under this
run's engine, a floor from a declared-equivalent engine too: the equivalence lifts the run's refusal only,
and the replay stays the guard of every recording (ADR "A floor from a declared-equivalent eegprep engine
is admitted; the per-recording replay stays the guard", docs/decisions/0002). A recording
the floor failed or skipped ends as the floor's row says, with the floor's status, code, step and detail;
any other refusal ends it ``failed`` with the code ``floor_refused`` at the step ``floor_decisions``:

=================== ===================================================================================
detail              when
=================== ===================================================================================
``recording_absent`` the file has no document for the recording (the floor did not discover it)
``input_mismatch``  the recording read here is not the one the floor read (its content digest, or the
                    locations digest, differs)
``record_mismatch`` the document does not hold to itself (``decisions.DecisionsError``); a file read
                    from disk is held to itself whole first (``floor_decisions_unusable``), so this
                    is reached only by a document handed to the recipe directly
``replay_mismatch`` the replay found the recording disagrees with the decisions (``replay.ReplayMismatch``)
=================== ===================================================================================

Without the option the floor runs in the job, with the floor's own values: the same steps as the
replay, so the two give the same working copy (gate I2, ``tests/recipes/test_ica_from_floor.py``).
Either way the record says where the floor came from (``lineage``, ``extensions.nemar.ica.floor``) and
the dataset record what the run was given (``facts``, ``extensions.nemar.floor``): for a stored floor its
``engine`` is the floor's own, beside the run's in the record's ``extensions.nemar.engine``, so a floor from
an equivalent engine reads as one.
"""

from __future__ import annotations

import copy
import functools
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from nemar_process.common import naming, versions
from nemar_process.common.determinism import canonical_json
from nemar_process.common.errors import FLOOR_REFUSED, RecordingError
from nemar_process.common.io import Loaded
from nemar_process.common.recipe import Identity, RunRefused
from nemar_process.nemar_floor import decisions, replay
from nemar_process.nemar_floor.pipeline import FloorResult
from nemar_process.nemar_ica import steps

# The floor product's label (``desc-nemarfloor_*``).
FLOOR_LABEL = "nemarfloor"

SOURCE_STORED = "stored"
SOURCE_IN_JOB = "in_job"

# The run's refusals (module docstring).
UNUSABLE = "floor_decisions_unusable"
VERSION_REFUSED = "floor_version_refused"
ENGINE_DIFFERS = "floor_engine_differs"
DATASET_DIFFERS = "floor_dataset_differs"
INPUT_DIFFERS = "floor_input_differs"

# A recording's: the code, the step and the details.
STEP = "floor_decisions"
RECORDING_ABSENT = "recording_absent"
INPUT_MISMATCH = "input_mismatch"
RECORD_MISMATCH = "record_mismatch"
REPLAY_MISMATCH = "replay_mismatch"

# This run's engine (``engine_string``) to the older engines declared to make the same floor: a stored
# floor made under one of them is admitted, not refused ``floor_engine_differs``, and each of its
# recordings is still replayed under this run's engine, so one that does not replay alike ends
# ``replay_mismatch`` (ADR "A floor from a declared-equivalent eegprep engine is admitted; the
# per-recording replay stays the guard"). Exact strings, never a pattern; neither symmetric nor
# transitive. An entry is added only with its proof: a floor that released code stored under the older
# engine, kept as a fixture, replayed under this run's engine with no ``replay_mismatch`` by a test
# required in CI on Linux x86-64 (``NEMAR_REQUIRE_RELEASED_REPLAY=1``) that fails with the entry removed.
FLOOR_ENGINE_EQUIVALENTS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        # `develop` at 67ee52f3 (eegprep 0.6.0, sccn/eegprep#1171's merge) over #1061's, the owner's
        # decision of 2026-12-14: no commit since #1139's moves a floor decision (docs/upstream.md, "The
        # move to `develop` at 67ee52f"), and the released 1.0.0-b5 floor replays under it
        # (tests/recipes/test_ica_from_floor.py, the ``released`` cases)
        "eegprep@0.6.0+67ee52f33b7566f96b15b3549a1a0949cf9f1e51": frozenset(
            {"eegprep@0.5.0+172b4d483ba64782a42a27fcc928162a39708db7"}
        ),
        # sccn/eegprep#1139's merge (pAMICA's log-likelihood history) over #1061's: the released
        # 1.0.0-b5 floor (tests/fixtures/floor-b5-released) replays under it
        # (tests/recipes/test_ica_from_floor.py, the ``released`` cases)
        "eegprep@0.5.0+4e98308309cce706970d890834a763eadae7dca1": frozenset(
            {"eegprep@0.5.0+172b4d483ba64782a42a27fcc928162a39708db7"}
        ),
    }
)


@dataclass(frozen=True)
class StoredFloor:
    """The stored floor's decisions file as read (``found``, ``decisions.read_dataset``) with the
    SHA-256 and size of its bytes. ``word`` is None for a usable file, else why it is not (the run
    is then refused ``floor_decisions_unusable`` by ``admit``, never at parse time, so the refusal
    is reported as its word)."""

    found: Mapping[str, Any] | None
    sha256: str | None
    size: int | None
    word: str | None = None

    # The file is read once and shared, never copied: the command hands every recording a deep copy of
    # the run's options (``cli.frozen``), and a copy of a dataset's decisions file (tens of MB for a
    # thousand recordings) per recording would make a run quadratic in its recordings. Nothing changes
    # it after ``read``: ``document_for`` hands a recording a copy of its own document only.
    def __deepcopy__(self, memo: dict[int, Any]) -> StoredFloor:
        return self

    def __copy__(self) -> StoredFloor:
        return self

    @functools.cached_property
    def by_path(self) -> dict[str, int]:
        """The position of each recording's document in the file, by its path (one lookup each)."""
        found = self.found or {"recordings": []}
        return {d["recording"]["path"]: i for i, d in enumerate(found["recordings"])}

    def facts(self) -> dict[str, Any]:
        """What the dataset record says of the stored floor (``extensions.nemar.floor``)."""
        found = self.found or {}
        return {
            "source": SOURCE_STORED,
            "recipe": dict(found["recipe"]),
            "file_sha256": self.sha256,
            "file_size": self.size,
            "dataset": dict(found["dataset"]),
            "engine": dict(found["engine"]),
            "image_digest": found["image_digest"],
            "input": found["input"],
            "recordings_table": dict(found["recordings_table"]),
            "n_recordings": len(found["recordings"]),
        }


def read(text: str) -> StoredFloor:
    """``--floor-decisions``: the decisions file, or the directory of the floor's product (whose
    recordings table is then held to the file too). Never raises: a file that cannot serve is a
    ``StoredFloor`` with its word, refused by ``admit`` before anything is created."""
    path = Path(text)
    try:
        directory = path.is_dir()
        file = path / naming.dataset_path(FLOOR_LABEL, decisions.DATASET_SUFFIX, "json")
        data = (file if directory else path).read_bytes()
        found = decisions.loads_dataset(data)
        # in a product directory the recordings table beside the file is held to it too; the file
        # is read once, and the copy ``read_product`` reads must be the same file
        if directory and decisions.read_product(path, FLOOR_LABEL) != found:
            return StoredFloor(None, None, None, "format")
    except decisions.DecisionsError as error:
        return StoredFloor(None, None, None, error.reason)
    except (OSError, ValueError) as error:
        return StoredFloor(None, None, None, type(error).__name__)
    return StoredFloor(found, hashlib.sha256(data).hexdigest(), len(data))


def engine_string(engine: Mapping[str, Any]) -> str | None:
    """``<package>@<version>`` of an engine stamp's ``package`` and ``version``, or None when either is
    missing, not text or empty."""
    package, version = engine.get("package"), engine.get("version")
    if not (isinstance(package, str) and package and isinstance(version, str) and version):
        return None
    return "{}@{}".format(package, version)


def engine_admitted(floor_engine: Any, run_engine: Mapping[str, Any]) -> bool:
    """Whether a stored floor's engine (exactly its ``package`` and ``version``) is the run's, or one
    ``FLOOR_ENGINE_EQUIVALENTS`` declares equivalent to the run's; an empty or missing one never is."""
    if not isinstance(floor_engine, Mapping) or set(floor_engine) != {"package", "version"}:
        return False
    floor, run = engine_string(floor_engine), engine_string(run_engine)
    if floor is None or run is None:
        return False
    return floor == run or floor in FLOOR_ENGINE_EQUIVALENTS.get(run, frozenset())


def admit(stored: StoredFloor, identity: Identity, input_kind: str) -> StoredFloor:
    """Hold the stored floor to the run, or refuse the run with ``RunRefused`` (module docstring)."""
    found = stored.found
    if stored.word is not None or found is None:
        raise RunRefused(UNUSABLE)
    recipe = dict(found["recipe"])
    if (
        set(recipe) != {"id", "version"}
        or recipe["id"] != steps.FLOOR_RECIPE_ID
        or not isinstance(recipe["version"], str)
        or recipe["version"] not in steps.FLOOR_VERSIONS_ACCEPTED
    ):
        raise RunRefused(VERSION_REFUSED)
    engine = {"package": "eegprep", "version": versions.distribution_version("eegprep")}
    if not engine_admitted(found["engine"], engine):
        raise RunRefused(ENGINE_DIFFERS)
    dataset = {
        "id": identity.dataset_id,
        "version": identity.dataset_version,
        "source_commit": identity.source_commit,
    }
    if dict(found["dataset"]) != dataset:
        raise RunRefused(DATASET_DIFFERS)
    if found["input"] != input_kind:
        raise RunRefused(INPUT_DIFFERS)
    return stored


def refused(detail: str) -> RecordingError:
    return RecordingError(FLOOR_REFUSED, STEP, detail)


def document_for(stored: StoredFloor, path: str) -> dict[str, Any]:
    """A copy of the recording's document in the stored file, or ``floor_refused`` /
    ``recording_absent``. The copy is the recording's own: nothing it does reaches the shared file."""
    index = stored.by_path.get(path)
    if index is None or stored.found is None:
        raise refused(RECORDING_ABSENT)
    return copy.deepcopy(stored.found["recordings"][index])


def replayed(loaded: Loaded, document: Mapping[str, Any]) -> FloorResult:
    """The floor's result on the recording, rebuilt from its stored decisions under nemar-ica's name.
    Consumes ``loaded.eeg``. A recording the floor failed or skipped ends as the floor's row says;
    every other refusal is ``floor_refused`` at ``floor_decisions`` (module docstring). The document
    is held to itself here (``record_mismatch``), and ``replay`` holds it again, which then cannot
    refuse it."""
    try:
        decisions.verify(document)
    except decisions.DecisionsError as error:
        raise refused(RECORD_MISMATCH) from error
    if decisions.succeeded(document) and canonical_json(loaded.inputs) != canonical_json(
        document["inputs"]
    ):
        raise refused(INPUT_MISMATCH)
    try:
        return replay.replay(
            loaded, document, recipe_id=steps.RECIPE_ID, recipe_version=steps.RECIPE_VERSION
        )
    except replay.ReplayMismatch as error:
        raise refused(REPLAY_MISMATCH) from error


def input_digest(inputs: Any) -> str:
    """The SHA-256 of the canonical JSON of the inputs a floor read (the record's ``inputs``: each file
    or store with its content digest, and the locations digest), as ``sha256:<hex>``."""
    return "sha256:" + hashlib.sha256(canonical_json(inputs).encode("utf-8")).hexdigest()


def lineage(
    stored: StoredFloor | None,
    document: Mapping[str, Any] | None,
    plan_hash: str,
    inputs: Any,
    image_digest: str | None,
) -> dict[str, Any]:
    """Where a recording's floor came from (``extensions.nemar.ica.floor``): ``source`` ``stored`` with
    the parent engine, the stored file's SHA-256, the floor record's content digest, its plan hash,
    the digest of the inputs it read and the image it ran in; or ``in_job``, the floor run here,
    with this run's plan hash of the floor's part, inputs and image, and no file or record."""
    recipe = {"id": steps.FLOOR_RECIPE_ID, "version": steps.FLOOR_VERSION}
    if stored is None or document is None:
        return {
            "source": SOURCE_IN_JOB,
            "recipe": recipe,
            "file_sha256": None,
            "record_content_sha256": None,
            "plan_hash": plan_hash,
            "input_digest": input_digest(inputs),
            "image_digest": image_digest,
        }
    found = stored.found or {}
    return {
        "source": SOURCE_STORED,
        "recipe": dict(found["recipe"]),
        "file_sha256": stored.sha256,
        "record_content_sha256": document["record"]["content_sha256"],
        "plan_hash": document["plan_hash"],
        "input_digest": input_digest(document["inputs"]),
        "image_digest": found["image_digest"],
        "engine": dict(found["engine"]),
    }


def in_job_facts() -> dict[str, Any]:
    """What the dataset record says when the floor ran in the job."""
    return {
        "source": SOURCE_IN_JOB,
        "recipe": {"id": steps.FLOOR_RECIPE_ID, "version": steps.FLOOR_VERSION},
    }
