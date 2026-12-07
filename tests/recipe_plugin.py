"""The pytest plugin of the recipe tests: the runtime gate, the shared fixtures, the recipe SIF.

It is a plugin, registered by ``tests/conftest.py``, and not a ``conftest.py`` of its own in
``tests/recipes`` and ``tests/e2e``: pytest imports every ``conftest.py`` that has no package around
it under the one module name ``conftest``, and ``tests/launcher/test_runtime_config.py`` imports the
names it needs from that module, so a second one would shadow the first and break it.

The recipes run in the lock's ``runtime`` environment (see ``tests/recipe_support.py``). Where
eegprep is not installed, the modules of ``tests/recipes`` that need it are left uncollected, with a
line in the report header that says so; in CI ``NEMAR_REQUIRE_RUNTIME=1`` turns that into a failure.
The recipe image's SIF for the launch end to end comes from ``NEMAR_RECIPE_SIF``: CI builds the
image into a SIF and points the variable at it (``.github/workflows/image-nemar-python.yml``, which
also sets ``NEMAR_REQUIRE_RECIPE_SIF=1`` so that a missing file is a failure there); anywhere else
the container half of the end-to-end test skips with a stated reason.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from recipe_support import NO_RUNTIME_REASON, REQUIRE, ROOT, RUNTIME

RECIPE_TESTS = ROOT / "tests" / "recipes"
# Modules that import nothing from the runtime environment run everywhere.
NEEDS_NO_RUNTIME = frozenset(
    {"test_upstream_first.py", "test_eeg_fixture.py", "test_files.py", "test_naming.py"}
)


def pytest_ignore_collect(collection_path: Path, config) -> bool | None:
    if RUNTIME or REQUIRE or RECIPE_TESTS not in collection_path.parents:
        return None
    if collection_path.name.startswith("test_") and collection_path.name not in NEEDS_NO_RUNTIME:
        return True
    return None


def wants_network(expression: str) -> bool:
    """Whether a ``-m`` expression selects the ``network`` tests (``-m network``, not ``-m "not network"``)."""
    words = expression.replace("(", " ").replace(")", " ").split()
    return any(
        word == "network" and (position == 0 or words[position - 1] != "not")
        for position, word in enumerate(words)
    )


def pytest_collection_modifyitems(config, items) -> None:
    """The ``network`` tests read the public Zarr serving copy: they run only when asked for."""
    if wants_network(config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="reads the public Zarr serving copy: select with `-m network`")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


def pytest_report_header(config) -> str | None:
    if RUNTIME or REQUIRE:
        return None
    return "tests/recipes: modules that need the runtime are not collected. " + NO_RUNTIME_REASON


@pytest.fixture(scope="session")
def fixture_result():
    """The floor on the fixture recording, run once; tests read it and never change it.

    One thread, as the command runs it: the decisions the golden files pin are made under that pin.
    """
    from nemar_process.common import determinism
    from nemar_process.nemar_floor import process
    from recipe_support import loaded_fixture

    with determinism.pinned_threads():
        return process(loaded_fixture())


@pytest.fixture(scope="session")
def floor_product(tmp_path_factory):
    """The floor's files and record for the fixture recording, written once: (directory, product)."""
    from nemar_process.common import determinism, io
    from nemar_process.nemar_floor import RECIPE
    from recipe_support import DATASET, loaded_fixture, make_context

    directory = tmp_path_factory.mktemp("product")
    (recording,) = io.discover(DATASET)
    with determinism.pinned_threads():
        product = RECIPE.run_recording(
            recording, make_context(), directory, loaded=loaded_fixture()
        )
    return directory, product


@pytest.fixture(scope="session")
def multi(tmp_path_factory):
    """A dataset of three recordings (the fixture and two short sets), never written to by tests."""
    from recipe_support import multi_dataset

    return multi_dataset(tmp_path_factory.mktemp("multi") / "on007823")


@pytest.fixture(scope="session", autouse=True)
def one_at_a_time_in_this_process(tmp_path_factory):
    """A run in the test session's own process is a job granted one CPU and 512 MiB, laid out as
    ``/proc/self/cgroup`` and ``/sys/fs/cgroup`` are, so ``auto`` runs one recording at a time there
    (``nemar_floor/parallel.py``). The memory is what forces it: one CPU keeps three Zarr readers busy,
    and 512 MiB holds the command's process (256) and less than one worker (at least 320); the test
    ``test_a_run_in_the_tests_own_process_is_a_job_of_one_worker`` holds it. The workers of a wider run
    are processes of their own, which neither a recipe a test registers nor anything a test changes in
    this process (a stand-in, a clock) reaches. Session-wide, so module fixtures that run the command
    see it too. A run a test starts as a process of its own reads the machine's cores and memory, and
    the tests of the width are ``test_floor_parallel.py``. Nothing is done where the recipes are not
    installed."""
    if not RUNTIME:
        yield
        return
    from nemar_process.common import width

    root = tmp_path_factory.mktemp("one-worker-job")
    (root / "proc" / "self").mkdir(parents=True)
    (root / "proc" / "self" / "cgroup").write_text("0::/\n", encoding="utf-8")
    group = root / "sys" / "fs" / "cgroup"
    group.mkdir(parents=True)
    (group / "cpu.max").write_text("100000 100000\n", encoding="ascii")
    (group / "memory.max").write_text("{}\n".format(512 << 20), encoding="ascii")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(width, "ROOT", root)
        yield


# The real ``parallel.fix_malloc_thresholds``, kept while the session's stand-in replaces it.
REAL_FIX: dict[str, Callable[[], bool]] = {}


@pytest.fixture(scope="session", autouse=True)
def malloc_thresholds_left_to_their_test():
    """The floor's ``prepare`` and ``run_recording`` fix glibc's malloc thresholds
    (``parallel.fix_malloc_thresholds``), a setting of the whole process that ``mallopt`` cannot undo
    (the dynamic mmap threshold stays off): once one test reached them, every later test of the
    session ran with the fixed thresholds, and the recipe tests ran far slower under glibc. So in the
    test session's own process the call is an environment switch that sets nothing and returns False;
    the floor's code is unchanged. A test marked ``real_malloc_thresholds`` gets the real function
    (``real_malloc_thresholds_for_marked``), and a run a test starts as a process of its own always
    has it. Nothing is done where the recipes are not installed."""
    if not RUNTIME:
        yield
        return
    from nemar_process.nemar_floor import parallel

    REAL_FIX["fix_malloc_thresholds"] = parallel.fix_malloc_thresholds
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel, "fix_malloc_thresholds", lambda: False)
        yield


@pytest.fixture(autouse=True)
def real_malloc_thresholds_for_marked(request):
    """The real ``parallel.fix_malloc_thresholds`` for a test marked ``real_malloc_thresholds``."""
    if not RUNTIME or request.node.get_closest_marker("real_malloc_thresholds") is None:
        yield
        return
    from nemar_process.nemar_floor import parallel

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel, "fix_malloc_thresholds", REAL_FIX["fix_malloc_thresholds"])
        yield


@pytest.fixture
def cli(capsys):
    """Run the command in this process: (exit code, standard output, standard error)."""
    from nemar_process import cli as command

    def call(*argv):
        code = command.main([str(a) for a in argv])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return call


RECIPE_SIF_REQUIRED = os.environ.get("NEMAR_REQUIRE_RECIPE_SIF") == "1"
RECIPE_SIF_GIVEN = os.environ.get("NEMAR_RECIPE_SIF")
RECIPE_SIF_SKIP_REASON = (
    "NEMAR_RECIPE_SIF is not set: the image workflow builds the nemar-python image into a SIF "
    "and runs this test against it"
)


@pytest.fixture(scope="session")
def recipe_sif() -> Path:
    if not RECIPE_SIF_GIVEN:
        if RECIPE_SIF_REQUIRED:
            pytest.fail(RECIPE_SIF_SKIP_REASON)
        pytest.skip(RECIPE_SIF_SKIP_REASON)
    path = Path(RECIPE_SIF_GIVEN)
    assert path.is_file(), "NEMAR_RECIPE_SIF is not a file"
    return path
