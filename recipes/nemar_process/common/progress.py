"""The run's local progress file: what the launcher needs to report live progress (ADR 0134 decision 3).

The recordings table gets a row only when a recording ends, so it cannot say how many recordings the run
found or which step the running one is in. This module writes that, in one small file the launcher
reads from outside the container: ``$NEMAR_OUT/.nemar-progress/progress.json``.

* When discovery ends: the recipe, its checkpoint map, where its recordings table is, and how many
  recordings the run will process (every one of them gets exactly one row).
* When a recording starts, and each time one of its steps starts (``errors.guarded`` calls
  ``step_started``): that recording's path and the step.

A run that processes several recordings at once (``cli.py``, a recipe's ``width``) keeps the format
and names at most one running recording, as the launcher's reader requires: the earliest started
of those still running, with its current step. The workers that run them have no tracker; each step
start is relayed to the run's own process (``relay``), which writes the file.

The recipe opens no network connection for this; the file is plain JSON written to a temporary file and
moved into place (``files.write_text``), so a reader sees the old file or the new one. A write that fails
turns the tracker off for the rest of the run and prints one fixed line: progress is a view for
operators, never a reason for a recording to fail. The directory is removed when the run ends.

Standard library only.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from nemar_process.common import files

if TYPE_CHECKING:
    from nemar_process.common.recipe import Recipe

FORMAT = "nemar.recipe-progress.v1"
DIRECTORY = ".nemar-progress"
FILE = "progress.json"


def location(root: Path) -> Path:
    """Where a run whose ``NEMAR_OUT`` is ``root`` writes its progress file."""
    return root / DIRECTORY / FILE


class Tracker:
    """Writes the progress file of one run. Every method returns quietly; none ever raises."""

    def __init__(self, root: Path, recipe: Recipe, table: Path) -> None:
        self._root = root
        self._path = location(root)
        self._recipe = recipe
        self._table = PurePosixPath(*table.relative_to(root).parts).as_posix()
        self._discovered: int | None = None
        # the recordings running, in the order they started, each with its current step
        self._running: dict[str, str | None] = {}
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def discovered(self, count: int) -> None:
        self._discovered = count
        self._write()

    def started(self, path: str, alongside: bool = False) -> None:
        """A recording starts: in place of any running one, or ``alongside`` those running (a run
        of several at once), after them in the order of starts."""
        if not alongside:
            self._running.clear()
        self._running.pop(path, None)
        self._running[path] = None
        if alongside:
            self._write_if_named(path)
        else:
            self._write()

    def step_started(self, step: str) -> None:
        """A step of the one recording a run of one at a time is running starts."""
        if len(self._running) != 1:
            return  # nothing running (or several, which name their recording: ``step_of``)
        (path,) = self._running
        self.step_of(path, step)

    def step_of(self, path: str, step: str) -> None:
        """A step of the running recording at ``path`` starts."""
        if path not in self._running or self._running[path] == step:
            return  # not running, or the same step again: the file already says it
        self._running[path] = step
        self._write_if_named(path)

    def ended(self, path: str | None = None) -> None:
        """The recording at ``path`` ended (every running one when no path is given)."""
        if path is None:
            self._running.clear()
            self._write()
            return
        if path not in self._running:
            return
        named = self._named()
        del self._running[path]
        if named == path:
            self._write()  # the next earliest is named now, or none

    def _named(self) -> str | None:
        return next(iter(self._running), None)

    def _write_if_named(self, path: str) -> None:
        if self._named() == path:
            self._write()  # a later recording's start or step changes nothing the file says

    def close(self) -> None:
        """Remove the directory: the run is over, and its table and record say the rest."""
        self._active = False
        shutil.rmtree(self._path.parent, ignore_errors=True)

    def document(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "recipe": {"id": self._recipe.id, "version": self._recipe.version},
            "checkpoints": [
                {"checkpoint": name, "steps": list(steps)}
                for name, steps in self._recipe.checkpoints
            ],
            "table": self._table,
            "discovered": self._discovered,
            "running": [
                {"path": path, "step": self._running[path]}
                for path in list(self._running)[:1]  # the earliest started, or none
            ],
        }

    def _write(self) -> None:
        if not self._active or self._discovered is None:
            return
        try:
            text = json.dumps(self.document(), separators=(",", ":"), allow_nan=False)
            files.write_text(self._path, text)
        except (OSError, ValueError) as error:
            self._active = False
            sys.stderr.write("progress_file_disabled: {}\n".format(type(error).__name__))


_TRACKER: Tracker | None = None
# Where a worker process sends each step start of the recording it runs (``relay``), or None.
_RELAY: Callable[[str], None] | None = None


def begin(recipe: Recipe, out: Path, table: Path) -> Tracker | None:
    """The tracker of a run, or None: a recipe with no checkpoint map, no ``NEMAR_OUT``, an ``--out`` that
    is not inside it (the launcher reads the file under ``NEMAR_OUT`` only), or an ``--out`` that would
    hold the progress directory (``--out`` is ``NEMAR_OUT`` itself: the product tree is never touched)
    writes no progress file."""
    global _TRACKER
    _TRACKER = None
    given = os.environ.get("NEMAR_OUT")
    if not recipe.checkpoints or not given:
        return None
    root = Path(given).resolve()
    try:
        table.resolve().relative_to(root)
        out.resolve().relative_to(root)
    except ValueError:
        return None
    if location(root).parent.is_relative_to(out.resolve()):
        return None
    _TRACKER = Tracker(root, recipe, table.resolve())
    return _TRACKER


def end() -> None:
    """The run is over: remove the progress directory and forget the tracker."""
    global _TRACKER
    tracker, _TRACKER = _TRACKER, None
    if tracker is not None:
        tracker.close()


def step_started(step: str) -> None:
    """A step of the running recording starts (``errors.guarded``). Never raises."""
    tracker = _TRACKER
    if tracker is not None:
        # progress never fails a recording: _write already turns the tracker off on a write error,
        # and anything else is dropped here
        with contextlib.suppress(Exception):
            tracker.step_started(step)
    send = _RELAY
    if send is not None:
        with contextlib.suppress(Exception):
            send(step)


def relay(send: Callable[[str], None] | None) -> None:
    """In a worker process of a run: send each step start of the recording it runs with ``send``
    (to the run's own process, which writes the file); None stops it."""
    global _RELAY
    _RELAY = send
