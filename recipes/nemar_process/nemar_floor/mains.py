"""The dataset's mains: the one power-line frequency the floor's line-noise step may clean.

A dataset has one mains, 50 or 60 Hz, or none. The recordings decide it, then the dataset's declared
value, then nothing (docs/recipes.md, "The dataset's mains"):

1. Before any recording is processed, a survey (``survey``) measures the floor's own line-noise
   excess ``L`` (``qc.line_noise_excess``) at 50 and at 60 Hz on every recording of the dataset, on
   the copy the line-noise step receives (after the drift filter), also in a run restricted to some
   recordings, so that a rerun of a sample gets the same mains. A recording that cannot be opened
   for a permanent reason gives no vote and is counted by its failure code (``unopened``).
   A recording over the load bound is reported under ``unopened.platform``. Other transient
   failures end the run (``survey``).
2. Each recording votes at each of the two frequencies (``votes_of``): a notch vote where ``L`` is at
   most ``steps.MAINS_NOTCH_VOTE_DB`` (the source filtered that frequency out, which a site does to
   its own mains); a line vote where ``L`` is at least ``steps.MAINS_LINE_VOTE_DB``, plain when no
   stimulation frequency the recording declares has a whole multiple within
   ``steps.MAINS_HARMONIC_HZ`` of the frequency, and with harmonic when one has (a response to the
   stimulation would stand there too).
3. The counts decide (``decide``). A count ``a`` for one frequency against ``b`` for the other decides
   for the first when ``a`` is at least ``steps.MAINS_MIN_VOTES`` and at least
   ``steps.MAINS_VOTE_RATIO`` times ``b``. The mains is the first of: the notch votes decide and their
   count is at least ``steps.MAINS_NOTCH_SHARE`` of the surveyed recordings (basis ``notch``); the
   plain line votes decide (``line``); the plain line votes and those with harmonic, added, decide
   (``line_with_harmonic``); the dataset's declared value (``declared``: the recordings could not
   decide, and nothing they show confirms the value); none (``undetermined``).

The declared value is the ``PowerLineFrequency`` the recordings' metadata state, when it is 50 or 60
and every recording that states one states the same (``declared_value``). It decides only when the
recordings cannot: a converter's default is a declared value too.

``block`` is what the dataset record states (``extensions.nemar.mains``), and ``Mains`` what every
recording is processed with. Nothing here changes a sample or fits anything.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nemar_process.common import errors, qc
from nemar_process.common.errors import RecordingError
from nemar_process.common.io import Loaded
from nemar_process.common.recipe import PrepareRefused
from nemar_process.nemar_floor import steps

NOTCH, LINE, LINE_WITH_HARMONIC, DECLARED, UNDETERMINED = steps.MAINS_BASES
# The three kinds of vote, in the order the rule reads them.
VOTE_KINDS = (NOTCH, LINE, LINE_WITH_HARMONIC)
# The bases under which the recordings decided the mains.
SURVEYED_BASES = (NOTCH, LINE, LINE_WITH_HARMONIC)
BLOCK_KEYS = (
    "mains_hz",
    "basis",
    "surveyed",
    "votes",
    "declared_hz",
    "declared_differs",
    "stimulation_harmonic_at_mains",
    "unopened",
)


@dataclass(frozen=True)
class Mains:
    """The dataset's mains as a recording is processed with it: the frequency (None when the dataset
    has none) and the basis word."""

    hz: int | None
    basis: str

    def __post_init__(self) -> None:
        if self.basis not in steps.MAINS_BASES:
            raise ValueError("a basis is one of {}".format(", ".join(steps.MAINS_BASES)))
        if (self.hz is None) != (self.basis == UNDETERMINED):
            raise ValueError("a dataset has a mains unless its basis is undetermined")
        if self.hz is not None and (
            isinstance(self.hz, bool) or self.hz not in qc.LINE_FREQUENCIES
        ):
            raise ValueError("a mains is 50 or 60 Hz")


@dataclass(frozen=True)
class Surveyed:
    """What the survey read of one recording: its excess at 50 and 60 Hz (None where it has no value),
    the stimulation frequencies it declares and the power-line frequency its metadata state."""

    excess: Mapping[int, float | None]
    stimulation_hz: tuple[float, ...] = ()
    declared: float | int | None = None


def empty_votes() -> dict[str, dict[int, int]]:
    return {kind: dict.fromkeys(qc.LINE_FREQUENCIES, 0) for kind in VOTE_KINDS}


def stimulation_frequencies(trial_types: Any) -> tuple[float, ...]:
    """The stimulation frequencies a recording declares: the keys of its store's ``trial_types`` in
    the serving index that read as numbers between 3 and 45, in ascending order. Anything else (no
    mapping, a key that is a word) declares none."""
    if not isinstance(trial_types, Mapping):
        return ()
    low, high = steps.MAINS_STIMULATION_HZ
    found = set()
    for key in trial_types:
        try:
            value = float(key)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and low <= value <= high:
            found.add(value)
    return tuple(sorted(found))


def harmonic_at(stimulation_hz: Iterable[float], frequency: float) -> bool:
    """Whether a stimulation frequency has a whole multiple within ``steps.MAINS_HARMONIC_HZ`` of
    ``frequency``."""
    for stimulation in stimulation_hz:
        multiple = max(1, round(frequency / stimulation)) * stimulation
        if abs(multiple - frequency) <= steps.MAINS_HARMONIC_HZ:
            return True
    return False


def votes_of(
    excess: Mapping[int, float | None], stimulation_hz: Sequence[float] = ()
) -> dict[int, str]:
    """One recording's votes: for each of 50 and 60 Hz at which its excess votes, the kind of vote."""
    found: dict[int, str] = {}
    for frequency in qc.LINE_FREQUENCIES:
        value = excess.get(frequency)
        if value is None:
            continue
        if value <= steps.MAINS_NOTCH_VOTE_DB:
            found[frequency] = NOTCH
        elif value >= steps.MAINS_LINE_VOTE_DB:
            found[frequency] = (
                LINE_WITH_HARMONIC if harmonic_at(stimulation_hz, frequency) else LINE
            )
    return found


def measured(excess: Mapping[int, float | None]) -> bool:
    """Whether a recording counts as surveyed: its excess has a value at 50 or at 60 Hz."""
    return any(excess.get(frequency) is not None for frequency in qc.LINE_FREQUENCIES)


def declared_value(stated: Iterable[float | int | None]) -> int | None:
    """The dataset's declared mains: the one value the recordings that state a power-line frequency
    state, when it is 50 or 60; None when none states one, they disagree, or it is another value."""
    values = {float(value) for value in stated if value is not None and not isinstance(value, bool)}
    if len(values) != 1:
        return None
    (value,) = values
    return int(value) if value in qc.LINE_FREQUENCIES else None


def _decided(counts: Mapping[int, int]) -> int | None:
    """The frequency a pair of counts decides for, or None: a count of at least
    ``steps.MAINS_MIN_VOTES`` that is at least ``steps.MAINS_VOTE_RATIO`` times the other's."""
    first, second = qc.LINE_FREQUENCIES
    for winner, other in ((first, second), (second, first)):
        if (
            counts[winner] >= steps.MAINS_MIN_VOTES
            and counts[winner] >= steps.MAINS_VOTE_RATIO * counts[other]
        ):
            return winner
    return None


def decide(votes: Mapping[str, Mapping[int, int]], surveyed: int, declared: int | None) -> Mains:
    """The mains and its basis from the six counts, the number surveyed and the declared value."""
    by_notch = _decided(votes[NOTCH])
    if by_notch is not None and votes[NOTCH][by_notch] >= steps.MAINS_NOTCH_SHARE * surveyed:
        return Mains(by_notch, NOTCH)
    by_line = _decided(votes[LINE])
    if by_line is not None:
        return Mains(by_line, LINE)
    together = {
        frequency: votes[LINE][frequency] + votes[LINE_WITH_HARMONIC][frequency]
        for frequency in qc.LINE_FREQUENCIES
    }
    by_both = _decided(together)
    if by_both is not None:
        return Mains(by_both, LINE_WITH_HARMONIC)
    if declared is not None:
        return Mains(declared, DECLARED)
    return Mains(None, UNDETERMINED)


def block_of(
    recordings: Iterable[Surveyed], unopened: Mapping[str, int] | None = None
) -> dict[str, Any]:
    """The dataset's mains block from what the survey read of each recording it could open: the mains
    or null, the basis, the six counts, the number surveyed, the declared value or null, whether the
    declared value differs from a mains the recordings decided, whether any recording declares a
    stimulation frequency with a whole multiple within 0.5 Hz of the mains, and ``unopened``: the
    recordings that gave no vote because they could not be opened, counted by permanent failure code."""
    listed = list(recordings)
    votes = empty_votes()
    surveyed = 0
    for recording in listed:
        if measured(recording.excess):
            surveyed += 1
        for frequency, kind in votes_of(recording.excess, recording.stimulation_hz).items():
            votes[kind][frequency] += 1
    declared = declared_value(recording.declared for recording in listed)
    mains = decide(votes, surveyed, declared)
    return {
        "mains_hz": mains.hz,
        "basis": mains.basis,
        "surveyed": surveyed,
        "votes": {
            kind: {str(frequency): votes[kind][frequency] for frequency in qc.LINE_FREQUENCIES}
            for kind in VOTE_KINDS
        },
        "declared_hz": declared,
        "declared_differs": (
            declared is not None and mains.basis in SURVEYED_BASES and declared != mains.hz
        ),
        "stimulation_harmonic_at_mains": mains.hz is not None
        and any(harmonic_at(recording.stimulation_hz, mains.hz) for recording in listed),
        "unopened": dict(sorted((unopened or {}).items())),
    }


def valid_platform_reasons(platform: Any) -> bool:
    if not isinstance(platform, Mapping) or set(platform) != {errors.OUT_OF_MEMORY}:
        return False
    memory = platform[errors.OUT_OF_MEMORY]
    if not isinstance(memory, Mapping) or set(memory) != {"channel_samples", "granted_mib"}:
        return False
    sizes = memory["channel_samples"]
    grant = memory["granted_mib"]
    return (
        isinstance(sizes, list)
        and bool(sizes)
        and all(type(size) is int and size > 0 for size in sizes)
        and (grant is None or (type(grant) is int and grant >= 0))
    )


def held(block: Any) -> dict[str, Any]:
    """A mains block as ``block_of`` writes it, or ``ValueError``: what a run hands its recordings and
    a merge reads from its inputs is checked before it is used."""
    if not isinstance(block, Mapping) or tuple(sorted(block)) != tuple(sorted(BLOCK_KEYS)):
        raise ValueError("the mains block is not of its format")
    try:
        of(block)  # the mains and its basis agree
    except TypeError as error:
        raise ValueError("the mains block is not of its format") from error
    votes = block["votes"]
    if not isinstance(votes, Mapping) or sorted(votes) != sorted(VOTE_KINDS):
        raise ValueError("the mains block is not of its format")
    counts = [block["surveyed"]]
    for kind in VOTE_KINDS:
        pair = votes[kind]
        if not isinstance(pair, Mapping) or sorted(pair) != sorted(
            str(frequency) for frequency in qc.LINE_FREQUENCIES
        ):
            raise ValueError("the mains block is not of its format")
        counts += list(pair.values())
    if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in counts):
        raise ValueError("the mains block is not of its format")
    declared = block["declared_hz"]
    if declared is not None and (isinstance(declared, bool) or declared not in qc.LINE_FREQUENCIES):
        raise ValueError("the mains block is not of its format")
    if not all(
        isinstance(block[key], bool)
        for key in ("declared_differs", "stimulation_harmonic_at_mains")
    ):
        raise ValueError("the mains block is not of its format")
    unopened = block["unopened"]
    if not isinstance(unopened, Mapping):
        raise ValueError("the mains block is not of its format")
    for code, value in unopened.items():
        valid = (
            valid_platform_reasons(value)
            if code == "platform"
            else isinstance(code, str)
            and code not in TRANSIENT_CODES
            and type(value) is int
            and value >= 1
        )
        if not valid:
            raise ValueError("the mains block is not of its format")
    return dict(block)


def of(block: Mapping[str, Any]) -> Mains:
    """The ``Mains`` a block states."""
    return Mains(block["mains_hz"], block["basis"])


def alone(excess: Mapping[int, float | None], declared: float | int | None) -> Mains:
    """The mains of a dataset of this one recording: one recording's votes never decide (a count of
    at least two does), so it is the recording's declared value when that is 50 or 60, else none.
    What a recording processed outside a run (no survey) is processed with."""
    return of(block_of([Surveyed(excess, (), declared)]))


def excess_of(loaded: Loaded) -> dict[int, float | None]:
    """The floor's own excess at 50 and 60 Hz on the copy the line-noise step receives: the floor's
    first four steps on the loaded recording (which it consumes), then ``qc.line_noise_excess``."""
    from nemar_process.common import plan as plans
    from nemar_process.nemar_floor import pipeline

    recipe = plans.Plan(steps.RECIPE_ID, steps.RECIPE_VERSION)
    opened = pipeline.open_recording(recipe, loaded)
    work, _kept, _flat = pipeline.flatline(recipe, opened.take(), opened.signal_names)
    work, _drift = pipeline.drift(recipe, work)
    # guarded as ``pipeline.process`` guards it: memory running out here is ``out_of_memory``
    with errors.guarded("line_noise_measure"):
        return qc.line_noise_excess(work)


# The failure codes of a recording that a rerun might not meet again: a mains decided without such a
# recording is not a function of the input, so one of them ends the run before any recording is
# processed (``PrepareRefused``).
TRANSIENT_CODES = frozenset(
    {
        errors.READ_UNAVAILABLE,
        errors.OUT_OF_MEMORY,
        errors.INTERNAL_ERROR,
        errors.DISK_ERROR,
        errors.TIME_BUDGET,
    }
)


def survey(
    readers: Iterable[tuple[Callable[[], Loaded], Sequence[float]]],
    *,
    granted_mib: int | None = None,
) -> dict[str, Any]:
    """The mains block of a dataset from its recordings: each is a function that loads it and the
    stimulation frequencies it declares.

    Only the recipe's own declared failure of a recording is caught (``RecordingError``, which a skip
    is too); anything else ends the run, as it would while a recording is processed. A recording that
    cannot be opened for a permanent reason gives no vote and is counted under its code
    (``unopened``); one that fails for a transient reason (``TRANSIENT_CODES``) ends the run with
    that code (``PrepareRefused``). A recording over the load bound gives no vote and gets its
    own failed row in the run. The declared power-line frequency is metadata: it is read from
    every recording that loads, whether or not its signal passes the floor's first steps (a recording
    whose channels are all flat still states one). Nothing of a recording is kept beyond its numbers.
    """
    found: list[Surveyed] = []
    unopened: dict[str, int] = {}
    over_bound: list[int] = []
    began = time.monotonic()
    for read, stimulation_hz in readers:
        declared: float | int | None = None
        try:
            loaded = read()
            declared = loaded.power_line_hz_declared
            excess = excess_of(loaded)
        except RecordingError as error:
            if error.code == errors.OUT_OF_MEMORY and error.detail == "exceeds_job_memory":
                over_bound.append(int(error.facts["channel_samples"]))
            elif error.code in TRANSIENT_CODES:
                raise PrepareRefused(error.code) from error
            else:
                unopened[error.code] = unopened.get(error.code, 0) + 1
            excess = dict.fromkeys(qc.LINE_FREQUENCIES)
        found.append(Surveyed(excess, tuple(stimulation_hz), declared))
    block = block_of(found, unopened)
    if over_bound:
        block["unopened"]["platform"] = {
            errors.OUT_OF_MEMORY: {
                "channel_samples": sorted(over_bound),
                "granted_mib": granted_mib,
            }
        }
    # the run's log says what the survey read and how long it took (the run is otherwise silent here)
    sys.stderr.write(
        "survey recordings={} surveyed={} unopened={} mains={} basis={} seconds={:.1f}\n".format(
            len(found),
            block["surveyed"],
            sum(unopened.values()) + len(over_bound),
            block["mains_hz"],
            block["basis"],
            time.monotonic() - began,
        )
    )
    sys.stderr.flush()
    return block
