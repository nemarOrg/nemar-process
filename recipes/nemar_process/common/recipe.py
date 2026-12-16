"""What a recipe is, to the command and the record builders: data and one function.

A recipe is registered in ``nemar_process.recipes.REGISTRY`` as a ``Recipe``. The command
(``cli.py``) discovers recordings, calls ``run_recording`` for each inside one failure boundary,
appends a row to the recordings table and builds the dataset record from the table, so a second
recipe gets the command, the exit codes, the failure isolation and the incremental table by
registering one of these. Everything specific to a recipe is in this object: its identity and
descriptions, the table's columns, the distributions the dataset record summarizes, the constant
list of steps the dataset record states, and the function that processes one recording.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, get_args

if TYPE_CHECKING:
    from nemar_process.common.io import Loaded, Recording

# The kinds of table column. `text` is always a string and a missing value stays the word `n/a`;
# `str` is a string or None; `int` and `float` are numbers or None.
Kind = Literal["text", "str", "int", "float"]
KINDS: tuple[Kind, ...] = get_args(Kind)

# What a recipe can read: a dataset directory (``bids``) or NEMAR's Zarr serving copy (``zarr``).
Input = Literal["bids", "zarr"]
INPUTS: tuple[Input, ...] = get_args(Input)


# The checkpoints a recipe may declare, in the order it declares the ones it has (ADR 0134 decision 2);
# `stored` follows them and only the backend sets it, so a recipe never declares it. The names and the
# limits are the progress contract's (launcher/schema/compute-progress.v1.json). There is no `figures`
# checkpoint: a plugin's views are written at `quality` (ADR 0137 decision 1).
STANDARD_CHECKPOINTS = ("import", "preprocess", "ica", "iclabel", "quality")
STORED_CHECKPOINT = "stored"
MAX_CHECKPOINTS = 8
CHECKPOINT_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
STEP_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# The words a row of the recordings table may hold as the `step` (STEP_RE, the progress contract's step
# word, which every step id and plugin name is) and the `detail` of a recording that did not succeed
# (a fixed word or an exception's class name, never a message); the command writes a fixed word in
# place of anything else (`cli.row_for`), so one recording's row cannot hold text a reader refuses.
DETAIL_RE = re.compile(r"[A-Za-z0-9_]{1,64}")
INVALID_STEP = "invalid_step"
INVALID_DETAIL = "invalid_detail"

Checkpoints = tuple[tuple[str, tuple[str, ...]], ...]


def check_checkpoints(checkpoints: Checkpoints) -> None:
    """Refuse a checkpoint map the progress contract cannot carry: none or more than eight checkpoints,
    a name that is not a standard one or out of the standard order, `stored`, a name or step the
    contract's patterns refuse, an empty checkpoint, or a step in more than one checkpoint."""
    if not 1 <= len(checkpoints) <= MAX_CHECKPOINTS:
        raise ValueError("a recipe declares between 1 and 8 checkpoints")
    names = [name for name, _steps in checkpoints]
    if STORED_CHECKPOINT in names:
        raise ValueError("stored is set by NEMAR's backend, never declared by a recipe")
    for name in names:
        if not CHECKPOINT_RE.fullmatch(name) or name not in STANDARD_CHECKPOINTS:
            raise ValueError("checkpoint {!r} is not a standard checkpoint".format(name))
    order = [STANDARD_CHECKPOINTS.index(name) for name in names]
    if order != sorted(order) or len(set(order)) != len(order):
        raise ValueError("checkpoints are declared once each, in the standard order")
    seen: set[str] = set()
    for name, steps in checkpoints:
        if not steps:
            raise ValueError("checkpoint {!r} has no step".format(name))
        for step in steps:
            if not STEP_RE.fullmatch(step):
                raise ValueError("step {!r} is not a step word".format(step))
            if step in seen:
                raise ValueError("step {!r} is in more than one checkpoint".format(step))
            seen.add(step)


def flatten(checkpoints: Checkpoints) -> tuple[str, ...]:
    """The steps of a checkpoint map, in its order."""
    return tuple(step for _name, steps in checkpoints for step in steps)


@dataclass(frozen=True)
class Column:
    """One column of the recordings table: its name, its kind, and the decimals of a float."""

    name: str
    kind: Kind
    decimals: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError("the kind of column {!r} is one of {}".format(self.name, KINDS))
        if (self.kind == "float") != (self.decimals is not None):
            raise ValueError(
                "column {!r}: a float has decimals and nothing else does".format(self.name)
            )


# A metric's name (neuroschema's ``metricName``): a recipe's own by a bare name, a plugin's by
# ``<plugin>:<name>``; at most 128 characters.
METRIC_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*(:[A-Za-z][A-Za-z0-9_-]*)?")
BARE_METRIC_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
METRIC_NAME_MAX = 128
UNIT_MAX = 32  # neuroschema's qualityMetric and distribution `unit`
DESCRIPTION_MAX = 500  # and their `description`


def _check_text(name: str, unit: str, description: str) -> None:
    if not isinstance(unit, str) or not 1 <= len(unit) <= UNIT_MAX:
        raise ValueError("metric {!r}: a unit is 1 to {} characters".format(name, UNIT_MAX))
    if not isinstance(description, str) or not 1 <= len(description) <= DESCRIPTION_MAX:
        raise ValueError(
            "metric {!r}: a description is 1 to {} characters".format(name, DESCRIPTION_MAX)
        )


@dataclass(frozen=True)
class Distribution:
    """A summary of one numeric column of the table: counts in fixed bins, with min, median, max.

    ``name`` is the key under the dataset record's ``summaryMetrics`` and the dataset ``dataQuality``
    document's ``distributions``: a recipe metric's bare name (``RecipeMetric.distribution``), or a
    plugin's ``<plugin>:<name>`` for a column the recipe fills from that plugin's metric. ``unit`` and
    ``description`` are the metric's, as its producer states them; the edges are strictly ascending
    finite numbers, at least two.
    """

    name: str
    column: str  # the table column it summarizes
    edges: tuple[float, ...]  # whole numbers for counts, fractions for a share
    unit: str
    description: str

    def __post_init__(self) -> None:
        if len(self.name) > METRIC_NAME_MAX or not METRIC_NAME_RE.fullmatch(self.name):
            raise ValueError("{!r} is not a metric name".format(self.name))
        _check_text(self.name, self.unit, self.description)
        edges = self.edges
        if len(edges) < 2 or not all(
            isinstance(edge, (int, float)) and not isinstance(edge, bool) and math.isfinite(edge)
            for edge in edges
        ):
            raise ValueError("{}: at least two finite edges".format(self.name))
        if any(low >= high for low, high in itertools.pairwise(edges)):
            raise ValueError("{}: the edges are strictly ascending".format(self.name))


@dataclass(frozen=True)
class RecipeMetric:
    """One metric a recipe writes into each recording's record (``RECIPE_METRICS``, ADR 0137 C6).

    The record holds it as a neuroschema ``qualityMetric`` with the recipe as its producer, under
    ``extensions.nemar.metrics`` (``records.recipe_metrics``): a bare name, the unit and the
    one-sentence description, and the valid range when the metric has one (``bounds``, either end
    None when open; never a quality threshold). A metric the dataset document summarizes names its
    table ``column`` and its histogram ``edges`` (both, or neither).
    """

    name: str
    unit: str
    description: str
    bounds: tuple[float | None, float | None] | None = None
    column: str | None = None
    edges: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.name) > METRIC_NAME_MAX or not BARE_METRIC_RE.fullmatch(self.name):
            raise ValueError("a recipe metric has a bare name: {!r}".format(self.name))
        _check_text(self.name, self.unit, self.description)
        if self.bounds is not None:
            low, high = self.bounds
            if low is not None and high is not None and low > high:
                raise ValueError("{}: bounds with min above max".format(self.name))
        if (self.column is None) != (self.edges is None):
            raise ValueError("{}: a column and its edges, or neither".format(self.name))
        if self.edges is not None:
            self.distribution()  # the edges are checked as a distribution's

    def distribution(self) -> Distribution:
        """The dataset summary of the metric's column; ``ValueError`` for a metric with none."""
        if self.column is None or self.edges is None:
            raise ValueError("{} is not summarized over the dataset".format(self.name))
        return Distribution(self.name, self.column, self.edges, self.unit, self.description)


def distributions_of(
    metrics: tuple[RecipeMetric, ...], names: tuple[str, ...]
) -> tuple[Distribution, ...]:
    """The distributions of the named recipe metrics, in the order named."""
    by_name = {metric.name: metric for metric in metrics}
    return tuple(by_name[name].distribution() for name in names)


@dataclass(frozen=True)
class Option:
    """A command-line option a recipe declares for ``run`` (``--ica-engine``, ``--time-budget-s``).

    ``name`` is the key the value has in the options a recipe's hooks and ``run_recording`` get;
    ``parse`` turns the text into the value (and raises ``ValueError`` for one it refuses);
    ``default`` is the value when the option is not given. Only a recipe that declares an option
    takes it: the command refuses the flag for any other (exit 2).
    """

    name: str
    flag: str
    parse: Callable[[str], Any]
    default: Any
    help: str
    choices: tuple[Any, ...] | None = None
    # A repeatable option is given as many times as wanted and its value is the tuple of what was
    # given (each parsed on its own); its default is a tuple too.
    repeatable: bool = False


def _positive_seconds(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("a time budget is a positive, finite number of seconds")
    return value


# `--time-budget-s N`: a recording is not started when the time spent plus one and a half times the
# slowest recording that has finished would pass N seconds (docs/recipes.md); the rest are skipped
# with the code `time_budget` and the run exits 9. A recipe that wants it lists it in `options`.
TIME_BUDGET_S = Option(
    "time_budget_s",
    "--time-budget-s",
    _positive_seconds,
    None,
    "seconds the run may take: no recording is started that would probably not finish in time",
)


# `--input bids|zarr`: which input a recipe that reads more than one is run on. The recipe is the same
# (its name, version and label do not change with it); the input decides the other arguments and what
# the records say about where the data came from (docs/recipes.md).
INPUT_OPTION = Option(
    "input",
    "--input",
    str,
    "bids",
    "what the recipe reads: bids (a dataset directory, --dataset-dir; the default) or zarr (NEMAR's "
    "Zarr serving copy over HTTPS, --zarr-base)",
    choices=INPUTS,
)


@dataclass(frozen=True)
class DatasetStep:
    """One step of the recipe as the dataset record states it: the recipe-level parameters."""

    step_id: str
    function: str
    parameters: dict[str, Any]
    description: str


@dataclass(frozen=True)
class Identity:
    """Who and what a run is about. Nothing here is guessed: an unknown is None."""

    dataset_id: str | None
    dataset_version: str | None
    source_commit: str | None
    image_digest: str | None
    run_id: str


@dataclass(frozen=True)
class RunContext:
    """Everything ``run_recording`` needs besides the recording.

    ``validator`` is the signalJourney validator, built once by the command: a validator that cannot
    be built ends the run before it starts and is not a failure of each recording.
    """

    dataset_dir: Path
    identity: Identity
    engine: dict[str, Any]
    seeds: dict[str, int]
    validator: Any
    options: Mapping[str, Any] = field(default_factory=dict)  # the values of the recipe's options
    # What a recipe whose input is not a dataset directory reads from (the Zarr source of
    # `nemar-floor --input zarr`); None for a run that reads a directory.
    source: Any = None
    # What a merge (``aggregate``) carries over from its inputs, ``Recipe.merge_inputs``; empty for a run.
    merged: Mapping[str, Any] = field(default_factory=dict)
    # What the recipe decided from the whole dataset before the first recording, ``Recipe.prepare``
    # (the floor's mains); empty for a recipe that prepares nothing, for a merge and outside a run.
    prepared: Mapping[str, Any] = field(default_factory=dict)
    max_channel_samples: int = field(kw_only=True)
    granted_mib: int | None = None


@dataclass
class RecordingProduct:
    """One recording's product: the files written into the private directory, the record, the row."""

    files: list[str]  # paths relative to the product root, the record included
    record: dict[str, Any]
    record_path: str
    row: dict[str, Any]  # table cells by column name
    # the recording's runner facts, which no file of its product holds and the job's runner file
    # does (``common/runner_facts.py``); empty for a recipe that states none
    runner: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecipeInfo:
    """A recipe's identity and the sentences its records carry."""

    id: str
    version: str
    label: str
    pipeline_description: str
    recording_description: str
    dataset_pipeline_description: str
    dataset_description: str
    pipeline_type: str = "quality-control"


class RunRefused(ValueError):
    """A run its options cannot serve, refused before anything is created (``Recipe.bind_options``):
    ``word`` is one fixed word. The command prints ``run_refused: <word>`` and exits 2 (usage), and
    nothing is written."""

    def __init__(self, word: str) -> None:
        super().__init__(word)
        self.word = word


class PrepareRefused(Exception):
    """What a recipe decides from the whole dataset before any recording could not be decided
    (``Recipe.prepare``): ``word`` is one fixed word, the failure code of the recording that stopped
    it. The command prints ``prepare_refused: <word>``, exits as for a dataset it cannot read (6),
    and writes no table and no record, so nothing of the run is keyed."""

    def __init__(self, word: str) -> None:
        super().__init__(word)
        self.word = word


@dataclass(frozen=True)
class DatasetDocument:
    """A file at the root of a product that a recipe builds from what the run already wrote.

    ``suffix`` and ``extension`` name it (``naming.dataset_path``: ``desc-<label>_<suffix>.<ext>``).
    ``render`` is called by the command after the last recording and before the dataset record, with
    the recipe, the product directory, the typed rows of the recordings table, the run's context and
    the table's ``location``, ``sha256`` and ``size``, and returns the file's text. The command writes
    it, lists it in the dataset record (``extensions.nemar.dataset_files``) and, in ``aggregate``,
    rebuilds it from the merged product instead of copying an input's. A ``render`` that raises a
    ``ValueError`` ends the run with exit 1 and ``internal_error: DatasetDocumentRefused <file> <word>``
    (the error's ``reason`` when it has one, else its class name), and no dataset record is written.
    """

    suffix: str
    extension: str
    render: Callable[
        [Recipe, Path, Sequence[Mapping[str, Any]], RunContext, Mapping[str, Any]], str
    ]

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", self.suffix) or self.extension not in (
            "json",
            "tsv",
        ):
            raise ValueError("a dataset document is named by a BIDS suffix and json or tsv")


class RunRecording(Protocol):
    """The function that processes one recording into a private directory.

    ``loaded`` is for tests, which hand in a recording they changed in memory; the command passes
    nothing and the function loads the recording itself.
    """

    def __call__(
        self,
        recording: Recording,
        context: RunContext,
        directory: Path,
        *,
        loaded: Loaded | None = None,
    ) -> RecordingProduct: ...


def _nothing_extra(options: Mapping[str, Any]) -> dict[str, Any]:
    return {}


def _no_preflight(options: Mapping[str, Any]) -> None:
    return None


def _no_gate(rows: Sequence[Mapping[str, Any]], out: Path) -> dict[str, Any] | None:
    return None


def _nothing_merged(
    inputs: Sequence[tuple[Mapping[str, Any], Path]],
) -> dict[str, Any]:
    return {}


def _no_record_extras(context: RunContext) -> dict[str, Any]:
    return {}


def _nothing_prepared(context: RunContext) -> dict[str, Any]:
    return {}


def _no_table_extras(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {}


def _options_as_given(options: Mapping[str, Any], identity: Identity) -> dict[str, Any]:
    return dict(options)


def _one_at_a_time(
    options: Mapping[str, Any],
    environ: Mapping[str, str],
    recordings: Sequence[Any],
    memory_mib: int | None,
    bound: int,
) -> int:
    return 1


@dataclass(frozen=True)
class Recipe:
    """A registered recipe: its identity, its table, and the function that processes a recording.

    The fields after ``run_recording`` are hooks, each with the value that leaves a run as it was,
    so the floor sets none of them. ``options`` are the flags the recipe adds to ``run``; every hook
    that takes ``options`` gets their values (defaults filled in), as ``RunContext.options`` does.

    * ``threads``: how many threads every pool is pinned to, a runner fact that the job's runner file
      states (``common/runner_facts.py``) and no record does; a number, or a function of the options
      (one engine may need more than another).
    * ``seeds``: ``(name, value)`` pairs of the recipe's own (a tuple, so the recipe stays hashable), added to the engine's (``determinism.SEEDS``) in every
      record; a name the engine already has is refused.
    * ``engine_extra``: fields added to the engine stamp (versions, the engine chosen); a field the
      stamp already has, or one that holds a runner fact, is refused.
    * ``preflight``: raises ``EngineUnavailable`` when the engine cannot run here. The command calls
      it once, before it creates anything, and ends the run with exit 8 if it raises.
    * ``input``: what this value of the recipe reads. ``"bids"`` is a dataset directory
      (``--dataset-dir``); ``"zarr"`` is NEMAR's Zarr serving copy over HTTPS (``--zarr-base``), and
      the command then refuses ``--dataset-dir`` and requires the dataset id, version and source
      commit.
    * ``variants``: the same recipe reading another input, each its own ``Recipe`` (its own options,
      steps and hooks) with this one's name, version and label, and each reading an input of its own;
      ``--input`` (``INPUT_OPTION``, which the recipe lists in ``options``) chooses among this value
      and its variants (``reading``). A variant has none of its own.
    * ``dataset_documents``: files at the root of the product that the recipe builds from the
      recordings' files and the table (``DatasetDocument``); none by default. A variant declares the
      same names.
    * ``dataset_extras``: keys added to ``extensions.nemar`` of the dataset record, read after the
      last recording (what a recipe that reads a remote source says about it). The runner facts they
      hold are taken out and go to the job's runner file (``cli.finalize``).
    * ``data_gate``: from the typed rows of the recordings table and the product directory (its
      records written), after the last recording, the
      recipe's account of the recordings its data gate ruled out, which the dataset record states as
      ``extensions.nemar.data_gate``, or None (the default) for a recipe without one. Its ``outcome``
      is None, or a word of ``cli.GATED_EXITS`` that ends the run with that exit in place of 4 (the
      run tried nothing the gate let through: nemar-ica's ``gate.outcome``).
    * ``merge_inputs``: what ``aggregate`` carries over from its inputs into the merge's context
      (``RunContext.merged``), given each input's dataset record ``extensions.nemar`` and directory;
      nothing by default (nemar-ica carries its stored floor's lineage when every input agrees).
    * ``checkpoints``: the coarse stages the recipe reports live progress at (ADR 0134 decision 2),
      each with the steps that belong to it (``check_checkpoints``). Empty: the recipe writes no
      progress file and its jobs report job-level states only. A variant carries the same map.
    * ``bind_options``: the options as the run takes them, given the run's identity, for options
      that must agree with it (nemar-ica's attestation of its serving index names the commit after
      ``--source-commit``); raises ``ValueError`` when they contradict it, which the command reports
      as a usage error (exit 2) before anything is created. The default takes them as given.
    * ``prepare``: what the recipe decides from the whole dataset before any recording is processed,
      from the run's context (its dataset directory or its source: every recording of the dataset,
      also in a run restricted to some); the command calls it once, in its own process, after the
      output directory is prepared and before the first recording, and every recording, in a worker
      process too, gets what it returned as ``RunContext.prepared`` (plain values that pickle). It
      runs once the progress file exists, and may raise ``PrepareRefused`` to end the run. The
      default prepares nothing (the floor's is the survey that decides the dataset's mains).
    * ``table_extras``: keys added to ``extensions.nemar`` of the dataset record, computed from the
      typed rows of the recordings table (a count of the recordings by a column's word), in a run
      and in a merge alike; none by default.
    * ``admitted``: the most channel-samples one worker fits beside the command at the job's
      memory grant in MiB. The command passes that grant and the bound to ``width``.
    * ``width``: how many recordings the run processes at once, from the options, the environment
      and the recordings it will run, in discovery order (``io.Recording``s of a dataset directory;
      for the serving copy, its index's store entries, which list each store's size), decided once
      before the first. Above one, the command runs them in that many worker processes and keeps its table,
      records and progress file as one at a time would (``cli.py``); one, the default, is the run of
      one recording at a time in the command's own process.
    """

    info: RecipeInfo
    columns: tuple[Column, ...]
    distributions: tuple[Distribution, ...]
    dataset_steps: Callable[[], list[DatasetStep]]
    run_recording: RunRecording
    admitted: Callable[[Mapping[str, Any], int], int]
    threads: int | Callable[[Mapping[str, Any]], int] = 1
    seeds: tuple[tuple[str, int], ...] = ()
    engine_extra: Callable[[Mapping[str, Any]], dict[str, Any]] = _nothing_extra
    options: tuple[Option, ...] = ()
    preflight: Callable[[Mapping[str, Any]], None] = _no_preflight
    input: Input = "bids"
    dataset_extras: Callable[[RunContext], dict[str, Any]] = _no_record_extras
    data_gate: Callable[[Sequence[Mapping[str, Any]], Path], dict[str, Any] | None] = _no_gate
    merge_inputs: Callable[[Sequence[tuple[Mapping[str, Any], Path]]], dict[str, Any]] = (
        _nothing_merged
    )
    dataset_documents: tuple[DatasetDocument, ...] = ()
    variants: tuple[Recipe, ...] = ()
    checkpoints: Checkpoints = ()
    bind_options: Callable[[Mapping[str, Any], Identity], dict[str, Any]] = _options_as_given
    width: Callable[[Mapping[str, Any], Mapping[str, str], Sequence[Any], int | None, int], int] = (
        _one_at_a_time
    )
    prepare: Callable[[RunContext], Mapping[str, Any]] = _nothing_prepared
    table_extras: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]] = _no_table_extras

    def __post_init__(self) -> None:
        if self.checkpoints:
            check_checkpoints(self.checkpoints)
        numeric = {column.name for column in self.columns if column.kind in ("int", "float")}
        names = [spec.name for spec in self.distributions]
        if len(set(names)) != len(names):
            raise ValueError("a recipe summarizes each metric once")
        for spec in self.distributions:
            if spec.column not in numeric:
                raise ValueError(
                    "{} summarizes {!r}, not a numeric column of the table".format(
                        spec.name, spec.column
                    )
                )
        identity = (self.info.id, self.info.version, self.info.label)
        kinds = [self.input]
        for variant in self.variants:
            if (variant.info.id, variant.info.version, variant.info.label) != identity:
                raise ValueError(
                    "a variant is the same recipe: it has this one's name, version and label"
                )
            if variant.variants:
                raise ValueError("a variant has no variants of its own")
            if variant.checkpoints != self.checkpoints:
                raise ValueError("a variant reports progress at the same checkpoints")
            if [(d.suffix, d.extension) for d in variant.dataset_documents] != [
                (d.suffix, d.extension) for d in self.dataset_documents
            ]:
                raise ValueError("a variant writes the same dataset documents")
            kinds.append(variant.input)
        if len(set(kinds)) != len(kinds):
            raise ValueError(
                "each of a recipe and its variants reads one input, and no two the same"
            )

    @property
    def inputs(self) -> tuple[Input, ...]:
        """The inputs the recipe can be run on (this value's and its variants'), sorted."""
        return tuple(sorted({self.input, *(variant.input for variant in self.variants)}))

    def reading(self, kind: str) -> Recipe:
        """The value of the recipe that reads ``kind``: this one or a variant; ``ValueError`` when
        the recipe does not read it."""
        if kind == self.input:
            return self
        for variant in self.variants:
            if variant.input == kind:
                return variant
        raise ValueError(
            "{} does not read {} (it reads {})".format(self.id, kind, ", ".join(self.inputs))
        )

    def threads_for(self, options: Mapping[str, Any]) -> int:
        count = self.threads(options) if callable(self.threads) else self.threads
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("a recipe pins a whole number of threads, at least one")
        return count

    def option_values(self, given: Mapping[str, Any]) -> dict[str, Any]:
        """The value of each option the recipe declares: the one given, else the default."""
        values: dict[str, Any] = {}
        for option in self.options:
            value = given.get(option.name)
            if value is None:
                values[option.name] = option.default
            else:
                values[option.name] = tuple(value) if option.repeatable else value
        return values

    @property
    def id(self) -> str:
        return self.info.id

    @property
    def version(self) -> str:
        return self.info.version

    @property
    def label(self) -> str:
        return self.info.label
