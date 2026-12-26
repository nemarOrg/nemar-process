"""The resolved plan: the steps as executed, with their exact parameters, and the hash of that.

A recipe's decisions are made while it runs (the line-noise and bad-channel steps depend on what was
measured), so the plan grows step by step and is complete when the recording is done. It is turned
into the record's ``processingSteps`` by ``records.py``, and it can be recomputed from the record
alone (``resolved_plan``), which is what ``verify`` does.

The hash covers the recipe name and version, each executed step's id, function path and parameters,
and the skipped steps with their reasons. It leaves out measurements, the engine and the image (the
engine is pinned per product, not per rule), the clock, run ids and paths. Two recordings with the
same decisions share a hash, so a dataset record can count variants.

A quality plugin's step or skip is hashed like any other, with the plugin's identity (name, version,
source-tree digest) as a ``plugin`` field of its resolved entry (owner decision, 2026-11-23): the hash
records what ran, so two plugin versions with the same parameters, or a plugin that was skipped, give
different hashes. The record keeps that identity in ``extensions.nemar.plugins``, which is where
``resolved_plan`` reads it back. ``PlanStep.software`` is display only and never hashed.

Parameters are typed in ``PARAMETER_TYPES``, one row per eegprep function: ``5.0`` and ``5`` are
different text, so every parameter is cast to its table type before it is hashed, and a parameter
that is not in the table is refused, which keeps the table complete. Adding a step is adding a row.
A parameter that is itself a mapping (the ``rules`` of a step: the constants that decided whether it
ran) has a nested row, and its keys are held to the same standard.

"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from nemar_process.common import COMMON_VERSION, versions
from nemar_process.common.determinism import canonical_json, utc_now
from nemar_process.common.params import cast

EEGPREP_URL = "https://github.com/sccn/eegprep"

# The constants of the rules that decide whether a step runs and which branch it takes (decision
# O4), recorded in the parameters of the step they govern so that the plan hash changes with them.
BAD_CHANNEL_RULES = {
    "short_recording_s": "float",
    "few_channels": "int",
    "min_located_channels": "int",
    "min_nolocs_srate_hz": "float",
    "min_outside_flat_s": "float",
}

# function path -> parameter -> type tag (see params.cast), or the tags of a nested mapping
# The keys of a quality plugin's identity, hashed with its step and kept in extensions.nemar.plugins.
PLUGIN_IDENTITY = ("name", "version", "tree_sha256")

PARAMETER_TYPES: dict[str, dict[str, Any]] = {
    "eegprep.pop_load_frombids": {
        "dtype": "str",
        "bidsevent": "bool",
        "infer_locations": "bool",
        "return_report": "bool",
        "verbose": "bool",
        "bidsmetadata": "bool",
        "bidschanloc": "bool",
        "eventtype": "str",
        "numeric_null": "floats",
    },
    "eegprep.pop_loadset": {"dtype": "str", "loadmode": "str", "memmap": "any"},
    "eegprep_lean.load_recording": {"group": "any"},
    "eegprep.pop_select": {"channel_types": "strs"},
    "eegprep.clean_flatlines": {
        "max_flatline_duration": "float",
        "max_allowed_jitter": "float",
        "rules": {
            "flat_all_min_s": "float",
            "dead_channel_share": "float",
            "flat_shared_share": "float",
            "flat_shared_min_channels": "int",
            "long_shared_flat_share": "float",
        },
    },
    "eegprep.clean_drifts": {"transition": "floats", "attenuation": "float", "method": "str"},
    "eegprep.functions.sigprocfunc.spectopo.compute_spectra": {
        "frequencies_hz": "ints",
        "percent": "int",
        "winsize": "int",
        "overlap": "int",
        "nfft": "int",
        "wintype": "str",
        "peak": "str",
        "neighbor_bin_offsets": "ints",
        "statistic": "str",
    },
    # The line-noise step (nemar-floor 1.0.0-b5): Zapline-plus's options under their MATLAB names, how
    # the fitted filters are applied and stored, and the rules that gate the step, choose its
    # frequency and its chunks, and keep or undo a round.
    "eegprep.zapline_plus": {
        "noisefreqs": "any",
        "fixedNremove": "int",
        "minfreq": "float",
        "maxfreq": "float",
        "detectionWinsize": "float",
        "coarseFreqDetectPowerDiff": "float",
        "coarseFreqDetectLowerPowerDiff": "float",
        "searchIndividualNoise": "bool",
        "freqDetectMultFine": "float",
        "maxProportionAboveUpper": "float",
        "maxProportionBelowLower": "float",
        "adaptiveNremove": "bool",
        "noiseCompDetectSigma": "float",
        "adaptiveSigma": "bool",
        "minsigma": "float",
        "maxsigma": "float",
        "chunkLength": "float",
        "winSizeCompleteSpectrum": "float",
        "detailedFreqBoundsUpper": "floats",
        "detailedFreqBoundsLower": "floats",
        "nkeep": "int",
        "segmentLength": "float",
        "minChunkLength": "float",
        "prominenceQuantile": "float",
        "extra_pass_db": "float",
        "apply": "str",
        "projector_encoding": "str",
        "rules": {
            "min_duration_s": "float",
            "components_cap_divisor": "int",
            "line_present_db": "float",
            "source_notched_db": "float",
            "round_gain_db": "float",
            "second_round_db": "float",
            "max_rounds": "int",
            "engine_peak_tolerance_hz": "float",
            "chunks": "str",
            "statistics": "any",
            "collateral": "any",
            "mains": "any",
        },
    },
    "eegprep.clean_channels": {
        "corr_threshold": "float",
        "noise_threshold": "float",
        "window_len": "float",
        "max_broken_time": "float",
        "num_samples": "int",
        "subset_size": "float",
        "rng_seed": "int",
        "rules": BAD_CHANNEL_RULES,
    },
    "eegprep.clean_channels_nolocs": {
        "min_corr": "float",
        "ignored_quantile": "float",
        "window_len": "float",
        "max_broken_time": "float",
        "linenoise_aware": "bool",
        "rules": BAD_CHANNEL_RULES,
    },
    "eegprep.clean_windows": {
        "max_bad_channels": "float",
        # a bound that is infinite (none on that side) is stated as null: JSON holds no infinity
        "zthresholds": "any",
        "window_len": "float",
        "window_overlap": "float",
        "max_dropout_fraction": "float",
        "min_clean_fraction": "float",
        "truncate_quant": "floats",
        "step_sizes": "floats",
        "shape_range": "floats",
        "rules": {"short_recording_s": "float", "min_outside_flat_s": "float"},
    },
    "nemar_process.qc.floor_metrics": {
        "spectrum_hz": "ints",
        "robust_amplitude": "str",
        "rules": {"few_judged_share": "float"},
    },
    # nemar-ica's four steps after the floor's (docs/recipes.md). `pop_runica` takes the keywords of
    # the engine that was asked for: pamica's (`n_models`, `n_mix`, `block_size`, `seed`, `device`)
    # or the binary's (`num_models`, `num_mix_comps`, `amica_binary`). The thread count the call
    # passes (pamica's `threads`, the binary's `max_threads`) is a runner fact: the job's runner file
    # states it and the plan does not, so the plan hash does not cover it and a plan that states it
    # is refused here (`common/runner_facts.py`).
    "eegprep.clean_asr": {
        "cutoff": "float",
        "window_len": "float",
        "step_size": "int",
        "max_dims": "float",
        "ref_maxbadchannels": "float",
        "ref_tolerances": "floats",
        "ref_wndlen": "float",
        "use_gpu": "bool",
        "useriemannian": "str",
        "maxmem": "int",
        "return_state": "bool",
    },
    "eegprep.pop_reref": {"ref": "any"},
    "eegprep.pop_runica": {
        "icatype": "str",
        "reorder": "str",
        "n_models": "int",
        "n_mix": "int",
        "max_iter": "int",
        "block_size": "int",
        "seed": "int",
        "device": "str",
        "pcakeep": "int",
        "num_models": "int",
        "num_mix_comps": "int",
        "amica_binary": "str",
        # what decided the decomposition's channels and is not an argument: the types of the input's
        # rows, as their digest (``decomposition_input.channel_types``); and the least frames per squared
        # rank a recording must have to be decomposed (``eligibility``)
        "rules": {"channel_types_sha256": "str", "min_frames_per_squared_rank": "float"},
        # the components' scale after the fit, not an argument of the fit: the function that scaled
        # each mixing column, the root mean square it scaled it to and who called it (eegprep, inside
        # the fit; nemar-ica's ``pipeline.component_scale``)
        "component_scale": {"function": "str", "target_rms": "float", "applied_by": "str"},
        # AMICA's sample rejection: pAMICA's names (`maxrej`) or the binary's (`numrej`)
        "do_reject": "bool",
        "rejsig": "float",
        "rejstart": "int",
        "rejint": "int",
        "maxrej": "int",
        "numrej": "int",
        # AMICA's convergence stops: pAMICA's names (`min_nd`) or the binary's (`min_grad_norm`)
        "use_min_dll": "bool",
        "min_dll": "float",
        "maxincs": "int",
        "use_grad_norm": "bool",
        "min_nd": "float",
        "min_grad_norm": "float",
    },
    "eegprep.pop_iclabel": {"icversion": "str"},
    # nemar-floor's last step on the Zarr input from 1.0.0-b6 on (``common/signal.py``, nemar-cli ADR
    # 0176): the writer and its version, the sample type and quantization rule, the codec and chunking,
    # the view levels, the packing rule's version and the upload bound.
    "nemar_process.common.signal.write_signal": {
        "writer": "str",
        "writer_version": "str",
        "dtype": "str",
        "quantization": "str",
        "codec": "any",
        "chunking": {"chunk_s": "float", "shard_s": "float"},
        "view_levels": "int",
        "packing": {"rule": "str", "vectors_sha256": "str"},
        "rules": {"max_size": "int"},
    },
}


def _typed_mapping(where: str, table: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in values.items():
        if name not in table:
            raise KeyError("{} has no parameter {} in the table".format(where, name))
        kind = table[name]
        if isinstance(kind, dict):
            out[name] = (
                None if value is None else _typed_mapping("{}.{}".format(where, name), kind, value)
            )
        else:
            out[name] = cast(kind, value)
    return out


def typed(function: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """The parameters cast to the types the table gives this function."""
    if function not in PARAMETER_TYPES:
        raise KeyError("no parameter types for {}".format(function))
    return _typed_mapping(function, PARAMETER_TYPES[function], parameters)


def software_of(function: str) -> dict[str, Any]:
    """The ``software`` of a step: eegprep (or its Zarr reader) at its installed version, or this layer.

    eegprep's version carries the commit it was installed from (``versions.distribution_version``).
    """
    if function.startswith("eegprep."):
        return {
            "name": "eegprep",
            "version": versions.distribution_version("eegprep"),
            "url": EEGPREP_URL,
            "functionCall": function,
        }
    if function.startswith("eegprep_lean."):
        return {
            "name": "eegprep-lean",
            "version": metadata.version("eegprep-lean"),
            "url": EEGPREP_URL,
            "functionCall": function,
        }
    if function.startswith("nemar_process."):
        return {"name": "nemar_process", "version": COMMON_VERSION, "functionCall": function}
    raise ValueError("no software known for {}".format(function))


@dataclass
class PlanStep:
    """One executed step: what ran, with what, when, and what it measured."""

    step_id: str
    function: str
    parameters: dict[str, Any]
    description: str
    executed_at: str
    quality: dict[str, Any] = field(default_factory=dict)
    # A plugin's step names the plugin as its software (``plugins.Plugin.software``); None means the
    # function's own (``software_of``). It is not hashed: the plan hash covers the function path.
    software: dict[str, Any] | None = None
    # The earlier step whose working copy this step takes, when it is not the step just before it
    # (nemar-floor's ``signal`` takes the bad-channel step's); None means the step before. The record
    # names it as the step's input and dependency (``records``). It is not hashed.
    reads: str | None = None


@dataclass
class Plan:
    """The plan as executed so far."""

    recipe_id: str
    recipe_version: str
    steps: list[PlanStep] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    # Quality plugin identity ({"name", "version", "tree_sha256"}) by step id, steps and skips alike;
    # hashed as the ``plugin`` field of that step's resolved entry.
    plugins: dict[str, dict[str, str]] = field(default_factory=dict, compare=False)
    # Each plugin's entry for the record's ``extensions.nemar.plugins`` (``plugins.PluginOutcome``), in
    # run order; the record writer takes it from here, never from a caller.
    plugin_outcomes: list[dict[str, Any]] = field(default_factory=list, compare=False)
    # ("step" or "skip", step id) in the order each happened; kept for ``hash_as``, never written.
    _events: list[tuple[str, str]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    def add_step(
        self,
        step_id: str,
        function: str,
        parameters: dict[str, Any],
        *,
        description: str,
        quality: dict[str, Any] | None = None,
        software: dict[str, Any] | None = None,
        plugin: Mapping[str, str] | None = None,
        reads: str | None = None,
    ) -> PlanStep:
        if self.has_step(step_id):
            raise ValueError("step {} is already in the plan".format(step_id))
        if reads is not None and not self.has_step(reads):
            raise ValueError(
                "step {} reads {}, which is not an earlier step".format(step_id, reads)
            )
        step = PlanStep(
            step_id=step_id,
            function=function,
            parameters=typed(function, parameters),
            description=description,
            executed_at=utc_now(),
            quality=dict(quality or {}),
            software=None if software is None else dict(software),
            reads=reads,
        )
        self.steps.append(step)
        self._events.append(("step", step_id))
        if plugin is not None:
            self.plugins[step_id] = dict(plugin)
        return step

    def add_skip(
        self, step_id: str, function: str, reason: str, *, plugin: Mapping[str, str] | None = None
    ) -> None:
        self.skipped.append({"step_id": step_id, "function": function, "reason": reason})
        self._events.append(("skip", step_id))
        if plugin is not None:
            self.plugins[step_id] = dict(plugin)

    def add_plugin_outcome(self, entry: Mapping[str, Any]) -> None:
        """Record a plugin's outcome; its identity must be the one its step or skip was hashed with."""
        identity = self.plugins.get(entry["name"])
        if identity is None or {key: entry[key] for key in PLUGIN_IDENTITY} != identity:
            raise ValueError(
                "plugin {} has no step or skip with this identity".format(entry["name"])
            )
        self.plugin_outcomes.append(dict(entry))

    def add_rule(self, name: str) -> None:
        if name not in self.rules:
            self.rules.append(name)

    def has_step(self, step_id: str) -> bool:
        return any(step.step_id == step_id for step in self.steps)

    def hash(self) -> str:
        return plan_hash(
            _resolved(
                self.recipe_id,
                self.recipe_version,
                [(s.step_id, s.function, s.parameters) for s in self.steps],
                self.skipped,
                self.plugins,
            )
        )

    def hash_as(self, recipe_id: str, version: str, upto_step: str) -> str:
        """The hash this plan's first steps would have had as the plan of another recipe.

        A recipe that embeds another's steps (``nemar-ica`` runs the floor first) states the hash its
        embedded part has under the embedded recipe's own name and version, so that its records can
        be told apart by the floor decisions they share. The prefix is everything executed or
        skipped up to and including ``upto_step`` (a step that ran or one that was skipped); what
        came after, a skip included, is left out. The result equals ``hash()`` of a plan that had
        only that prefix and was named ``recipe_id`` at ``version``.
        """
        if len(self._events) != len(self.steps) + len(self.skipped):
            raise ValueError("the order of this plan is unknown: a skip was not added by add_skip")
        names = [name for _, name in self._events]
        if upto_step not in names:
            raise ValueError(
                "{} is neither a step nor a skipped step of this plan".format(upto_step)
            )
        prefix = self._events[: names.index(upto_step) + 1]
        ran = sum(1 for kind, _ in prefix if kind == "step")
        return plan_hash(
            _resolved(
                recipe_id,
                version,
                [(s.step_id, s.function, s.parameters) for s in self.steps[:ran]],
                self.skipped[: len(prefix) - ran],
                self.plugins,
            )
        )


def _resolved(
    recipe: str,
    version: str,
    steps: list[tuple[str, str, dict[str, Any]]],
    skipped: list[dict[str, str]],
    plugins: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    identity = plugins or {}

    def entry(item: dict[str, Any]) -> dict[str, Any]:
        found = identity.get(item["step_id"])
        return item if found is None else {**item, "plugin": dict(found)}

    return {
        "recipe": recipe,
        "recipe_version": version,
        "steps": [
            entry({"step_id": step_id, "function": function, "parameters": parameters})
            for step_id, function, parameters in steps
        ],
        "skipped": [entry(dict(skip)) for skip in skipped],
    }


def resolved_plan(record: dict[str, Any]) -> dict[str, Any]:
    """The resolved plan, read from a record alone."""
    nemar = record["extensions"]["nemar"]
    return _resolved(
        record["pipelineInfo"]["name"],
        record["pipelineInfo"]["version"],
        [(s["stepId"], s["name"], s["parameters"]) for s in record["processingSteps"]],
        nemar["skipped_steps"],
        {
            plugin["name"]: {key: plugin[key] for key in PLUGIN_IDENTITY}
            for plugin in nemar.get("plugins", [])
        },
    )


def plan_hash(resolved: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(resolved).encode("utf-8")).hexdigest()


def _plugins_problem(entries: Any) -> str | None:
    """Why ``extensions.nemar.plugins`` cannot be read back into the plan, or None."""
    if not isinstance(entries, list):
        return "extensions.nemar.plugins is not a list"
    for number, entry in enumerate(entries):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) for key in PLUGIN_IDENTITY
        ):
            return "extensions.nemar.plugins[{}] lacks its identity ({})".format(
                number, ", ".join(PLUGIN_IDENTITY)
            )
    return None


def verify(record: dict[str, Any]) -> list[str]:
    """What is wrong with a record's plan hash: empty when it matches the steps the record holds."""
    nemar = record.get("extensions", {}).get("nemar")
    if not isinstance(nemar, dict):
        return ["extensions.nemar is missing"]
    stored = nemar.get("plan_hash")
    if not stored:
        return ["extensions.nemar.plan_hash is missing"]
    problem = _plugins_problem(nemar.get("plugins", []))
    if problem is not None:
        return [problem]
    recomputed = plan_hash(resolved_plan(record))
    if recomputed != stored:
        return [
            "plan_hash does not match the steps of the record: stored {}, recomputed {}".format(
                stored, recomputed
            )
        ]
    return []
