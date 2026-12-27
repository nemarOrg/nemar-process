"""Write or check the pinned decisions of ``nemar-floor`` on the EEG fixture.

The golden files in ``tests/recipes/golden/nemar-floor-1.0.0-b8/`` are what the floor DECIDED for the
fixture recording: the channel table, the bad segments, and a small JSON of the plan hash, the
rules, the skipped steps and the applied filters. They hold no float beyond the table's rounding and
no measurement that depends on how a sum is accumulated, so they are the part of the output that
should be equal on every host. ``tests/recipes/test_golden_decisions.py`` compares a fresh run with
them. They were generated on macOS (arm64) and reproduced on a hosted Linux runner (x86-64) by CI;
a difference on another host is a finding to record (docs/recipes.md, O6), not a reason to loosen
the comparison.

Any change under ``recipes/nemar_process/common/`` that alters a byte of these files is a
``nemar-floor`` version bump; a change that does not bumps only ``COMMON_VERSION``: its next
iteration before the first release, its patch from then on.
A move of the version (before the first release, the next iteration ``-b<N+1>``; then the first
release itself) regenerates these files into the directory of the new version (``git mv`` the
directory to ``nemar-floor-<RECIPE_VERSION>``, change ``GOLDEN`` and this text, and run the script).
A move that changes no decision changes only ``recipe.version`` and ``plan_hash`` in
``decisions.json`` (the plan hash covers the recipe's name and version), and ``channels.tsv`` and
``badsegments.tsv`` stay byte-identical. At ``1.0.0`` the plan hash is the fixture's hash with the
version set to 1.0.0, ``sha256:26dcc5c1926899bc01e149e4df0723ff42f70df0abf0a9ba6236fede4249dc03``,
unless a decision changes (``tests/recipes/test_golden_decisions.py``; docs/recipes.md); it moved
in 1.0.0-b3, when Zapline-plus replaced the band-stops (it was the hash from before the scheme), and
in 1.0.0-b5, with the line-noise step at the dataset's mains, the flat-line rule and the window
step's call, and in 1.0.0-b8, with the rules on a flat stretch most channels share, on what is
judged and measured outside flat stretches and on the channels judged.

Run it in the runtime environment (``--group runtime``):

    python scripts/make_floor_golden.py            # write the golden files
    python scripts/make_floor_golden.py --check    # fail if a fresh run differs
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "recipes" / "golden" / "nemar-floor-1.0.0-b8"
DATASET = ROOT / "tests" / "fixtures" / "eeg" / "dataset"
RECORDING = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_eeg.edf"
PRODUCT = "sub-CUCOV076/eeg/sub-CUCOV076_task-COVID_desc-nemarfloor_"
TEXT_FILES = {"channels.tsv": "channels.tsv", "badsegments.tsv": "badsegments.tsv"}


def decisions(record: dict) -> dict:
    """The decisions a record states, without a measurement that depends on floating-point order."""
    nemar = record["extensions"]["nemar"]
    steps = {step["stepId"]: step for step in record["processingSteps"]}
    return {
        "recipe": nemar["recipe"],
        "plan_hash": nemar["plan_hash"],
        "rules": nemar["rules"],
        "skipped_steps": nemar["skipped_steps"],
        "executed_steps": [step["stepId"] for step in record["processingSteps"]],
        "flatline_removed": steps["flatline"]["qualityMetrics"]["removedChannels"],
        "bad_channels_branch": steps["bad_channels"]["qualityMetrics"]["branch"],
        "bad_channels_removed": steps["bad_channels"]["qualityMetrics"]["removedChannels"],
        "noise_only_channels": steps["bad_channels"]["qualityMetrics"]["noiseOnlyChannels"],
        "not_assessed_channels": steps["bad_channels"]["qualityMetrics"]["notAssessedChannels"],
        "drift_kernel_length": steps["drift"]["qualityMetrics"]["kernelLength"],
        "line_noise_removed_hz": steps["line_noise_measure"]["qualityMetrics"]["removedHz"],
        # the line-noise step's decisions: the dataset's mains and its basis, the class, the status
        # word and the rounds (null when the step was skipped)
        "line_noise": None
        if "line_noise" not in steps
        else {
            key: steps["line_noise"]["qualityMetrics"][key]
            for key in (
                "mainsHz",
                "mainsBasis",
                "class",
                "status",
                "roundsFitted",
                "roundsKept",
                "nChunks",
                "nChunksWithPeak",
                "componentsRemoved",
            )
        },
        "flat_all_channels": steps["flatline"]["qualityMetrics"]["flatAllChannels"],
        "n_bad_segments": steps["bad_windows"]["qualityMetrics"]["nSegments"],
    }


def golden_files(product: Path, record: dict) -> dict[str, str]:
    """What the golden directory holds, as text, from a product directory and its record."""
    files = {
        golden: (product / (PRODUCT + suffix)).read_text(encoding="utf-8")
        for golden, suffix in TEXT_FILES.items()
    }
    files["decisions.json"] = json.dumps(decisions(record), indent=2, sort_keys=True) + "\n"
    return files


def produce() -> dict[str, str]:
    """Run the floor on the fixture and return the golden files."""
    from nemar_process import sj
    from nemar_process.common import determinism, io, width
    from nemar_process.common.recipe import Identity, RunContext
    from nemar_process.nemar_floor import RECIPE

    (recording,) = io.discover(DATASET)
    # one thread, as the command runs: the decisions are meant to be equal wherever they are made
    with determinism.pinned_threads(), tempfile.TemporaryDirectory() as scratch:
        context = RunContext(
            DATASET,
            Identity(None, None, None, None, "golden"),
            {},
            {},
            sj.validator(),
            max_channel_samples=RECIPE.admitted({}, width.job_memory_bytes() // width.MIB),
        )
        product = RECIPE.run_recording(recording, context, Path(scratch))
        return golden_files(Path(scratch), product.record)


def main(argv: list[str] | None = None, produced: dict[str, str] | None = None) -> int:
    """Write or check the golden files; ``produced`` is what a run already made (it is not rerun)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="compare with the files, write nothing"
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "recipes"))
    if produced is None:
        produced = produce()
    if args.check:
        differs = [
            name
            for name, text in produced.items()
            if not (GOLDEN / name).is_file() or (GOLDEN / name).read_text(encoding="utf-8") != text
        ]
        for name in differs:
            print("{} differs from what a run produces".format(GOLDEN / name), file=sys.stderr)
        return 1 if differs else 0
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for name, text in produced.items():
        (GOLDEN / name).write_text(text, encoding="utf-8")
        print("wrote {}".format(GOLDEN / name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
