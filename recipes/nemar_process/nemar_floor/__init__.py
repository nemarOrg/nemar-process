"""``nemar-floor``: annotate every EEG recording with bad channels, bad windows, filters and QC.

A short, fixed sequence of eegprep calls (``pipeline.py``) whose decisions are written as TSV and
JSON state files and a signalJourney record (``outputs.py``). One recipe with two inputs
(``--input``): a dataset directory (``bids``, the default; ``recipe.py``) or NEMAR's Zarr serving copy
(``zarr``; ``zarr_recipe.py``), with the same steps, name and version. On the Zarr input only, a last
step ``signal`` writes each recording's cleaned EEG as one ``_desc-nemarfloor_eeg.bzx`` (nemar-cli
ADR 0176), the one product file that carries samples; on either input the raw source is never
rewritten.
"""

from dataclasses import replace

from nemar_process.nemar_floor.pipeline import FloorResult, process
from nemar_process.nemar_floor.recipe import BIDS_RECIPE
from nemar_process.nemar_floor.steps import RECIPE_ID, RECIPE_VERSION
from nemar_process.nemar_floor.zarr_recipe import ZARR_RECIPE

RECIPE = replace(BIDS_RECIPE, variants=(ZARR_RECIPE,))
"""The recipe the command registers: the directory input, with the Zarr input as its variant."""

__all__ = ["RECIPE", "RECIPE_ID", "RECIPE_VERSION", "FloorResult", "process"]
