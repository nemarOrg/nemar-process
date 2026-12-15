"""``nemar-import``: say whether eegprep can read each EEG recording of a dataset directory.

The smallest recipe: one step, the load (``common/io.py``, eegprep's ``pop_load_frombids``, or
``pop_loadset`` for a set). A recording eegprep reads succeeds, with a signalJourney record and a
row of the recordings table that state what was read; one it cannot read fails at ``load`` with the
command's usual failure code, and the rest of the dataset is still tried. Nothing is cleaned and no
samples are written.
"""

from nemar_process.nemar_import.recipe import RECIPE
from nemar_process.nemar_import.steps import RECIPE_ID, RECIPE_VERSION

__all__ = ["RECIPE", "RECIPE_ID", "RECIPE_VERSION"]
