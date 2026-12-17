"""The identity, the steps and the checkpoint map of ``nemar-import``: literals, read as text.

nemar-cli's registry must hold the same map for the same recipe version before this recipe is
registered with NEMAR's backend (docs/contracts.md): until it does, the pinned counting vectors do
not name ``nemar-import``.
"""

from __future__ import annotations

RECIPE_ID = "nemar-import"
RECIPE_VERSION = "1.0.0-b1"

STEP_ORDER = ("load",)

CHECKPOINTS = (("import", ("load",)),)

# Step ids of the recordings table that are not steps of the record: none.
PRE_CHECKS = ()

DESCRIPTIONS = {"load": "Load recording"}
