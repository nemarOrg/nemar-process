"""``nemar-ica`` keeps pAMICA's log-likelihood history, as eegprep writes it, in both places it copies.

eegprep's ``eeg_pamica`` records the fitted model's whole log-likelihood history under
``EEG['etc']['pamica']['ll_history']`` (sccn/eegprep#1139), 0-based like ``best_iter`` and one value
an iteration. The recipe copies that block whole (``outputs.py``), so the history reaches
``_ica.json`` and the recording's record (``extensions.nemar.ica.pamica``) with no code of its own.
The fit is the recipe's on the repository's EEG fixture, cut as ``test_nemar_ica`` cuts it (8
channels, 60 seconds, 50 iterations of pAMICA on the CPU in float64 with one thread); nothing is
imitated.
"""

from __future__ import annotations

import json
import math

import pytest
from test_nemar_ica import block_of, named, tiny_run


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """The recipe's run on the cut fixture: (the decomposition, the product, its directory)."""
    directory = tmp_path_factory.mktemp("ll_history")
    fit, product, _ = tiny_run(directory)
    return fit, product, directory


def test_the_record_holds_one_finite_log_likelihood_per_iteration_with_the_best_at_best_iter(
    fitted,
):
    _, product, _ = fitted
    pamica = block_of(product)["pamica"]
    assert "ll_history" in pamica, (
        "eegprep's pamica block has no ll_history: is the pin before #1139?"
    )
    history = pamica["ll_history"]
    assert isinstance(history, list)
    assert len(history) == pamica["iterations"] == block_of(product)["iterations"]
    assert all(isinstance(value, float) and math.isfinite(value) for value in history)
    # 0-based like best_iter, with the rejection off as the recipe runs it
    assert history[pamica["best_iter"]] == pamica["best_ll"]
    assert max(history) == pamica["best_ll"]


def test_the_history_is_the_engines_own_values_in_the_record_and_in_ica_json(fitted):
    fit, product, directory = fitted
    engine = [float(value) for value in fit.eeg["etc"]["pamica"]["ll_history"]]
    in_record = block_of(product)["pamica"]["ll_history"]
    in_file = json.loads(named(directory, "ica.json").read_text(encoding="utf-8"))["pamica"]
    assert in_record == engine
    assert in_file["ll_history"] == engine


def test_the_history_is_not_copied_to_the_top_level_or_the_recordings_table(fitted):
    _, product, directory = fitted
    assert "ll_history" not in block_of(product)
    assert "ll_history" not in json.loads(named(directory, "ica.json").read_text(encoding="utf-8"))
    assert "ll_history" not in product.row
