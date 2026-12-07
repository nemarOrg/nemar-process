"""``nemar-ica``'s components at EEGLAB's default scale: each mixing column at a root mean square of 1.

The recipe's fit on the repository's EEG fixture, cut as ``test_nemar_ica`` cuts it (8 channels, 60
seconds, 50 iterations of pAMICA on the CPU in float64 with one thread), is scaled by eegprep's own
``scale_ica_to_rms_microvolt`` right after the fit (``pipeline.scale_components``). The same fit
before the scaling is the recipe's own ``decompose`` run again on the decomposition's input (the data
the scaled fit holds) with eegprep's ``option_scaleicarms`` off, which on the CPU with one thread and the
fixed seed is the same fit, bit for bit; the tests check that it is (the sphere identical) and that it
is off the scale before they compare. eegprep's function scales its argument in place, so every
comparison is made on copies. Nothing is imitated: the
scaling, the variance, the mutual information reduction and the back-projection are eegprep's.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from nemar_process.common import determinism, io
from nemar_process.common.errors import RecordingError
from nemar_process.nemar_ica import outputs, pipeline, steps
from recipe_support import DATASET
from test_nemar_ica import TINY, cut_fixture, named, read_matrix, run_context, tiny_run

RMS_TOLERANCE = 1e-9
ICA_FIELDS = ("icaweights", "icasphere", "icawinv", "icaact", "icachansind")


def column_rms(mixing) -> np.ndarray:
    values = np.atleast_2d(np.asarray(mixing, dtype=np.float64))
    return np.sqrt(np.mean(values**2, axis=0))


def activations(eeg) -> np.ndarray:
    """The components' activations from the decomposition and the data, every time (never a stored
    ``icaact``): unmixing (weights times sphere) times the channels the decomposition used."""
    data = np.asarray(eeg["data"], dtype=np.float64)
    channels = np.asarray(eeg["icachansind"], dtype=int).ravel()
    unmixing = np.asarray(eeg["icaweights"]) @ np.asarray(eeg["icasphere"])
    return unmixing @ data[channels]


@pytest.fixture(scope="module")
def scaled(tmp_path_factory):
    """The recipe's run on the cut fixture: (the decomposition, the product, its directory)."""
    directory = tmp_path_factory.mktemp("rms")
    fit, product, _ = tiny_run(directory)
    return fit, product, directory


@pytest.fixture(scope="module")
def unscaled(scaled):
    """The same fit before the scaling: ``decompose`` on the decomposition's input, as the recipe calls
    it, with eegprep's ``option_scaleicarms`` off for the call (the fixture is module-scoped, so the
    patch is a context of its own), and asserted off the scale, so that a patch that stops working
    fails here and not in (b) or (d)."""
    from eegprep.functions.popfunc import _ica_utils

    fit, _, _ = scaled
    given = copy.deepcopy(fit.eeg)
    for name in ICA_FIELDS:
        given[name] = np.array([])
    given["etc"] = {}
    with (
        pytest.MonkeyPatch.context() as patch,
        determinism.pinned_threads(fit.settings.threads),
    ):
        patch.setattr(_ica_utils, "option_scaleicarms", False)
        eeg, _, _, _ = pipeline.decompose(given, fit.settings, fit.resolution, fit.rank, None)
    # the same fit: the sphere is not scaled, so it is the same matrix bit for bit
    assert np.array_equal(np.asarray(eeg["icasphere"]), np.asarray(fit.eeg["icasphere"]))
    assert np.max(np.abs(column_rms(eeg["icawinv"]) - 1)) > 1e-6
    return eeg


def test_a_the_recipes_fit_hands_on_every_mixing_column_at_an_rms_of_one(scaled):
    """(a) After the fit and the scaling, every column of ``icawinv`` is at an RMS of 1 within 1e-9,
    in memory and in the stored ``_mixing.tsv``."""
    fit, _, directory = scaled
    assert fit.rank == np.atleast_2d(fit.eeg["icawinv"]).shape[1]
    assert np.max(np.abs(column_rms(fit.eeg["icawinv"]) - 1)) <= RMS_TOLERANCE
    _, stored = read_matrix(named(directory, "mixing.tsv"))
    assert np.max(np.abs(column_rms(stored) - 1)) <= RMS_TOLERANCE


def test_b_the_scaling_changes_the_scale_and_nothing_the_decomposition_says(scaled, unscaled):
    """(b) Against the same fit before the scaling: each component's weights are its unscaled weights
    times a positive gain, the RMS of its unscaled mixing column, and the gains are not all 1 (the
    comparison is not of a fit with itself); each component's variance (``eeg_pvaf``) agrees within
    1e-9, the mutual information reduction (``eeg_mir``) within 1e-6 nats, and the back-projection
    ``icawinv @ icaact`` within 1e-9 relative."""
    from eegprep import eeg_pvaf
    from eegprep.functions.popfunc.eeg_mir import eeg_mir

    fit, _, _ = scaled
    after, before = fit.eeg, unscaled
    gains = column_rms(before["icawinv"])
    assert np.all(gains > 0), gains
    assert np.max(np.abs(gains - 1)) > 1e-3, gains
    expected = gains[:, None] * np.asarray(before["icaweights"])
    assert np.allclose(np.asarray(after["icaweights"]), expected, rtol=1e-12, atol=0)
    for number in range(1, fit.rank + 1):
        assert abs(eeg_pvaf(after, [number])[0] - eeg_pvaf(before, [number])[0]) <= 1e-9
    assert abs(eeg_mir(after)[0] - eeg_mir(before)[0]) <= 1e-6
    projected_after = np.asarray(after["icawinv"]) @ activations(after)
    projected_before = np.asarray(before["icawinv"]) @ activations(before)
    relative = np.linalg.norm(projected_after - projected_before) / np.linalg.norm(projected_before)
    assert relative <= 1e-9


def test_c_scaling_the_recipes_fit_again_changes_its_weights_by_at_most_1e_12(scaled):
    """(c) The recipe's fit is already at the scale: scaling it again moves ``icaweights`` by at most
    1e-12 relative (largest absolute change over the largest absolute weight)."""
    fit, _, _ = scaled
    weights = np.asarray(fit.eeg["icaweights"], dtype=np.float64)
    again = pipeline.scale_components(copy.deepcopy(fit.eeg))
    change = np.max(np.abs(np.asarray(again["icaweights"]) - weights)) / np.max(np.abs(weights))
    assert change <= 1e-12


def test_d_the_check_refuses_the_fits_unscaled_mixing_and_passes_the_scaled_one(scaled, unscaled):
    """(d) ``check_rms_scale`` passes on the recipe's fit, declared scaled; on the fit's mixing before
    the scaling it raises ``internal_error`` at ``ica`` with ``rms_scale_inexact`` when declared scaled
    (eegprep scaled and the columns still miss 1) and with ``rms_scale_not_applied`` when not."""
    fit, _, _ = scaled
    pipeline.check_rms_scale(copy.deepcopy(fit.eeg), True)
    for applied, detail in ((True, "rms_scale_inexact"), (False, "rms_scale_not_applied")):
        with pytest.raises(RecordingError) as raised:
            pipeline.check_rms_scale(copy.deepcopy(unscaled), applied)
        assert (raised.value.code, raised.value.step, raised.value.detail) == (
            "internal_error",
            "ica",
            detail,
        )


def test_an_earlier_scale_mark_is_cleared_so_an_unscaled_fit_is_not_taken_for_scaled(unscaled):
    """``scale_components`` decides that eegprep scaled from the mark eegprep's function writes only
    when it scales, so a mark already in ``etc`` (a fit scaled once before, then changed) is cleared
    before the call: with eegprep's option off, a copy of the unscaled fit that carries an earlier
    mark still fails ``rms_scale_not_applied``, not ``rms_scale_inexact``."""
    from eegprep.functions.popfunc import _ica_utils

    planted = copy.deepcopy(unscaled)
    planted["etc"] = {
        "icaweights_beforerms": np.array(planted["icaweights"], copy=True),
        "icasphere_beforerms": np.array(planted["icasphere"], copy=True),
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_ica_utils, "option_scaleicarms", False)
        with pytest.raises(RecordingError) as raised:
            pipeline.scale_components(planted)
    assert (raised.value.code, raised.value.step, raised.value.detail) == (
        "internal_error",
        "ica",
        "rms_scale_not_applied",
    )


def test_a_fit_eegprep_left_unscaled_fails_the_recording_and_writes_nothing(monkeypatch, tmp_path):
    """The recipe does not rely on eegprep's ``option_scaleicarms`` being on: with it off, eegprep's
    function returns the fit unchanged, and the recording fails (``internal_error``,
    ``rms_scale_not_applied``) before ICLabel, writing nothing."""
    from eegprep.functions.popfunc import _ica_utils

    monkeypatch.setattr(_ica_utils, "option_scaleicarms", False)
    (recording,) = io.discover(DATASET)
    with pytest.raises(RecordingError) as raised, determinism.pinned_threads():
        outputs.produce(recording, run_context(**TINY), tmp_path, cut_fixture(), profile="archive")
    assert (raised.value.code, raised.value.step, raised.value.detail) == (
        "internal_error",
        "ica",
        "rms_scale_not_applied",
    )
    assert not list(tmp_path.rglob("*"))


def test_the_plan_and_ica_json_state_the_scaling_and_the_stored_matrices_are_the_scaled_ones(
    scaled, unscaled
):
    """The ``ica`` step's parameters and ``_ica.json`` name the function and the target RMS; the
    stored weights, unmixing and mixing are the scaled fit's, and ``_sphere.tsv`` is the sphere the
    engine returned, unchanged."""
    fit, product, directory = scaled
    stated = {"function": steps.RMS_SCALE_FUNCTION, "target_rms": 1}
    assert stated["function"] == ("eegprep.functions.popfunc._ica_utils.scale_ica_to_rms_microvolt")
    (step,) = [s for s in product.record["processingSteps"] if s["stepId"] == "ica"]
    parameters = step["parameters"]
    assert parameters["component_scale"] == stated
    ica_json = json.loads(named(directory, "ica.json").read_text(encoding="utf-8"))
    assert ica_json["component_scale"] == stated
    assert product.record["extensions"]["nemar"]["ica"]["component_scale"] == stated
    _, weights = read_matrix(named(directory, "weights.tsv"))
    _, sphere = read_matrix(named(directory, "sphere.tsv"))
    _, unmixing = read_matrix(named(directory, "unmixing.tsv"))
    assert np.array_equal(weights, np.asarray(fit.eeg["icaweights"]))
    assert np.array_equal(sphere, np.asarray(unscaled["icasphere"]))
    assert not np.allclose(weights, np.asarray(unscaled["icaweights"]))
    assert np.allclose(unmixing, weights @ sphere, rtol=1e-12, atol=0)
    assert math.isclose(
        float(np.max(np.abs(column_rms(np.linalg.pinv(unmixing)) - 1))), 0.0, abs_tol=1e-9
    )
