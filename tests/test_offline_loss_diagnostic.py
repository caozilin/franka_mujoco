import numpy as np
import pytest

from diagnose_openpi_offline_loss import anchors, action_metrics


def test_anchors_are_full_horizon_deterministic_and_no_padding():
    assert anchors(172, 16, 4) == [0, 52, 104, 156]
    assert anchors(16, 16, 4) == [0]
    with pytest.raises(ValueError):
        anchors(15, 16, 4)


def test_physical_metrics_active_rotation_not_hidden_by_zero_rows():
    truth = np.zeros((16, 7))
    truth[:, 6] = -1
    truth[0, 5] = np.deg2rad(2)
    pred = truth.copy()
    pred[0, 5] *= .5
    pred[1, 0] = .003
    pred[2, 6] = 1
    m = action_metrics(pred, truth)
    assert m["active_rotation_rows"] == 1
    assert m["active_rotation_amplitude_ratio"] == pytest.approx(.5)
    assert m["active_rotation_mean_error_deg"] == pytest.approx(1)
    assert m["translation_mean_mm"] == pytest.approx(3/16)
    assert m["gripper_sign_accuracy"] == 15/16


def test_grouping_preserves_training_loss():
    errors = np.arange(112).reshape(16, 7)
    grouped = (3 * errors[:, :3].mean(axis=-1) + 3 * errors[:, 3:6].mean(axis=-1) + errors[:, 6]) / 7
    np.testing.assert_allclose(grouped, errors.mean(axis=-1))
