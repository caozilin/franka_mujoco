import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from diagnose_openpi_recorded_failures import (
    chunk_endpoint_errors, compose_rotation, direction_metrics,
    metrics_for_chunks, sampling_noise, tracking_metrics,
)


def test_sampling_protocol_matches_websocket_dtype_and_seed():
    import hashlib
    seed=int.from_bytes(hashlib.blake2s(b"42:2",digest_size=4).digest(),"little")
    expected=np.random.default_rng(seed).standard_normal((16,32),dtype=np.float32)
    np.testing.assert_array_equal(sampling_noise(42,2),expected)


def test_direction_metrics_do_not_hide_reverse_rotation():
    truth=np.zeros((10,7));truth[0,5]=np.deg2rad(2)
    pred=-truth
    result=direction_metrics(pred,truth)
    assert result["active_rows"]==1
    assert result["signed_projection_gain"]==pytest.approx(-1)
    assert result["reversed_fraction"]==1


def test_endpoint_errors_compose_noncommuting_rotation_leftwards():
    r=np.array([[.7,0,0],[0,.7,0]])
    expected=Rotation.from_rotvec(r[1])*Rotation.from_rotvec(r[0])
    np.testing.assert_allclose(compose_rotation(r).as_matrix(),expected.as_matrix())
    a=np.zeros((2,7));a[:,3:6]=r
    b=a.copy();b[:,3:6]=r[::-1]
    assert chunk_endpoint_errors(a,b)["rotation_deg"]>20


def test_end_padding_excluded_and_prefix_truncated():
    record=dict(response=dict(actions=np.zeros((16,7))),truth=np.zeros((3,7)),valid_truth_length=3)
    assert metrics_for_chunks([record],10)["rows"]==3


def test_tracking_uses_following_actual_and_previous_target():
    pose=lambda x:dict(position_m=[x,0,0],rotation_vector_base_rad=[0,0,0])
    frames=[dict(ee_state=pose(0),nominal_target_pose=pose(.01),action=[.01,0,0,0,0,0,-1]),
            dict(ee_state=pose(.009))]
    result=tracking_metrics(frames,"nominal_target_pose")
    assert result["rows"]==1
    assert result["next_frame_target_translation_mean_mm"]==pytest.approx(1)
    assert result["realized_vs_command_translation"]["signed_projection_gain"]==pytest.approx(.9)
