from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.counterfactual.runner import run_counterfactual_trial
from tasktol.data.panda_replay import _scene, prepare_panda_subtask, recover_approach
from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.robot import ee_pose
from tasktol.simulation.robots import PANDA

STEP = np.pi / 40


def path(increments):
    return np.array([rotation_matrix(np.array([x, 0., 0.]))
                     for x in np.cumsum([0.] + increments)])


def test_hold_preserves_moving_nominal_and_starts_linear_without_ramp():
    nominal = path([.01, -.01, .02] + [0.] * 34)
    anchor = rotation_matrix(np.array([0., .27, 0.]))
    y, end = recover_approach(anchor, nominal, STEP)
    assert end == 30
    np.testing.assert_allclose(y[:4], anchor @ nominal[:4], atol=1e-12)
    bias = [np.linalg.norm(rotation_vector(r @ n.T)) for r, n in zip(y, nominal)]
    np.testing.assert_allclose(bias[3:31], np.linspace(.27, 0., 28), atol=1e-12)
    np.testing.assert_array_equal(y[30:], nominal[30:])


@pytest.mark.parametrize("saturated, end", [(25, 30), (26, 31)])
def test_extend_only_after_exhausting_composed_capacity(saturated, end):
    nominal = path([0.] * 3 + [-STEP] * saturated + [0.] * 5)
    anchor = path([2 * STEP])[1]
    y, k = recover_approach(anchor, nominal, STEP)
    assert k == end
    assert max(np.linalg.norm(rotation_vector(b @ a.T))
               for a, b in zip(y, y[1:])) <= STEP + 1e-9
    np.testing.assert_array_equal(y[k:], nominal[k:])


def test_opposing_rotation_and_short_approach():
    anchor = path([1.5 * STEP])[1]
    assert recover_approach(anchor, path([0.] * 3 + [STEP]), STEP)[1] == 4
    assert recover_approach(np.eye(3), path([0.]), STEP)[1] == 0
    with pytest.raises(ValueError, match="Insufficient"):
        recover_approach(anchor, path([0.] * 4), STEP)
    with pytest.raises(ValueError, match="exceeds"):
        recover_approach(anchor, path([2 * STEP] * 9), STEP)
    with pytest.raises(ValueError, match="Invalid rotation"):
        recover_approach(anchor, np.zeros((5, 3, 3)), STEP)


def test_stored_panda_handoff_runs_through_the_public_fk_backend():
    pytest.importorskip("cyipopt")
    model, handles = _scene(.162333)
    data = mujoco.MjData(model)
    q = PANDA.home_q.copy()
    data.qpos[handles.qpos_ids] = q
    mujoco.mj_forward(model, data)
    pos, rot = ee_pose(data, handles)
    nominal = rotation_matrix(np.array([0., 0., .01])) @ rot
    phases = ["release"] + ["pregrasp"] * 6 + ["grasp", "postgrasp", "release"]
    rows = [
        dict(phase=phase, nominal_pose=pos.tolist(), nominal_rotation_matrix=nominal.tolist(),
             commanded_joint_state=q.tolist(), gripper=dict(width_m=.06), source_frame_index=i,
             action=[0.] * 6 + [-1.]) for i, phase in enumerate(phases)
    ]
    raw = dict(session_config=dict(collect_hz=10, max_rotation_velocity=np.pi / 4), frames=rows)
    part = dict(index=1, name="second", start=1, stop=10, end=10, counts=dict(pregrasp=6),
                masks=[[1]*3]*2, pregrasp=[.1]*6, postgrasp=[.1]*6)
    label = dict(episode_id="blocks/epo_1", task="blocks", table_z_m=.162333, units="rad",
                 schema="tasktol_real_rotation_tolerance/2.0", frame_count=10,
                 subtasks=[dict(end=1), part])
    with pytest.raises(ValueError, match="handoff"):
        prepare_panda_subtask(raw, label, 1)
    prepared, spec, frames = prepare_panda_subtask(raw, label, 1, q, strict=True)
    assert prepared.metadata["correction_frames"] == 6
    assert prepared.metadata["hold_steps"] == 3
    _, loose_spec, loose = prepare_panda_subtask(raw, label, 1, q)
    assert frames == loose and np.any(loose_spec.sqp_stage_positive_limits_deg)
    assert not np.any(spec.sqp_stage_positive_limits_deg)
    r = rot.copy()
    for f, target in zip(frames, prepared.frames, strict=True):
        r = rotation_matrix(np.array(f["action"][3:6])) @ r
        np.testing.assert_allclose(r, target.rotation, atol=1e-10)
    with patch.object(mujoco, "mj_step", side_effect=AssertionError("Unexpected physics step")):
        result = run_counterfactual_trial(spec, prepared_nominal=prepared, dataset_nominal_frames=frames)
    evaluation = result.as_dict()["evaluation"]
    assert evaluation["trajectory_complete"] and evaluation["physics_steps"] == 0
    clearance = evaluation["robot_table_clearance"]
    assert len(clearance["joint_position_rad"]) == 9
    assert clearance["distribution"]["minimum_m"] > 0
