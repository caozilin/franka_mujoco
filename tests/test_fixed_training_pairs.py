import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from generate_fixed_training_pairs import measurements, select_pairs
from generate_panda_tolerance_fk_dataset import _search_candidates
from label_franka_nominal_dsp import feedback
from tasktol.control.pose import TargetPose
from tasktol.data.collector import solver_fk_action
from tasktol.geometry import rotation_matrix
from tasktol.tolerance.runtime import advance_reference_pose


def test_solver_fk_action_reconstructs_cartesian_targets_with_left_multiplication():
    initial = TargetPose(np.array([0.4, 0.1, 0.3]), rotation_matrix(np.array([2.8, 0.1, 0.0])))
    first = TargetPose(np.array([0.41, 0.09, 0.3]), rotation_matrix(np.array([2.9, 0.1, 0.3])))
    second = TargetPose(first.position, rotation_matrix(np.array([-3.0, 0.1, -0.2])))
    position, rotation = initial.position, initial.rotation
    for previous, target, gripper in ((initial, first, -1.0), (first, second, 1.0)):
        action = solver_fk_action(previous, target, gripper)
        position, rotation = advance_reference_pose(position, rotation, action)
        np.testing.assert_allclose(position, target.position, atol=1e-12)
        np.testing.assert_allclose(rotation, target.rotation, atol=1e-12)
        assert action[6] == gripper


def test_fk_collection_uses_feasible_nonzero_search_row_if_annotation_is_zero(tmp_path):
    def trial(name, degrees, success, velocity):
        path = tmp_path / 'evaluations' / name / 'trial.json'
        path.parent.mkdir(parents=True)
        point = [degrees] + [0.0] * 11
        path.write_text(json.dumps(dict(point=point, row=dict(
            success=success, velocity_rad_s=velocity,
            actual_pre_caps_deg=point[:6], actual_post_caps_deg=point[6:],
        ))))
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    selected = trial('zero', 0.0, True, 0.25)
    trial('infeasible', 25.0, False, None)
    slower = trial('slow', 20.0, True, 0.29)
    faster = trial('fast', 15.0, True, 0.28)
    annotation = tmp_path / 'tolerance_labels.json'
    annotation.write_text(json.dumps(dict(source=dict(selected_trials=[selected]))))
    job = SimpleNamespace(annotation=annotation, caps=((([0.0] * 6), ([0.0] * 6)),))

    candidates = list(_search_candidates(job))
    assert [item[2] for item in candidates] == [[faster], [slower]]
    assert [item[0] for item in candidates] == ['feasible_search_candidate'] * 2
    assert candidates[0][1][0][0][0] == pytest.approx(np.radians(15.0))


def test_pair_selection_prioritizes_signed_stage_coverage_over_magnitude():
    candidates = [
        dict(seed=1, direction_mask=0b0001, magnitude_deg=29.),
        dict(seed=2, direction_mask=0b0001, magnitude_deg=27.),
        dict(seed=3, direction_mask=0b0010, magnitude_deg=3.),
        dict(seed=4, direction_mask=0b0011, magnitude_deg=4.),
        dict(seed=5, direction_mask=0b1100, magnitude_deg=1.),
    ]
    for candidate in candidates:
        candidate["execution_scale"] = 1.0
    assert select_pairs(candidates, count=2) == (4, 5)
    assert select_pairs(candidates, count=3) == (1, 4, 5)


def test_pair_selection_prefers_physical_replay_on_tied_coverage_and_release():
    candidates = [dict(seed=1, direction_mask=0, magnitude_deg=0., execution_scale=0.),
                  dict(seed=4, direction_mask=0, magnitude_deg=0., execution_scale=0.5)]
    assert select_pairs(candidates, count=1) == (4,)


def test_pair_coverage_uses_matching_physical_and_accepted_release():
    caps = np.radians([[[20.] * 6, [20.] * 6]]).tolist()
    events = [
        dict(subtask_index=0, stage="pregrasp", actual_deg=[3., -4., 0.02], accepted_deg=[2., 1., 0.02]),
        dict(subtask_index=0, stage="postgrasp", actual_deg=[0., 0., -7.], accepted_deg=[0., 0., -6.]),
    ]
    payload = {"episode": {"tolerance_execution": {
        "subtask_rotation_tolerance_rad": caps, "key_releases": events,
    }}}
    mask, magnitude, _ = measurements(payload)
    assert mask == (1 << 1) | (1 << 10)
    assert magnitude == pytest.approx(10.)


@pytest.mark.parametrize(("clearance", "threshold", "passes"), [
    (0.00295, 0.00290, True),
    (0.00285, 0.00290, False),
    (-0.002, None, True),
])
def test_fixed_clearance_uses_absolute_episode_minimum(clearance, threshold, passes):
    result = dict(termination_reason="robot_table_collision", trajectory_kinematics={
        "mean_joint_velocity_rad_s": 0.2,
    }, evaluation=dict(physics_steps=0, trajectory_complete=True, kinematic_feasible_without_table=True,
                       robot_table_clearance={"distribution": {"minimum_m": clearance}}))
    row = feedback(result, fixed_clearance={"threshold_m": threshold})
    assert row["success"] is passes
    assert row["minimum_clearance_m"] == clearance
    assert row["velocity_rad_s"] == (0.2 if passes else None)
