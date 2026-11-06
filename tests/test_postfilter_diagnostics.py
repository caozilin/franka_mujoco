"""Read-only action diagnostics: SO(3), clock alignment, JSON, and sign flips."""
import importlib.util
import json
from pathlib import Path

import numpy as np


PATH = (Path(__file__).resolve().parents[1] / 'analysis_results/remote_four_gpu_mix20_40k_off_train3_20261031/postfilter_analysis/analyze.py')
spec = importlib.util.spec_from_file_location('postfilter_diagnostics', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def document(rotation_step=.01):
    return dict(episode=dict(policy_timing={}), rollout=[
        dict(time_s=i*.1, action=[0,0,0,rotation_step,0,0,-1], phase='pregrasp', subtask_index=0,
             ee_state=dict(position_m=[0,0,0], rotation_vector_base_rad=[i*rotation_step,0,0]),
             vla_nominal_target_pose=dict(position_m=[0,0,0], rotation_vector_base_rad=[(i+1)*rotation_step,0,0]),
             optimizer=dict(publishable=True)) for i in range(21)])


def test_rotation_branch_cut_is_not_a_full_turn_jump():
    change = module.rotation_changes([[np.pi-1e-4,0,0],[-np.pi+1e-4,0,0]])
    np.testing.assert_allclose(change, np.rad2deg([2e-4]), atol=1e-10)


def test_tracking_uses_previous_command_and_correct_rotation_composition():
    stats, pooled = module.episode_statistics(document(), {'termination_reason':'success'})
    np.testing.assert_allclose(pooled['tracking/previous_command_rotation_error_deg'], 0, atol=1e-12)
    np.testing.assert_allclose(pooled['tracking/10step_rotation_projection_gain'], 1)
    assert stats['metrics']['stable_boundary/delta_action_rotation_deg']['count'] == 2
    json.dumps(stats, allow_nan=False)


def test_full_strength_gripper_flip_and_numpy_boolean_are_serializable():
    doc = document(0)
    for i, frame in enumerate(doc['rollout']):
        frame['action'][6] = 1 if (i//2)%2 else -1
    stats, _ = module.episode_statistics(doc, {'termination_reason':'timeout'})
    assert stats['gripper_flips'] == 10
    assert stats['rapid_gripper_reversals_within_3_frames'] == 9
    assert stats['static_timeout'] is True
    json.dumps(dict(static_timeouts=sum([stats['static_timeout']])), allow_nan=False)
