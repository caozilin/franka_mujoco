from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tasktol.control.pose import TargetPose
from tasktol.data.collector import CollectionConfig, _activate_collection_tolerance
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.state import RotationalToleranceState


@pytest.mark.parametrize('bad', [[], [[0]*6], [[[0]*5]*2], [[[np.nan]*6]*2], [[[-.1]*6]*2], [[[1.]*6]*2]])
def test_tolerance_collection_rejects_invalid_boxes(tmp_path, bad):
    with pytest.raises(ValueError, match='Tolerance requires'):
        CollectionConfig(output_dir=tmp_path, subtask_rotation_tolerance_rad=bad)


def test_config_preserves_default_and_freezes_explicit_bounds(tmp_path):
    config = CollectionConfig(output_dir=tmp_path)
    assert config.subtask_rotation_tolerance_rad is None
    caps = np.full((2, 2, 6), .2)
    ranged = replace(config, subtask_rotation_tolerance_rad=caps)
    caps[:] = 0.
    assert ranged.subtask_rotation_tolerance_rad[0][0][0] == .2


def test_stage_activation_preserves_signed_bounds_and_strict_gripper_phases():
    state = RotationalToleranceState()
    release = RotationReleaseState(rotation_for_joint=lambda q: np.eye(3))
    target = TargetPose(np.zeros(3), np.eye(3))
    descriptor = SimpleNamespace(pregrasp=SimpleNamespace(target_rotation=np.eye(3), tolerance_frame=np.eye(3),ranged_axes=np.array([True,False,True])),
                                 postgrasp=SimpleNamespace(target_rotation=np.eye(3), tolerance_frame=np.eye(3),ranged_axes=np.ones(3,dtype=bool)))
    caps = [[.1, .2, 0., 0., .3, .4], [.2, .1, .3, .2, .1, .2]]
    _activate_collection_tolerance(state, release, ManipulationPhase.PREGRASP, 0,
        descriptor, caps, target, np.eye(3), subtask_changed=False)
    np.testing.assert_allclose(state.negative_limits, [.1, 0., .3])
    np.testing.assert_allclose(state.positive_limits, [.2, 0., .4])
    np.testing.assert_array_equal(state.ranged, [True, False, True])
    for phase in (ManipulationPhase.GRASP, ManipulationPhase.RELEASE):
        _activate_collection_tolerance(state, release, phase, 0, descriptor, caps,
            target, np.eye(3), subtask_changed=False)
        assert not state.ranged.any()


def test_subtask_activation_uses_accepted_released_orientation():
    from tasktol.geometry import rotation_matrix
    rotation = rotation_matrix(np.array([0., 0., .2]))
    state = RotationalToleranceState()
    release = RotationReleaseState(rotation_for_joint=lambda q: rotation)
    target = TargetPose(np.zeros(3), np.eye(3))
    stage = SimpleNamespace(target_rotation=rotation, tolerance_frame=rotation,ranged_axes=np.ones(3,dtype=bool))
    _activate_collection_tolerance(state, release, ManipulationPhase.PREGRASP, 1,
        SimpleNamespace(pregrasp=stage), [[.2]*6, [.2]*6], target, rotation, subtask_changed=True)
    np.testing.assert_allclose(target.rotation, rotation)
    assert release.stage_key == ('pregrasp', 1)


def test_live_successor_rebases_even_when_fingers_are_still_in_release(monkeypatch):
    from tasktol.counterfactual import runner
    from tasktol.geometry import rotation_matrix
    from tasktol.tasks.planning.types import TaskFrame

    nominal = rotation_matrix(np.array((np.pi, 0., 0.)))
    accepted = rotation_matrix(np.radians((0., 24., 0.))) @ nominal
    target = TargetPose(np.zeros(3), nominal.copy())
    tolerance = RotationalToleranceState()
    release = RotationReleaseState()
    release.begin_stage(('release', 0), optimized_rotation=accepted,
                        nominal_rotation=nominal)
    executor = SimpleNamespace(actions=[], subtask_index=0,
        perturbations=SimpleNamespace(samples={}), last_planning_stats={})

    def plan_next(data, position, rotation):
        np.testing.assert_allclose(rotation, accepted)
        executor.subtask_index = 1
        executor.frames = [TaskFrame(position.copy(), rotation.copy(), False, 'Retreat')]

    executor.plan_next_subtask = plan_next
    monkeypatch.setattr(runner, 'build_counterfactual_plan',
                        lambda *args: SimpleNamespace(interventions=()))
    spec = SimpleNamespace(pregrasp_rotation_vector_deg=(0.,)*3,
        postgrasp_rotation_vector_deg=(0.,)*3, stage='pregrasp', axis='x',
        direction=1, angle_deg=0., subtask_index=0)
    runner._plan_live_successor(spec, executor, None, target, accepted, 10, {},
                               tolerance=tolerance, release_state=release)
    # A zero-action strict Release solve must hold the accepted pose, rather
    # than transport the old 24-degree offset a second time (48 degrees).
    step = release.prepare_cycle(target.rotation, np.eye(3), np.zeros(3, dtype=bool),
                                 np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(step.stage_reference_rotation(), accepted, atol=1e-12)
    np.testing.assert_allclose(step.stage_relative_coordinates(accepted), 0., atol=1e-12)
