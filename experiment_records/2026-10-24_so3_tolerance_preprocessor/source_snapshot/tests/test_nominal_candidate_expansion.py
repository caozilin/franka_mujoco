"""Symmetry screening routes through the sole backend and caches IDs only."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tasktol.data.task_sets import training_tasks
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home, set_gripper_fully_open
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.planning.nominal_candidates import (
    ELIGIBLE_TASK_IDS, nominal_candidate_definitions, supports_nominal_selection,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.types import PlanningInfeasibleError, PreparedTaskPlan
from tasktol.teleop.nominal_preparation import _prepare


TASKS = {t.task_id: (s.runtime_scene, t.runtime_task) for s, t in training_tasks()}


@pytest.fixture(autouse=True)
def serial_mocked_candidate_checks(monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")


def setup(uid, seed=0):
    scene, task = TASKS[uid]
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, seed)
    set_gripper_fully_open(model, data, handles)
    mujoco.mj_forward(model, data)
    return scene, task, model, data, handles


def fake_result(*args, **kwargs):
    prepared = kwargs['prepared_nominal']
    assert prepared.frames
    assert len({f.gripper_closed for f in prepared.frames}) == 2
    for frame in prepared.frames:
        np.testing.assert_allclose(frame.rotation.T @ frame.rotation, np.eye(3), atol=1e-7)
        assert np.linalg.det(frame.rotation) == pytest.approx(1.)
    return SimpleNamespace(task_success=True, termination_reason='kinematic_success',
        evaluation=dict(trajectory_complete=True, optimizer_feasible=True,
                        robot_table_clearance={'distribution': {'minimum_m': .003}}, physics_steps=0),
        trajectory_kinematics=dict(mean_joint_velocity_rad_s=.3, total_joint_travel_rad=3.))


def test_scope_is_exactly_18_tasks_without_knob():
    assert len(ELIGIBLE_TASK_IDS) == 18
    assert ELIGIBLE_TASK_IDS <= TASKS.keys()
    assert not supports_nominal_selection(*TASKS['rotate_knob'])
    assert not supports_nominal_selection(*TASKS['geometry_region_cylinder_upright'])
    assert not supports_nominal_selection(*TASKS['close_cylindrical_pot_lid'])


@pytest.mark.parametrize('uid', sorted(ELIGIBLE_TASK_IDS - {
    'apple_then_banana_to_tray', 'round_handle_pot_pear_sequence'}))
def test_all_single_or_first_stage_candidates_cold_and_warm(uid, tmp_path, monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    scene, task, model, data, handles = setup(uid)
    candidates = nominal_candidate_definitions(model, data, scene, task)
    assert len(candidates) >= 2
    executor = PresetTaskExecutor(model, handles)
    saved = data.qpos.copy()
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=fake_result) as backend:
        executor.start(task, scene, data, *ee_pose(data, handles), episode_seed=0,
                       domain_randomization_enabled=True)
    metadata = executor.last_planning_stats['nominal_plan_table']
    record = json.loads(open(metadata['path']).read())
    assert len(record['observations']) == len(candidates)
    assert backend.call_count == sum(o['termination_reason'] != 'planner_infeasible' for o in record['observations'])
    assert all('frames' not in o for o in record['observations'])
    assert record['identity']['domain_randomization_enabled']
    assert all(not o['annotation_5mm_pass'] for o in record['observations'])
    expected = tuple(executor.frames)
    np.testing.assert_array_equal(data.qpos, saved)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('warm replay')):
        executor.start(task, scene, data, *ee_pose(data, handles), episode_seed=0,
                       nominal_cache_only=True, domain_randomization_enabled=True)
    assert executor.last_planning_stats['nominal_plan_table']['cache_hit']
    assert executor.last_planning_stats['nominal_plan_table']['entry_key'] == metadata['entry_key']
    assert len(executor.frames) == len(expected)
    for a, b in zip(expected, executor.frames):
        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(a.rotation, b.rotation)


@pytest.mark.parametrize('uid', ['apple_then_banana_to_tray', 'round_handle_pot_pear_sequence', 'stack_yellow_red_purple'])
def test_deferred_subtask_prepare_adopt_and_reuse(uid, tmp_path, monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    scene, task, model, data, handles = setup(uid)
    executor = PresetTaskExecutor(model, handles)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=fake_result):
        executor.start(task, scene, data, *ee_pose(data, handles), episode_seed=0,
                       domain_randomization_enabled=True)
    prepared = PreparedTaskPlan(scene, task, 'panda', data.qpos.copy(), tuple(executor.frames),
        dict(executor.perturbations.samples), dict(executor.last_planning_stats))
    adopted = PresetTaskExecutor(model, handles)
    adopted.start(task, scene, data, *ee_pose(data, handles), episode_seed=0,
                  domain_randomization_enabled=True, prepared_plan=prepared)
    while not adopted.needs_subtask_plan:
        adopted.trajectory_action()
    position, rotation = adopted.frames[-1].position, adopted.frames[-1].rotation
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=fake_result) as backend:
        next_plan, _ = _prepare(model, data, 'panda', scene, task, 0, 20, str(tmp_path), True,
            subtask_index=1, initial_position=position, initial_rotation=rotation,
            perturbations=adopted.perturbations.samples)
    count = len(nominal_candidate_definitions(model, data, scene, task, 1))
    assert count == (16 if uid == 'stack_yellow_red_purple' else 4 if uid == 'apple_then_banana_to_tray' else 2)
    assert backend.call_count == count
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('warm replay')):
        warm, _ = _prepare(model, data, 'panda', scene, task, 0, 20, str(tmp_path), True,
            cache_only=True, subtask_index=1, initial_position=position, initial_rotation=rotation,
            perturbations=adopted.perturbations.samples)
        adopted.adopt_next_subtask_plan(warm, data, position, rotation)
    assert adopted.subtask_index == 1
    assert len(adopted.last_planning_stats['nominal_plan_tables']) == (2 if uid == 'stack_yellow_red_purple' else 1)
    for a, b in zip(next_plan.frames, adopted.frames):
        np.testing.assert_array_equal(a.position, b.position)
    assert all(o['subtask_index'] in (0, 1) for o in adopted.last_planning_stats['nominal_plan_tables'])


def test_planner_infeasible_is_recorded_and_other_candidates_continue(tmp_path, monkeypatch):
    from tasktol.simulation.nominal_plan_table import select_nominal_candidate
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    scene, task, model, data, handles = setup('geometry_region_cylinder_lying')
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, *ee_pose(data, handles), nominal_selection_enabled=False,
                   _nominal_candidate_index=0)
    def build(i):
        if i == 0:
            raise PlanningInfeasibleError('CPU IK unavailable')
        return dict(frames=tuple(executor.frames), perturbations={})
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=fake_result) as backend:
        selected, metadata = select_nominal_candidate(model, data, handles,
            scene=scene, task=task, episode_seed=0, candidates=[dict(candidate_id='a'), dict(candidate_id='b')],
            build_candidate=build)
    assert selected == 1 and backend.call_count == 1
    failed = json.loads(open(metadata['path']).read())['observations'][0]
    assert failed['termination_reason'] == 'planner_infeasible'
    assert failed['selection_score'] is None and failed['total_joint_travel_rad'] is None


@pytest.mark.parametrize('uid, count', [('apple_then_banana_to_tray', 2), ('stack_yellow_red_purple', 2),
                                     ('round_handle_pot_pear_sequence', 3)])
def test_public_fk_backend_reaches_every_deferred_subtask(uid, count, tmp_path, monkeypatch):
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path))
    scene, task = TASKS[uid]
    def solve(controller, data, target, tolerance, state, dofs):
        # Check orchestration independently of solve quality. Real IK is
        # tested by the normal nominal-table/FK regression and smoke runs.
        q = data.qpos[controller.handles.qpos_ids].copy()
        reference = state.accepted_rotation.copy()
        step = SimpleNamespace(stage_reference_rotation=lambda: reference)
        return q, SimpleNamespace(feasible=True, status='test_feasible'), None, None, step
    with patch('tasktol.counterfactual.runner.solve_stage_relative_target', side_effect=solve), \
         patch('tasktol.counterfactual.runner._kinematic_collision_failure', return_value=None), \
         patch('tasktol.tolerance.release_state.RotationReleaseState.candidate',
               return_value=SimpleNamespace(stage_relative_tolerance_release_rad=np.zeros(3))), \
         patch('tasktol.counterfactual.runner.mujoco.mj_step', side_effect=AssertionError('physics')):
        result = run_counterfactual_trial(CounterfactualTrialSpec(scene=scene, task=task, seed=0,
            execution_mode='kinematic', angle_deg=0, maximum_frames=2000,
            kinematic_record_robot_table_clearance=True))
    assert result.evaluation.get('trajectory_complete'), result.evaluation
    assert result.evaluation['planned_subtasks'] == count
    assert result.evaluation['pending_subtasks'] == 0
    assert result.evaluation['physics_steps'] == 0
    assert len(result.evaluation['sqp_subtask_stage_release_extrema_deg']) == count
    angular = result.evaluation['sqp_rotation_release']
    assert len(angular['subtasks']) == count
    assert angular['whole_episode_release_deg'] == pytest.approx(0, abs=1e-10)
    assert len(result.domain_randomization['nominal_plan_tables']) == (2 if uid == 'stack_yellow_red_purple' else 1)


def test_stored_long_replay_does_not_schedule_additional_subtasks():
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
    from tasktol.counterfactual.intervention import build_counterfactual_plan
    scene, task, model, data, handles = setup('apple_then_banana_to_tray')
    executor = PresetTaskExecutor(model, handles)
    executor.start(task, scene, data, *ee_pose(data, handles), nominal_selection_enabled=False)
    assert executor._pending_subtask_planners
    plan = build_counterfactual_plan(executor.frames, 'pregrasp', 'x', 0.)
    marker = object()
    def replay(*args, **kwargs):
        assert args[5] is executor and not executor._pending_subtask_planners
        return marker
    with patch('tasktol.counterfactual.runner._setup_trial', return_value=(model, data, handles, plan, executor, {})), \
         patch('tasktol.counterfactual.runner._run_kinematic_only_trial', side_effect=replay):
        result = run_counterfactual_trial(CounterfactualTrialSpec(scene=scene, task=task,
            execution_mode='kinematic', angle_deg=0), dataset_nominal_frames=({'stored': True},))
    assert result is marker


def test_batch_resume_reads_result_without_running_backend(tmp_path, monkeypatch):
    from dataclasses import asdict
    import benchmark_nominal_candidate_expansion as batch
    from tasktol.simulation.nominal_plan_table import digest, write_record
    monkeypatch.setattr(batch, 'code_digest', lambda: 'frozen')
    spec = batch.make_spec('geometry_region_cylinder_lying', 0, 'panda', True)
    record = dict(identity=digest(dict(spec=asdict(spec), backend='frozen')),
                  task_id='geometry_region_cylinder_lying', seed=0, seconds=1., result={})
    path = tmp_path / record['task_id'] / 'seed_00000.json'
    write_record(path, record)
    with patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('resumed replay')):
        result = batch.job((record['task_id'], 0, 'panda', True, str(tmp_path), 'frozen'))
    assert result['identity'] == record['identity']
    with pytest.raises(ValueError, match='Changed/corrupt'):
        batch.job((record['task_id'], 0, 'panda', False, str(tmp_path), 'frozen'))
