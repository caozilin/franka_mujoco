"""Closed-loop carry-relative coordinate governor stress tests, empty + tasks.

All execution uses BenchmarkRunner or the maintained _run_condition preset
runner, and the sole PresetSimulationBackend. No diagnostic physics loop.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import json
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.benchmark.runner import BenchmarkCase, BenchmarkRunner
from tasktol.control.task_space.objective import ObjectiveSettings
from tasktol.data.task_sets import training_tasks
from tasktol.geometry import rotation_matrix, rotation_vector, rotation_tolerance_coordinates
from tasktol.policies.base import PolicyStep
from tasktol.simulation.robot import ee_pose
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.phases import ManipulationPhase
from tasktol.tolerance.frame import box_tolerance_frame
from tasktol.tolerance.oracle import TOLERANCE_MODE_POLICY_PREDICTED


VERSION = 3
MODES = ('raw', 'ema', 'governed')
TASKS = ('adjust_cylindrical_bottle', 'adjust_rectangular_bottle',
         'geometry_region_box_lying', 'round_handle_pot_pear_sequence')
VIOLATION_EPS_DEG = 1.e-4


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


class ControlOnlyEvaluator:
    """No task success claim in an object-free workspace."""
    success = False
    should_abort = False

    def observe_contacts(self, data, frame_index, time_s):
        pass

    def observe_frame(self, data, gripper_closed, frame_index=0, time_s=0.):
        pass

    def result(self, executor_finished, timed_out=False):
        return dict(success=False, termination_reason='control_sequence_finished', collision=None)


def empty_evaluator(model, data):
    return ControlOnlyEvaluator()


def objective():
    return ObjectiveSettings.delta_q_squared_conditioning_safeguard(
        motion_weight=1., conditioning_weight=0., ema_release_loss_weight=10.)


def perturb(bounds, kind, age, rng):
    if kind == 'constant' or age < 3:
        return bounds.copy()
    if kind == 'collapse':
        return np.zeros(6) if age >= 12 else bounds.copy()
    if kind == 'square':
        return bounds.copy() if ((age-3)//5) % 2 else np.zeros(6)
    if kind == 'noise':
        if age % 9 == 0:
            return np.zeros(6)
        return bounds * rng.uniform(0., 1., 6)
    if kind == 'tiny':
        return np.where(bounds > 0., np.radians(.001), 0.)
    if kind == 'asymmetric':
        result = bounds.copy()
        result[1::2] = 0.
        return result
    raise ValueError(kind)


def summarize(frames, step_deg):
    """Audit the logged FK command independently in each cycle's frozen chart."""
    accepted_deltas, held_deltas, strict_errors, strict_carries = [], [], [], []
    nominal_steps, command_steps, frame_steps = [], [], []
    mask_changes = 0
    mask_by_stage = {}
    events = []
    previous_nominal = previous_command = previous_frame = None
    contraction_frames = recovered_frames = rejected = 0
    enabled_frames = 0
    for frame in frames:
        nominal = rotation_matrix(np.array(frame['vla_nominal_target_pose']['rotation_vector_base_rad']))
        command = rotation_matrix(np.array(frame['controller_target_pose']['rotation_vector_base_rad']))
        chart = np.array(frame['tolerance']['tolerance_frame_rotation_matrix'])
        if previous_nominal is not None:
            nominal_steps.append(float(np.degrees(np.linalg.norm(rotation_vector(nominal@previous_nominal.T)))))
            command_steps.append(float(np.degrees(np.linalg.norm(rotation_vector(command@previous_command.T)))))
            frame_steps.append(float(np.degrees(np.linalg.norm(rotation_vector(chart@previous_frame.T)))))
        previous_nominal, previous_command, previous_frame = nominal, command, chart
        record = frame['tolerance'].get('coordinate_governor')
        if record is None or frame['phase'] not in ('pregrasp', 'postgrasp'):
            continue
        carry = np.array(record['carried_coordinates_rad'])
        reference = np.array(record['reference_rotation_matrix'])
        coordinates = rotation_tolerance_coordinates(command, reference, chart)
        delta = np.degrees(coordinates - carry)
        np.testing.assert_allclose(coordinates, record['command_coordinates_rad'], atol=1.e-8)
        publishable = frame['optimizer']['publishable']
        (accepted_deltas if publishable else held_deltas).append(np.abs(delta))
        rejected += int(not publishable)
        eligible = record['eligible_axes']
        if record['maximum_step_rad'] is not None:
            enabled_frames += 1
        if eligible is not None:
            eligible = np.array(eligible, dtype=bool)
            key = (frame['subtask_index'], frame['phase'])
            if key in mask_by_stage and not np.array_equal(mask_by_stage[key], eligible):
                mask_changes += 1
            mask_by_stage[key] = eligible
            if np.any(~eligible):
                strict_errors.append(float(np.max(np.abs(np.degrees(coordinates[~eligible])))))
                strict_carries.append(float(np.max(np.abs(np.degrees(carry[~eligible])))))
            desired = np.array(frame['tolerance']['rotation_tolerance_rad_raw']).reshape(3,2)
            violated = np.maximum.reduce((-desired[:,0]-coordinates, np.zeros(3), coordinates-desired[:,1]))
            recovered_frames += int(np.max(violated) < np.radians(.01))
            lower = np.array(record['effective_lower_limits_rad'])
            upper = np.array(record['effective_upper_limits_rad'])
            contraction_frames += int(np.any(lower < -desired[:,0]-1.e-8) or np.any(upper > desired[:,1]+1.e-8))
        if np.max(np.abs(delta)) > step_deg + VIOLATION_EPS_DEG:
            events.append(dict(index=frame['index'], phase=frame['phase'],
                               publishable=publishable, extra_deg=delta.tolist(),
                               carry_deg=np.degrees(carry).tolist(),
                               command_deg=np.degrees(coordinates).tolist(),
                               strict_conflict=record['strict_step_conflict'],
                               status=frame['optimizer']['status']))
    a = np.array(accepted_deltas).reshape(-1,3)
    h = np.array(held_deltas).reshape(-1,3)
    return dict(
        frames=len(frames), audited_frames=len(a)+len(h), accepted_frames=len(a), rejected_frames=rejected,
        enabled_frames=enabled_frames,
        accepted_max_extra_axis_deg=np.max(a,axis=0).tolist() if len(a) else None,
        accepted_max_extra_deg=float(np.max(a)) if len(a) else None,
        accepted_p99_extra_deg=float(np.percentile(np.max(a,axis=1),99)) if len(a) else None,
        accepted_violation_frames=int(sum(np.max(v)>step_deg+VIOLATION_EPS_DEG for v in a)),
        held_max_extra_deg=float(np.max(h)) if len(h) else None,
        held_violation_frames=int(sum(np.max(v)>step_deg+VIOLATION_EPS_DEG for v in h)),
        strict_max_error_deg=max(strict_errors,default=0.),
        strict_max_carry_deg=max(strict_carries,default=0.), mask_changes=mask_changes,
        corrected_boundary_frames=contraction_frames, latest_requirement_satisfied_frames=recovered_frames,
        nominal_max_step_deg=max(nominal_steps,default=0.), nominal_total_rotation_deg=sum(nominal_steps),
        command_max_step_deg=max(command_steps,default=0.), frame_max_step_deg=max(frame_steps,default=0.),
        optimizer_max_ms=max((f['optimizer']['elapsed_ms'] for f in frames),default=0.),
        optimizer_statuses={s:sum(f['optimizer']['status']==s for f in frames)
                            for s in sorted({f['optimizer']['status'] for f in frames})},
        violation_events=events,
    )


def empty_scenarios():
    # (initial reference offset rotvec, eligible axes, disturbance, nominal action, frames)
    return {
        'zero_z': ((0.,0.,30.), (False,False,True), 'zero', 'hold', 24),
        'tiny_z': ((0.,0.,30.), (False,False,True), 'tiny', 'hold', 24),
        'wide_harmless': ((0.,0.,5.), (False,False,True), 'wide', 'hold', 24),
        'alternating_z': ((0.,0.,30.), (False,False,True), 'square', 'hold', 40),
        'noise_xyz': ((15.,15.,15.), (True,True,True), 'noise', 'hold', 45),
        'zero_xyz': ((15.,15.,15.), (True,True,True), 'zero', 'hold', 24),
        'asymmetric_z': ((0.,0.,30.), (False,False,True), 'asymmetric', 'hold', 24),
        'carry_nominal_45': ((0.,0.,30.), (False,False,True), 'zero', 'yaw', 32),
        'fixed_mask_frame_crosstalk': ((0.,-30.,0.), (False,True,False), 'square', 'yaw', 40),
        'tilt_heading_noise': ((0.,-20.,0.), (False,True,False), 'noise', 'tilt', 60),
    }


class EmptyStressPolicy:
    def __init__(self, env, scenario, mode, seed):
        self.env, self.scenario, self.mode = env, scenario, mode
        self.rng = np.random.default_rng(20261024+seed)
        self.index=0

    def reset(self):
        env=self.env
        offset, mask, kind, motion, count=self.scenario
        state=env._rotational_tolerance
        state._limits_ema.alpha=.25 if self.mode=='ema' else 1.
        bounds=np.repeat(np.radians(np.array(mask,dtype=float)*30.),2)
        env._activate_tolerance_phase(ManipulationPhase.PREGRASP,
            env._prediction_decoder.decode(ManipulationPhase.PREGRASP,bounds))
        _, physical=ee_pose(env.data,env.handles)
        nominal=rotation_matrix(-np.radians(offset))@physical
        env.target.rotation=nominal.copy()
        release=env._rotation_release_state
        budget=release.maximum_release_coordinate_step_rad
        release.maximum_release_coordinate_step_rad=None
        release.begin_stage(release.stage_key,optimized_rotation=nominal,nominal_rotation=nominal)
        first=release.prepare_cycle(nominal,box_tolerance_frame(nominal),np.array(mask),
                                    -bounds[0::2],bounds[1::2])
        release.commit(physical,first)
        release.maximum_release_coordinate_step_rad=budget
        self.base=bounds

    def infer(self, observation):
        offset,mask,kind,motion,count=self.scenario
        age=self.index
        if kind=='zero': bounds=np.zeros(6)
        elif kind=='wide': bounds=self.base*(1. if age%2 else 1./3.)
        else: bounds=perturb(self.base,kind,age,self.rng)
        action=np.zeros(7); action[6]=-1.
        direction=1. if (age//10)%2==0 else -1.
        if motion=='yaw': action[5]=np.radians(direction*4.5)
        if motion=='tilt': action[3:6]=np.radians((direction*.75,0.,direction*2.25))
        self.index+=1
        return dict(actions=action, rotation_tolerance=bounds)


def run_empty(name, mode, seed, root, budget_deg):
    output=Path(root)/'empty'/name/mode/f'seed_{seed:02d}'
    cache=output/'summary.json'
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get('frame_mode') == 'realtime_nominal':
            return cached
    scenario=empty_scenarios()[name]
    env=MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=output,width=64,height=48,record_media=False,write_rollout=True,
        tolerance_mode=TOLERANCE_MODE_POLICY_PREDICTED,terminate_on_evaluation=False,
        tolerance_frame_mode='realtime_nominal',
        maximum_release_coordinate_step_rad=np.radians(budget_deg) if mode=='governed' else None,
        objective_settings=objective(), evaluator_factory=empty_evaluator,
    ))
    try:
        result=BenchmarkRunner(env).run_case(EmptyStressPolicy(env,scenario,mode,seed),
            BenchmarkCase(SceneManager.EMPTY_SCENE,'coordinate_stress',seed,
                          'Execute the empty-workspace control sequence',maximum_steps=scenario[-1],replan_steps=1))
        stats=summarize(env._frames,budget_deg)
        stats.update(group='empty',name=name,mode=mode,seed=seed,version=VERSION,
                     frame_mode='realtime_nominal',
                     finished=result.frames==scenario[-1],termination=result.termination_reason,
                     task_success=None, active_scene_bodies=env._domain_randomization['active_scene_bodies'],
                     table_present=mujoco.mj_name2id(env.model,mujoco.mjtObj.mjOBJ_BODY,'work_surface')>=0)
        write_json(cache,stats)
        return stats
    finally:env.close()


class TaskDisturbance:
    def __init__(self,pattern,mode,seed):
        self.pattern,self.mode=pattern,mode
        self.rng=np.random.default_rng(20261024+seed)
        self.ages={}
        self.inputs=[]

    def __call__(self,env,step):
        phase=ManipulationPhase.from_key(step.phase_override)
        if phase not in (ManipulationPhase.PREGRASP,ManipulationPhase.POSTGRASP):
            return step
        env._rotational_tolerance._limits_ema.alpha=.25 if self.mode=='ema' else 1.
        # The backend recognizes a new semantic subtask inside step(). Preview
        # that same classifier without mutating it: using the previous frame's
        # index would freeze the preceding object's mask on the first new frame.
        preview = deepcopy(env.phase_classifier).update_from_data(
            env.data, bool(step.action[6] >= 0.), phase_override=phase,
        )
        plan = env._ground_truth_stage_plan
        stage = plan.stable_stage(phase, min(preview.subtask_index, len(plan.subtasks)-1))
        base = stage.rotation.rotation_tolerance_bounds_rad.copy()
        key=(preview.subtask_index,phase.key)
        age=self.ages.get(key,0);self.ages[key]=age+1
        bounds=perturb(base,self.pattern,age,self.rng)
        self.inputs.append(dict(frame=len(env._frames),phase=phase.key,age=age,subtask_index=preview.subtask_index,
                                baseline_deg=np.degrees(base).tolist(),prediction_deg=np.degrees(bounds).tolist()))
        return PolicyStep(step.action,rotation_tolerance_rad=bounds,phase_override=step.phase_override)


def run_task(task_id,pattern,mode,seed,root,budget_deg):
    output=Path(root)/'tasks'/task_id/pattern/mode/f'seed_{seed:02d}'
    cache=output/'summary.json'
    if cache.exists():return json.loads(cache.read_text())
    scene,task=next((s,t) for s,t in training_tasks() if t.task_id==task_id)
    callback=TaskDisturbance(pattern,mode,seed)
    captured={}
    def capture(frames):
        captured.update(summarize(frames,budget_deg))
        write_json(output/'trace.json',dict(rollout=frames,disturbance=callback.inputs))
    result=_run_condition(scene.scene_id,scene.runtime_scene,task.task_id,task.runtime_task,
        task.instructions[0],seed,'release_30deg',output,
        objective_settings_override=objective(),record_media=False,tolerance_frame_mode='realtime_nominal',
        tolerance_mode_override=TOLERANCE_MODE_POLICY_PREDICTED,policy_step_transform=callback,
        maximum_release_coordinate_step_rad=np.radians(budget_deg) if mode=='governed' else None,
        trajectory_observer=capture)
    captured.update(group='task',name=task_id,pattern=pattern,mode=mode,seed=seed,version=VERSION,
                    finished=result['executor_finished'],task_success=result['task_success'],termination=result['termination_reason'])
    write_json(output/'episode.json',result)
    write_json(cache,captured)
    return captured


def dispatch(item,root,budget):
    if item[0]=='empty':return run_empty(*item[1:],root,budget)
    return run_task(*item[1:],root,budget)


def audit_episode(frames):
    """Rebuild frame, carry transport and corrected faces from saved rotations."""
    maxima = dict(frame_error_deg=0., carry_error_deg=0., boundary_error_deg=0.,
                  accepted_box_violation_deg=0., stage_nominal_span_deg=0.)
    previous = None
    stage_rotations = {}
    publishable = rejected = strict_conflicts = semantic_enabled = 0
    closing_angles = []
    for frame in frames:
        nominal = rotation_matrix(np.array(frame['vla_nominal_target_pose']['rotation_vector_base_rad']))
        command = rotation_matrix(np.array(frame['controller_target_pose']['rotation_vector_base_rad']))
        actual_frame = np.array(frame['tolerance']['tolerance_frame_rotation_matrix'])
        expected_frame = box_tolerance_frame(nominal)
        maxima['frame_error_deg'] = max(maxima['frame_error_deg'], float(np.degrees(
            np.linalg.norm(rotation_vector(actual_frame @ expected_frame.T)))))
        closing_angles.append(float(np.degrees(np.arccos(np.clip(abs(nominal[2, 1]), 0., 1.)))))
        key = (frame['subtask_index'], frame['phase'])
        stage_rotations.setdefault(key, []).append(nominal)
        publishable += int(frame['optimizer']['publishable'])
        rejected += int(not frame['optimizer']['publishable'])
        record = frame['tolerance'].get('coordinate_governor')
        if record is None:
            previous = None
            continue
        reference = np.array(record['reference_rotation_matrix'])
        carry = np.array(record['carried_rotation_matrix'])
        if previous is not None and previous[0] == key:
            expected_carry = previous[1] @ previous[2].T @ reference
            maxima['carry_error_deg'] = max(maxima['carry_error_deg'], float(np.degrees(
                np.linalg.norm(rotation_vector(carry @ expected_carry.T)))))
        if frame['optimizer']['publishable']:
            previous = (key, command, reference)
        budget = record['maximum_step_rad']
        if budget is None:
            continue
        semantic_enabled += int(frame['phase'] not in ('pregrasp', 'postgrasp'))
        eligible = np.array(record['eligible_axes'], dtype=bool)
        truth = frame.get('task_tolerance_ground_truth')
        if truth is not None:
            expected_eligible = np.any(np.array(truth['rotation_tolerance_rad']).reshape(3, 2) > 0., axis=1)
            np.testing.assert_array_equal(eligible, expected_eligible)
        c = rotation_tolerance_coordinates(carry, reference, actual_frame)
        np.testing.assert_allclose(c, record['carried_coordinates_rad'], atol=1.e-8)
        strict_conflicts += int(np.any((~eligible) & (np.abs(c) > budget)))
        desired = np.array(frame['tolerance']['rotation_tolerance_rad_raw']).reshape(3, 2)
        expected_lower = np.where(eligible, np.minimum(-desired[:, 0], c+budget), 0.)
        expected_upper = np.where(eligible, np.maximum(desired[:, 1], c-budget), 0.)
        lower, upper = (np.array(record[k]) for k in
                        ('effective_lower_limits_rad', 'effective_upper_limits_rad'))
        maxima['boundary_error_deg'] = max(maxima['boundary_error_deg'],
            float(np.degrees(max(np.max(abs(expected_lower-lower)), np.max(abs(expected_upper-upper))))))
        if frame['optimizer']['publishable']:
            e = rotation_tolerance_coordinates(command, reference, actual_frame)
            maxima['accepted_box_violation_deg'] = max(maxima['accepted_box_violation_deg'],
                float(np.degrees(max(0., np.max(lower-e), np.max(e-upper)))))
    # Exact pairwise geodesic diameter of each continuous semantic stage;
    # excludes orientation rebases between phases from large-motion evidence.
    from scipy.spatial.transform import Rotation
    for matrices in stage_rotations.values():
        q = Rotation.from_matrix(np.array(matrices)).as_quat()
        span = float(np.degrees(2.*np.arccos(np.clip(np.min(abs(q @ q.T)), 0., 1.))))
        maxima['stage_nominal_span_deg'] = max(maxima['stage_nominal_span_deg'], span)
    return dict(**maxima, all_publishable_frames=publishable, all_rejected_frames=rejected,
                strict_conflict_frames=strict_conflicts, semantic_governor_frames=semantic_enabled,
                minimum_closing_vertical_angle_deg=min(closing_angles, default=90.))


def audit_results(root, budget_deg):
    episodes = []
    for path in sorted(root.glob('**/summary.json')):
        record = json.loads(path.read_text())
        if record.get('version') != VERSION:
            raise ValueError(f'Unexpected cached protocol: {path}')
        trace = path.with_name('trace.json')
        if not trace.exists():
            trace = path.with_name('rollout.json')
        saved = json.loads(trace.read_text())
        frames = saved['rollout']
        for prediction in saved.get('disturbance', ()):
            frame = frames[prediction['frame']]
            truth = frame['task_tolerance_ground_truth']
            np.testing.assert_allclose(prediction['baseline_deg'],
                np.degrees(truth['rotation_tolerance_rad']), atol=1.e-8)
            if 'subtask_index' in prediction:
                assert prediction['subtask_index'] == frame['subtask_index']
        checked = summarize(frames, budget_deg)
        for key in ('accepted_frames', 'rejected_frames', 'accepted_violation_frames',
                    'held_violation_frames', 'mask_changes'):
            assert checked[key] == record[key], (path, key)
        record.update(audit_episode(frames))
        for key in ('frame_error_deg', 'carry_error_deg', 'boundary_error_deg'):
            assert record[key] < 1.e-6, (path, key, record[key])
        assert record['semantic_governor_frames'] == 0, path
        record['trace'] = str(trace)
        episodes.append(record)
    aggregates = []
    for group in ('empty', 'task'):
        for mode in MODES:
            selected = [e for e in episodes if e['group'] == group and e['mode'] == mode]
            aggregates.append(dict(group=group, mode=mode, episodes=len(selected),
                finished=sum(e['finished'] for e in selected),
                task_success=sum(e['task_success'] is True for e in selected),
                accepted_frames=sum(e['accepted_frames'] for e in selected),
                rejected_frames=sum(e['rejected_frames'] for e in selected),
                all_rejected_frames=sum(e['all_rejected_frames'] for e in selected),
                accepted_max_extra_deg=max((e['accepted_max_extra_deg'] or 0. for e in selected),default=0.),
                accepted_violation_frames=sum(e['accepted_violation_frames'] for e in selected),
                corrected_boundary_frames=sum(e['corrected_boundary_frames'] for e in selected)))
    write_json(root/'audit.json', dict(episodes=episodes, aggregates=aggregates))
    fields = ['group','name','pattern','mode','seed','finished','task_success','accepted_frames',
              'rejected_frames','all_rejected_frames','accepted_max_extra_deg',
              'accepted_violation_frames','corrected_boundary_frames','strict_max_error_deg',
              'strict_max_carry_deg','stage_nominal_span_deg','minimum_closing_vertical_angle_deg',
              'frame_error_deg','carry_error_deg','boundary_error_deg','accepted_box_violation_deg']
    with (root/'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader(); writer.writerows(episodes)
    print(json.dumps(aggregates,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('analysis_results/coordinate_governor_closed_loop_20261024'))
    parser.add_argument('--group',choices=('empty','tasks','all'),default='all')
    parser.add_argument('--mode',choices=MODES,action='append')
    parser.add_argument('--task-id',action='append')
    parser.add_argument('--scenario',action='append')
    parser.add_argument('--pattern',choices=('constant','collapse','square','noise'),action='append')
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--budget-deg',type=float,default=4.5)
    parser.add_argument('--audit-only',action='store_true',help='Reconstruct metrics from saved complete traces')
    args=parser.parse_args()
    if args.seeds<1 or args.workers<1 or not 0.<args.budget_deg<180.:parser.error('Invalid count or budget')
    if args.audit_only:
        audit_results(args.output_dir,args.budget_deg)
        return
    work=[];modes=args.mode or MODES
    if args.group in ('empty','all'):
        work.extend(('empty',name,mode,0) for name in (args.scenario or empty_scenarios()) for mode in modes)
    if args.group in ('tasks','all'):
        work.extend(('task',task,pattern,mode,seed) for task in (args.task_id or TASKS)
                    for pattern in (args.pattern or ('collapse','square','noise'))
                    for mode in modes for seed in range(args.seeds))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    config=dict(version=VERSION,budget_deg=args.budget_deg,seeds=args.seeds,modes=modes,
                protocol='carry-relative fixed-XYZ per-axis; stage eligibility fixed; 20 iterations / 95 ms',
                tolerance_frame_mode='realtime_nominal', control_hz=10,
                patterns=args.pattern or ['collapse','square','noise'],
                task_ids=args.task_id or list(TASKS),
                maximum_iterations=20, maximum_cpu_time_s=.095,
                objective=dict(delta_q_squared_weight=1.,ema_release_loss_weight=10.,conditioning_weight=0.),
                initialization_frames_per_stable_stage=3)
    config_path=args.output_dir/'configuration.json'
    if config_path.exists():
        old=json.loads(config_path.read_text())
        if old['budget_deg']!=args.budget_deg or old['version']!=VERSION:parser.error('Cached protocol differs')
    write_json(config_path,config)
    episodes=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(dispatch,item,str(args.output_dir),args.budget_deg):item for item in work}
        for i,future in enumerate(as_completed(pending),1):
            item=pending[future]
            try:
                record=future.result();episodes.append(record)
                print(f"[{i}/{len(work)}] {item}: accepted={record['accepted_frames']} rejected={record['rejected_frames']} "
                      f"max={record['accepted_max_extra_deg']} violations={record['accepted_violation_frames']} "
                      f"finished={record['finished']} success={record['task_success']}",flush=True)
            except Exception as error:
                errors.append(dict(case=item,error=f'{type(error).__name__}: {error}'))
                print(errors[-1],flush=True)
            write_json(args.output_dir/'results.json',dict(configuration=config,episodes=episodes,errors=errors))


if __name__=='__main__':main()
