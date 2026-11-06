"""Official-backend closed-loop comparison and independent SO(3) diagnostics."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import itertools
import json
import multiprocessing
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_tolerance_boundary_governor import (
    EmptyStressPolicy, TaskDisturbance, empty_evaluator, empty_scenarios, objective, write_json,
)
from benchmark_geometry_metric_diagnostics import _run_condition
from benchmark_coordinate_vs_actual_rotation import nominal_pair
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig, MuJoCoVLABenchmarkEnvironment
from tasktol.benchmark.runner import BenchmarkCase, BenchmarkRunner
from tasktol.control.ipopt import IpoptIK, IpoptSettings
from tasktol.control.pose import TargetPose
from tasktol.control.task_space.types import AxisTask, TaskKind
from tasktol.data.task_sets import training_tasks
from tasktol.geometry import rotation_matrix, rotation_tolerance_coordinates, rotation_from_tolerance_coordinates
from tasktol.simulation.robot import ee_pose
from tasktol.simulation.robot import find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.simulation.loader import load_scene_model
from tasktol.tolerance.oracle import TOLERANCE_MODE_POLICY_PREDICTED
from tasktol.tolerance.frame import box_tolerance_frame
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings, preprocess_so3_box, rotation_distance
from tasktol.tolerance.release_state import RotationReleaseState


MODES = ('baseline', 'coordinate', 'so3_monitor', 'so3_reject', 'so3_l2_monitor', 'so3_l2_reject',
         'so3_tsr_monitor', 'so3_tsr_reject')
TASKS = ('adjust_cylindrical_bottle', 'adjust_rectangular_bottle',
         'geometry_region_box_lying', 'round_handle_pot_pear_sequence')
BUDGET = float(np.sqrt(3.)*np.radians(4.5))


def settings_for(mode):
    if not mode.startswith('so3'):
        return None
    return SO3PreprocessorSettings(acceptance_mode='reject' if mode.endswith('reject') else 'monitor',
        expansion_objective='squared_l2' if mode.startswith(('so3_l2', 'so3_tsr')) else 'l1',
        max_starts=3 if mode.startswith('so3_l2') else 1,
        recovery_strategy='tsr_scalar' if mode.startswith('so3_tsr') else 'joint')


def distribution(values):
    if not values:
        return None
    return dict(mean=float(np.mean(values)),p95=float(np.percentile(values,95)),
                p99=float(np.percentile(values,99)),maximum=float(np.max(values)))


def summarize(frames, initial_rotation=None):
    angles, accepted_angles, prep, wall, core = [], [], [], [], []
    candidate_excess = published_excess = rejected = stable = 0
    compatible = expanded = unknown = mask_changes = 0
    statuses, masks = {}, {}
    expansion = []
    previous = initial_rotation
    for f in frames:
        command = rotation_matrix(np.array(f['controller_target_pose']['rotation_vector_base_rad']))
        r = f['tolerance'].get('so3_preprocessor')
        stable_phase = f['phase'] in ('pregrasp','postgrasp')
        if f.get('control_chain_wall_ms') is not None:
            wall.append(f['control_chain_wall_ms'])
        if f['optimizer'].get('control_wall_ms') is not None:
            core.append(f['optimizer']['control_wall_ms'])
        if stable_phase:
            stable += 1
            accepted = f['optimizer']['publishable']
            rejected += int(not accepted)
            reference = np.array(r['previous_accepted_rotation']) if r else previous
            if reference is not None:
                angle = float(np.degrees(rotation_distance(command,reference)))
                angles.append(angle)
                if accepted:
                    accepted_angles.append(angle)
                    published_excess += int(angle>np.degrees(BUDGET+SO3PreprocessorSettings().publication_tolerance_rad))
            if r:
                prep.append(r['elapsed_ms'])
                compatible += int(r['latest_compatible'] is True)
                expanded += int(r['expansion_rad'] is not None and r['expansion_rad']>1.e-9)
                unknown += int(r['witness'] is None)
                expansion.append(0. if r['expansion_rad'] is None else float(np.degrees(r['expansion_rad'])))
                statuses[r['status']] = statuses.get(r['status'],0)+1
                key = (f['subtask_index'],f['phase'])
                mask = r['semantic_eligible_axes']
                mask_changes += int(key in masks and masks[key]!=mask)
                masks[key]=mask
                # Independent matrix reconstruction of the preprocessing witness.
                if r['witness'] is not None:
                    cg=f['tolerance']['coordinate_governor']
                    ref=np.array(cg['reference_rotation_matrix'])
                    frame=np.array(f['tolerance']['tolerance_frame_rotation_matrix'])
                    witness=rotation_from_tolerance_coordinates(ref,frame,np.array(r['witness']))
                    assert rotation_distance(witness,reference)<=BUDGET+1.e-8
                    np.testing.assert_array_equal(np.array(r['witness'])[~np.array(mask,dtype=bool)],0.)
                candidate_excess += int(f['optimizer']['so3_budget_exceeded'] is True)
        previous=command
    return dict(frames=len(frames),stable_frames=stable,rejected_frames=rejected,
                published_over_budget=published_excess,candidate_over_budget=candidate_excess,
                actual_command_angle_deg=distribution(accepted_angles),
                preprocessing_ms=distribution(prep),control_core_ms=distribution(core),
                control_chain_ms=distribution(wall),latest_zero_expansion_frames=compatible,
                expanded_frames=expanded,unresolved_or_empty_frames=unknown,mask_changes=mask_changes,
                expansion_sum_deg=sum(expansion),statuses=statuses)


class SO3EmptyPolicy(EmptyStressPolicy):
    def reset(self):
        release=self.env._rotation_release_state
        saved=release.so3_preprocessor
        release.so3_preprocessor=None
        super().reset()
        release.so3_preprocessor=saved
        self.initial_rotation=release.accepted_rotation.copy()


def scenarios():
    result=empty_scenarios()
    result['negative_y']=((0.,-30.,0.),(False,True,False),'zero','hold',24)
    result['strict_hold']=((0.,0.,0.),(False,False,False),'constant','hold',16)
    return result


def run_case(item, root):
    kind,name,pattern,mode,seed=item
    output=Path(root)/kind/name/str(pattern)/mode/f'seed_{seed:02d}'
    cache=output/'summary.json'
    if cache.exists():return json.loads(cache.read_text())
    settings=settings_for(mode)
    if kind=='empty':
        scenario=scenarios()[name]
        env=MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
            output_dir=output,width=64,height=48,record_media=False,write_rollout=True,
            tolerance_mode=TOLERANCE_MODE_POLICY_PREDICTED,tolerance_frame_mode='realtime_nominal',
            terminate_on_evaluation=False,so3_preprocessor=settings,
            maximum_release_coordinate_step_rad=np.radians(4.5) if mode=='coordinate' else None,
            objective_settings=objective(),evaluator_factory=empty_evaluator))
        try:
            policy=SO3EmptyPolicy(env,scenario,'raw',seed)
            result=BenchmarkRunner(env).run_case(policy,
                BenchmarkCase(SceneManager.EMPTY_SCENE,'so3_stress',seed,'Empty control sequence',
                              maximum_steps=scenario[-1],replan_steps=1))
            summary=summarize(env._frames, policy.initial_rotation)
            summary.update(finished=result.frames==scenario[-1],task_success=None,termination=result.termination_reason)
            # Re-evaluate commands via MuJoCo FK of saved joint commands.
            scratch=mujoco.MjData(env.model)
            mujoco.mj_copyData(scratch,env.model,env.data)
            error=0.
            for f in env._frames:
                scratch.qpos[env.handles.qpos_ids]=f['optimizer']['joint_target_rad']
                mujoco.mj_kinematics(env.model,scratch)
                actual=ee_pose(scratch,env.handles)[1]
                logged=rotation_matrix(np.array(f['controller_target_pose']['rotation_vector_base_rad']))
                error=max(error,rotation_distance(actual,logged))
            summary['independent_fk_max_error_rad']=error
            assert error<1.e-7
        finally:env.close()
    else:
        scene,task=next((s,t) for s,t in training_tasks() if t.task_id==name)
        callback=TaskDisturbance(pattern,'raw',seed)
        captured={}
        def capture(frames):
            captured.update(summarize(frames))
            write_json(output/'trace.json',dict(rollout=frames,disturbance=callback.inputs))
        result=_run_condition(scene.scene_id,scene.runtime_scene,task.task_id,task.runtime_task,
            task.instructions[0],seed,'release_30deg',output,
            objective_settings_override=objective(),record_media=False,tolerance_frame_mode='realtime_nominal',
            tolerance_mode_override=TOLERANCE_MODE_POLICY_PREDICTED,policy_step_transform=callback,
            so3_preprocessor=settings,
            maximum_release_coordinate_step_rad=np.radians(4.5) if mode=='coordinate' else None,
            trajectory_observer=capture)
        write_json(output/'episode.json',result)
        summary=dict(**captured,finished=result['executor_finished'],task_success=result['task_success'],termination=result['termination_reason'])
    summary.update(kind=kind,name=name,pattern=pattern,mode=mode,seed=seed)
    write_json(cache,summary)
    return summary


def geometry_and_performance(root, samples=150):
    rng=np.random.default_rng(20261024)
    timing=[];oracle=[]
    for mask_tuple in itertools.product((False,True),repeat=3):
        mask=np.array(mask_tuple);d=int(sum(mask))
        for kind in ('compatible','collapse','random'):
            times=[];states={}
            for k in range(samples):
                old=np.radians(rng.uniform(-30.,30.,3))*mask
                prev=Rotation.from_euler('xyz',old).as_matrix()
                up=np.radians(np.full(3,30.))*mask
                lo=-up
                if kind=='collapse':lo=up=np.zeros(3)
                if kind=='random':lo=-np.radians(rng.uniform(0.,30.,3))*mask;up=np.radians(rng.uniform(0.,30.,3))*mask
                r=preprocess_so3_box(prev,np.eye(3),np.eye(3),old,lo,up,mask)
                times.append(r.elapsed_ms);states[r.status]=states.get(r.status,0)+1
                if k<3 and d>=2:
                    # Independent dense oracle is a numerical reference, not
                    # a claim of a continuous global optimality certificate.
                    axes=np.flatnonzero(mask)
                    grid=np.array(list(itertools.product(np.linspace(-30.,30.,41),repeat=d)))
                    e=np.zeros((len(grid),3));e[:,axes]=np.radians(grid)
                    mats=Rotation.from_euler('xyz',e)
                    delta=mats.inv()*Rotation.from_matrix(prev)
                    ok=delta.magnitude()<=BUDGET
                    costs=np.sum(np.maximum.reduce((lo-e,np.zeros_like(e),e-up)),axis=1)
                    squared_costs=np.sum((e-np.clip(e,lo,up))**2,axis=1)
                    best=float(np.min(costs[ok])) if np.any(ok) else None
                    oracle.append(dict(mask=mask_tuple,kind=kind,sample=k,status=r.status,
                        returned_expansion_deg=None if r.expansion_rad is None else float(np.degrees(r.expansion_rad)),
                        dense_best_deg=None if best is None else float(np.degrees(best)),
                        returned_expansion_squared_deg2=None if r.expansion_squared_rad2 is None else
                            float(r.expansion_squared_rad2*(180./np.pi)**2),
                        dense_best_squared_deg2=None if not np.any(ok) else
                            float(np.min(squared_costs[ok])*(180./np.pi)**2),
                        dense_has_feasible=bool(np.any(ok)),global_minimum_proven=r.global_minimum_proven))
            timing.append(dict(mask=mask_tuple,dimension=d,kind=kind,samples=samples,
                               timing_ms=distribution(times),elapsed_ms_samples=times,statuses=states))
    # The earlier 45-degree counterexample must now accept exactly 25 degrees.
    before,after,pathmin=nominal_pair();frame=box_tolerance_frame(after)
    previous=rotation_from_tolerance_coordinates(before,box_tolerance_frame(before),np.radians((0,30,0)))
    carry=rotation_tolerance_coordinates(previous@before.T@after,after,frame)
    case=preprocess_so3_box(previous,after,frame,carry,np.radians((0,-25,0)),np.radians((0,25,0)),(0,1,0))
    assert case.latest_compatible and case.expansion_rad==0.
    result=dict(timings=timing,dense_oracle=oracle,case_45=dict(path_min_angle_deg=pathmin,result=case.as_dict()))
    write_json(root/'geometry_performance.json',result)
    return result


def same_state_ik(root):
    """Same q/history/objective; compare ONLY the input tolerance boundaries."""
    before, after, minimum_angle = nominal_pair()
    desired = rotation_from_tolerance_coordinates(before,box_tolerance_frame(before),np.radians((0,30,0)))
    model=load_scene_model(SceneManager.EMPTY_SCENE,'panda')
    handles=find_handles(model);data=mujoco.MjData(model);set_home(model,data,handles)
    position,_=ee_pose(data,handles)
    controller=IpoptIK(model,handles,IpoptSettings(max_iterations=200,max_cpu_time_s=2.),objective_settings=objective())
    q0,diag=controller.solve(data,TargetPose(position,desired),np.ones(6,dtype=bool))
    assert diag.feasible,diag.status
    data.qpos[handles.qpos_ids]=q0;mujoco.mj_forward(model,data)
    previous=ee_pose(data,handles)[1];rows=[]
    for upper_y in (30.,25.,10.,0.):
        upper=np.radians((0.,upper_y,0.));mask=np.array((False,True,False))
        def state_for(mode):
            state=RotationReleaseState()
            state.begin_stage('pre',optimized_rotation=before,nominal_rotation=before)
            step=state.prepare_cycle(before,box_tolerance_frame(before),mask,-np.radians((0,30,0)),np.radians((0,30,0)))
            state.commit(previous,step)
            if mode=='coordinate':state.maximum_release_coordinate_step_rad=np.radians(4.5)
            if mode.startswith('so3'):state.so3_preprocessor=settings_for(mode+'_monitor')
            return state
        row=dict(latest_upper_y_deg=upper_y,modes={})
        for mode in ('legacy','direct_latest','coordinate','so3','so3_l2','so3_tsr'):
            state=state_for(mode)
            step=state.prepare_cycle(after,box_tolerance_frame(after),upper>0,-upper,upper)
            if mode=='direct_latest':
                step=replace(step,effective_lower_limits=-upper,effective_upper_limits=upper,mask=upper>0)
            probe=controller.fork()
            for axis in range(3):
                task=AxisTask(TaskKind.FLAT_RANGE,lower=step.effective_lower_limits[axis],upper=step.effective_upper_limits[axis]) if step.mask[axis] else AxisTask(TaskKind.SPECIFIC)
                probe.set_axis_task(axis+3,task)
            q,diag=probe.solve(data,TargetPose(position,after),np.r_[np.ones(3,dtype=bool),~step.mask],
                               step.tolerance_frame,rotation_release_step=step)
            rotation=probe.kinematics.evaluate(q).rotation
            e=step.stage_relative_coordinates(rotation)
            actual=rotation_distance(rotation,previous)
            row['modes'][mode]=dict(feasible=diag.feasible,status=diag.status,
                actual_fk_step_deg=float(np.degrees(actual)),
                latest_violation_deg=float(np.degrees(max(0.,np.max(abs(e)-upper)))),
                effective_upper_deg=np.degrees(step.effective_upper_limits).tolist(),
                q=q.tolist(),command_coordinates_deg=np.degrees(e).tolist(),
                preprocessing=None if step.so3_result is None else step.so3_result.as_dict())
        rows.append(row)
    result=dict(physics_steps=0,minimum_nominal_closing_angle_deg=minimum_angle,initial_q=q0.tolist(),examples=rows)
    write_json(root/'same_state_ik.json',result)
    return result


def fast_profile_comparison(root, samples=80):
    """Compare bounded search settings on identical deterministic inputs."""
    rng=np.random.default_rng(20261025)
    cases=[]
    for dimension in (2,3):
        mask=np.arange(3)<dimension
        for index in range(samples):
            old=np.radians(rng.uniform(-30.,30.,3))*mask
            upper=np.radians(rng.uniform(0.,10.,3))*mask
            lower=-np.radians(rng.uniform(0.,10.,3))*mask
            if index%4==0:lower=upper=np.zeros(3)
            cases.append((dimension,mask,old,lower,upper))
    rows=[]
    profiles={'default':SO3PreprocessorSettings(),
              'bounded_fast':SO3PreprocessorSettings(max_iterations=6,certificate_nodes=32)}
    for name,settings in profiles.items():
        for index,(dimension,mask,old,lower,upper) in enumerate(cases):
            previous=Rotation.from_euler('xyz',old).as_matrix()
            result=preprocess_so3_box(previous,np.eye(3),np.eye(3),old,lower,upper,mask,settings)
            rows.append(dict(profile=name,dimension=dimension,sample=index,
                             elapsed_ms=result.elapsed_ms,expansion=result.expansion_rad,
                             expansion_squared_rad2=result.expansion_squared_rad2,
                             status=result.status,usable=result.usable))
    write_json(root/'fast_profile_comparison_final.json',dict(seed=20261025,samples_per_dimension=samples,
        settings={name:asdict(value) for name,value in profiles.items()},rows=rows))
    return rows


def proportional_comparison(root, samples=512):
    """A conservative coefficient on a fixed posture ray and a delayed-box case.

    This diagnostic assumes the previous rotation itself has strict coordinates
    zero in the current frame and lies in the semantic chart. A general Q need
    not satisfy those assumptions. It does not replace the production search.
    """
    budget=SO3PreprocessorSettings().maximum_step_rad
    c=np.radians((-5.,18.,-10.));upper=np.radians((28.,23.,2.))
    previous=Rotation.from_euler('xyz',c).as_matrix();p=np.clip(c,-upper,upper)
    alternative=np.radians((-2.5,18.,-2.))
    angle=lambda e:float(np.degrees(rotation_distance(Rotation.from_euler('xyz',e).as_matrix(),previous)))
    result=preprocess_so3_box(previous,np.eye(3),np.eye(3),c,-upper,upper,(True,True,True))
    assert result.latest_compatible and result.expansion_rad==0.
    counterexample=dict(previous_coordinates_deg=np.degrees(c).tolist(),latest_upper_deg=np.degrees(upper).tolist(),
        clamped_coordinates_deg=np.degrees(p).tolist(),clamped_angle_deg=angle(p),
        compatible_coordinates_deg=np.degrees(alternative).tolist(),compatible_angle_deg=angle(alternative),
        fixed_ray_extra_z_deg=8.-float(np.degrees(budget)))
    rng=np.random.default_rng(20261026);rows=[]
    for index in range(samples):
        mask=np.array(tuple(itertools.product((False,True),repeat=3))[index%8])
        old=np.radians(rng.uniform(-30.,30.,3))*mask
        upper=np.radians(rng.uniform(0.,30.,3))*mask;lower=-upper
        if index%3==0:lower=upper=np.zeros(3)
        endpoint=np.clip(old,lower,upper);delta=endpoint-old
        pitch_bound=max(abs(old[1]),abs(endpoint[1]))
        s=np.sin(pitch_bound)
        length_bound=np.sqrt((1.+s)*(delta[0]**2+delta[2]**2)+delta[1]**2)
        gamma=min(1.,budget/max(length_bound,1.e-300))
        candidate=old+gamma*delta
        previous=Rotation.from_euler('xyz',old).as_matrix()
        actual=rotation_distance(Rotation.from_euler('xyz',candidate).as_matrix(),previous)
        endpoint_angle=rotation_distance(Rotation.from_euler('xyz',endpoint).as_matrix(),previous)
        assert actual<=budget+1.e-12
        rows.append(dict(dimension=int(sum(mask)),gamma=gamma,actual_angle_deg=float(np.degrees(actual)),
            endpoint_angle_deg=float(np.degrees(endpoint_angle)),
            delayed_despite_endpoint_compatible=bool(gamma<1.-1.e-10 and endpoint_angle<=budget)))
    report=dict(seed=20261026,counterexample=counterexample,rows=rows,
        budget_violations=int(sum(row['actual_angle_deg']>np.degrees(budget)+1.e-8 for row in rows)),
        unnecessary_delays=sum(row['delayed_despite_endpoint_compatible'] for row in rows))
    write_json(root/'proportional_comparison.json',report)
    return report


def audit_closed_loop(root):
    """Rebuild all robot command rotations from saved q using MuJoCo FK."""
    model=load_scene_model(SceneManager.EMPTY_SCENE,'panda')
    handles=find_handles(model);scratch=mujoco.MjData(model);set_home(model,scratch,handles)
    initial=ee_pose(scratch,handles)[1].copy()
    reports=[]
    for path in sorted(root.glob('**/summary.json')):
        summary=json.loads(path.read_text())
        trace=path.with_name('trace.json' if summary['kind']=='tasks' else 'rollout.json')
        saved=json.loads(trace.read_text());frames=saved['rollout']
        # reset() initializes the first accepted joint_command from the settled
        # data.qpos; this saved initial q is its authoritative command seed.
        # All later reference rotations come exclusively from published q.
        scratch.qpos[handles.qpos_ids]=frames[0]['joint_state']['position_rad']
        mujoco.mj_kinematics(model,scratch)
        previous=ee_pose(scratch,handles)[1].copy()
        previous_stage=None;previous_bounds=None;pending=None;events=[]
        max_fk_error=max_replay_error=0.;over=0;zero_expansion=0;expansion=[];squared_expansion=[];satisfied=0;accepted=0
        largest_action=largest_action_norm=0.;action_violations=nominal_over=0
        wall=[];prep=[];core=[];pose_angles=[];nominal_rotations=[];closing_angles=[]
        for f in frames:
            q=np.array(f['optimizer']['joint_target_rad'])
            scratch.qpos[handles.qpos_ids]=q;mujoco.mj_kinematics(model,scratch)
            fk=ee_pose(scratch,handles)[1].copy()
            logged=rotation_matrix(np.array(f['controller_target_pose']['rotation_vector_base_rad']))
            max_fk_error=max(max_fk_error,rotation_distance(fk,logged))
            if f.get('control_chain_wall_ms') is not None:wall.append(f['control_chain_wall_ms'])
            if f['optimizer']['control_wall_ms'] is not None:core.append(f['optimizer']['control_wall_ms'])
            a=np.array(f['action'][3:6]);largest_action=max(largest_action,float(np.degrees(max(abs(a)))))
            largest_action_norm=max(largest_action_norm,float(np.degrees(np.linalg.norm(a))))
            action_violations+=int(np.max(abs(a))>np.radians(4.5)+1.e-9)
            nominal=rotation_matrix(np.array(f['vla_nominal_target_pose']['rotation_vector_base_rad']))
            nominal_rotations.append(nominal)
            closing_angles.append(float(np.degrees(np.arccos(np.clip(abs(nominal[2,1]),0.,1.)))))
            stable=f['phase'] in ('pregrasp','postgrasp')
            stage=(f['subtask_index'],f['phase'])
            if stage!=previous_stage:
                if pending:events.append(dict(**pending,recovered=False,reason='stage_ended'))
                pending=None;previous_bounds=None
            if stable:
                t=f['tolerance'];c=t['coordinate_governor'];s=t.get('so3_preprocessor')
                frame=np.array(t['tolerance_frame_rotation_matrix']);ref=np.array(c['reference_rotation_matrix'])
                e=rotation_tolerance_coordinates(fk,ref,frame)
                raw=np.array(t['rotation_tolerance_rad_raw']).reshape(3,2)
                lo,hi=-raw[:,0],raw[:,1]
                ranged=np.array(t['ranged_axes'],dtype=bool)
                eff_lo=np.where(ranged,c['effective_lower_limits_rad'],0.)
                eff_hi=np.where(ranged,c['effective_upper_limits_rad'],0.)
                extra=float(np.sum(np.maximum(lo-eff_lo,0.)+np.maximum(eff_hi-hi,0.)))
                expansion.append(float(np.degrees(extra)));zero_expansion+=int(extra<1.e-9)
                squared_expansion.append(float(np.sum(np.degrees(np.maximum(lo-eff_lo,0.))**2+
                                                        np.degrees(np.maximum(eff_hi-hi,0.))**2)))
                pub=f['optimizer']['publishable']
                if pub:
                    accepted+=1
                    theta=rotation_distance(fk,previous);pose_angles.append(float(np.degrees(theta)))
                    over+=int(theta>BUDGET+SO3PreprocessorSettings().publication_tolerance_rad)
                    violation=max(0.,np.max(lo-e),np.max(e-hi))
                    satisfied+=int(violation<np.radians(.01))
                else:
                    assert rotation_distance(fk,previous)<1.e-7, (path,f['index'],'rejected command changed')
                if s:
                    assert rotation_distance(previous,np.array(s['previous_accepted_rotation']))<1.e-7, (
                        path,f['index'],rotation_distance(previous,np.array(s['previous_accepted_rotation'])))
                    prep.append(s['elapsed_ms'])
                    nominal_over+=int(s['nominal_reference_step_rad']>BUDGET+1.e-8)
                    mask=np.array(s['semantic_eligible_axes'],dtype=bool)
                    replay=preprocess_so3_box(previous,ref,frame,np.array(c['carried_coordinates_rad']),
                                              lo,hi,mask,settings_for(summary['mode']))
                    assert replay.usable == (s['witness'] is not None)
                    max_replay_error=max(max_replay_error,float(np.max(abs(replay.lower-np.array(c['effective_lower_limits_rad'])))),
                                         float(np.max(abs(replay.upper-np.array(c['effective_upper_limits_rad'])))))
                    if s['witness'] is not None:
                        w=np.array(s['witness']);candidate=rotation_from_tolerance_coordinates(ref,frame,w)
                        assert rotation_distance(candidate,previous)<=BUDGET+1.e-8
                        np.testing.assert_array_equal(w[~mask],0.)
                        np.testing.assert_allclose(eff_lo,np.where(mask,np.minimum(lo,w),0.),atol=1.e-9)
                        np.testing.assert_allclose(eff_hi,np.where(mask,np.maximum(hi,w),0.),atol=1.e-9)
                    if summary['mode'].endswith('reject') and pub:
                        assert theta<=BUDGET+SO3PreprocessorSettings().publication_tolerance_rad
                bounds=np.r_[lo,hi]
                if pending and not np.allclose(bounds,pending['bounds'],atol=1.e-12):
                    events.append(dict(**pending,recovered=False,reason='prediction_changed'));pending=None
                contraction=(previous_bounds is None or np.any(lo>previous_bounds[:3]+1.e-10)
                             or np.any(hi<previous_bounds[3:]-1.e-10))
                carry=np.array(c['carried_coordinates_rad'])
                if pending is None and contraction and max(0.,np.max(lo-carry),np.max(carry-hi))>np.radians(.01):
                    pending=dict(start=f['index'],bounds=bounds.tolist())
                if pending and pub and max(0.,np.max(lo-e),np.max(e-hi))<=np.radians(.01):
                    events.append(dict(**pending,recovered=True,frames=f['index']-pending['start']+1));pending=None
                previous_bounds=bounds
            previous,previous_stage=fk,stage
        if pending:events.append(dict(**pending,recovered=False,reason='episode_ended'))
        assert max_fk_error<1.e-7,(path,max_fk_error)
        assert max_replay_error<1.e-8,(path,max_replay_error)
        report=dict(summary)
        report.update(independent_fk_max_error_rad=max_fk_error,independent_accepted_frames=accepted,
            independent_published_over_budget=over,independent_fk_angle_deg=distribution(pose_angles),
            zero_boundary_expansion_frames=zero_expansion,effective_expansion_deg=distribution(expansion),
            effective_expansion_squared_deg2=distribution(squared_expansion),
            effective_expansion_squared_deg2_sum=sum(squared_expansion),
            latest_satisfied_accepted_frames=satisfied,recovery_events=events,
            raw_rotation_vector_component_max_deg=largest_action,raw_rotation_vector_norm_max_deg=largest_action_norm,
            action_component_assumption_violations=action_violations,nominal_reference_over_budget_frames=nominal_over,
            wall_ms_samples=wall,core_ms_samples=core,preprocessing_ms_samples=prep,
            preprocessing_replay_max_boundary_error_rad=max_replay_error,
            minimum_nominal_closing_vertical_angle_deg=min(closing_angles),
            maximum_nominal_rotation_from_first_deg=max(float(np.degrees(rotation_distance(r,nominal_rotations[0])))
                                                        for r in nominal_rotations),
            trace=str(trace))
        reports.append(report)
    write_json(root/'independent_audit.json',dict(episodes=reports))
    return reports


def summarize_audit(root):
    """Aggregate independently audited frames; keep aborted episodes visible."""
    records=json.loads((root/'independent_audit.json').read_text())['episodes']
    groups=[]
    for kind in ('empty','tasks'):
        for mode in MODES:
            selected=[r for r in records if r['kind']==kind and r['mode']==mode]
            if not selected:continue
            row=dict(kind=kind,mode=mode,episodes=len(selected),
                finished=sum(r['finished'] for r in selected),
                task_success=None if kind=='empty' else sum(r['task_success'] for r in selected))
            for key in ('frames','stable_frames','rejected_frames','independent_accepted_frames',
                        'independent_published_over_budget','candidate_over_budget',
                        'zero_boundary_expansion_frames','latest_zero_expansion_frames',
                        'latest_satisfied_accepted_frames','unresolved_or_empty_frames','mask_changes',
                        'action_component_assumption_violations','nominal_reference_over_budget_frames'):
                row[key]=sum(r[key] for r in selected)
            row['acceptance_rate']=row['independent_accepted_frames']/row['stable_frames']
            row['maximum_accepted_fk_step_deg']=max(r['independent_fk_angle_deg']['maximum'] for r in selected)
            for key in ('wall_ms_samples','core_ms_samples','preprocessing_ms_samples'):
                samples=[v for r in selected for v in r[key]]
                row[key.replace('_samples','')]=distribution(samples)
                if key=='wall_ms_samples':row['wall_over_100ms_frames']=sum(v>100. for v in samples)
            row['maximum_effective_expansion_sum_deg']=max(r['effective_expansion_deg']['maximum'] for r in selected)
            row['effective_expansion_squared_deg2_sum']=sum(r.get('effective_expansion_squared_deg2_sum',0.) for r in selected)
            events=[e for r in selected for e in r['recovery_events']]
            row['recovered_events']=sum(e['recovered'] for e in events)
            row['censored_recovery_events']=sum(not e['recovered'] for e in events)
            row['recovery_frames']=distribution([e['frames'] for e in events if e['recovered']])
            groups.append(row)
    geometry=json.loads((root/'geometry_performance.json').read_text())
    timing=[]
    for d in range(4):
        samples=[x for row in geometry['timings'] if row['dimension']==d for x in row['elapsed_ms_samples']]
        timing.append(dict(dimension=d,samples=len(samples),**distribution(samples)))
    gaps=[r['returned_expansion_deg']-r['dense_best_deg'] for r in geometry['dense_oracle']
          if r['returned_expansion_deg'] is not None and r['dense_best_deg'] is not None]
    fast=json.loads((root/'fast_profile_comparison_final.json').read_text())['rows']
    fast_groups=[]
    for profile in ('default','bounded_fast'):
        for d in (2,3):
            selected=[r for r in fast if r['profile']==profile and r['dimension']==d]
            fast_groups.append(dict(profile=profile,dimension=d,samples=len(selected),
                unusable=sum(not r['usable'] for r in selected),
                **distribution([r['elapsed_ms'] for r in selected])))
    report=dict(episodes=len(records),groups=groups,geometry_timing_ms=timing,
        dense_oracle_comparisons=len(gaps),maximum_expansion_minus_dense_deg=max(gaps),
        fast_profiles=fast_groups,
        squared_dense_oracle_comparisons=sum(r.get('returned_expansion_squared_deg2') is not None and
            r.get('dense_best_squared_deg2') is not None for r in geometry['dense_oracle']),
        maximum_squared_expansion_minus_dense_deg2=max(
            r['returned_expansion_squared_deg2']-r['dense_best_squared_deg2']
            for r in geometry['dense_oracle'] if r.get('returned_expansion_squared_deg2') is not None
            and r.get('dense_best_squared_deg2') is not None),
        maximum_independent_fk_error_rad=max(r['independent_fk_max_error_rad'] for r in records),
        maximum_boundary_replay_error_rad=max(r['preprocessing_replay_max_boundary_error_rad'] for r in records),
        failures=[{k:r[k] for k in ('kind','name','pattern','mode','seed','finished','task_success','termination')}
                  for r in records if not r['finished'] or r['task_success'] is False],
        task_postures=[dict(task_id=n,minimum_closing_angle_deg=min(r['minimum_nominal_closing_vertical_angle_deg'] for r in records if r['name']==n),
            maximum_orientation_excursion_deg=max(r['maximum_nominal_rotation_from_first_deg'] for r in records if r['name']==n)) for n in TASKS])
    write_json(root/'aggregate.json',report)
    flat=[{k:v for k,v in row.items() if not isinstance(v,dict)} for row in groups]
    with (root/'summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('analysis_results/so3_least_squares_20261025'))
    parser.add_argument('--group',choices=('all','empty','tasks','geometry','ik','audit','fast','summary','proportional'),default='all')
    parser.add_argument('--mode',choices=MODES,action='append')
    parser.add_argument('--task-id',action='append')
    parser.add_argument('--scenario',action='append')
    parser.add_argument('--pattern',choices=('collapse','square','noise'),action='append')
    parser.add_argument('--seeds',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.group=='geometry':geometry_and_performance(args.output_dir);return
    if args.group=='ik':same_state_ik(args.output_dir);return
    if args.group=='audit':audit_closed_loop(args.output_dir);return
    if args.group=='fast':fast_profile_comparison(args.output_dir);return
    if args.group=='summary':summarize_audit(args.output_dir);return
    if args.group=='proportional':proportional_comparison(args.output_dir);return
    modes=args.mode or MODES;work=[]
    if args.group in ('all','empty'):
        work += [('empty',n,'stress',m,0) for n in (args.scenario or scenarios()) for m in modes]
    if args.group in ('all','tasks'):
        work += [('tasks',n,p,m,s) for n in (args.task_id or TASKS)
                 for p in (args.pattern or ('collapse','square','noise')) for m in modes for s in range(args.seeds)]
    write_json(args.output_dir/'configuration.json',dict(settings=asdict(SO3PreprocessorSettings()),
        mode_settings={mode:None if settings_for(mode) is None else asdict(settings_for(mode)) for mode in modes},
        seeds=args.seeds,coordinate_budget_deg=4.5,so3_budget_deg=float(np.degrees(BUDGET)),
        objective=dict(delta_q_squared=1.,ema_release=10.,conditioning=0.),workers=args.workers))
    records=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(run_case,item,str(args.output_dir)):item for item in work}
        for i,future in enumerate(as_completed(futures),1):
            try:
                record=future.result();records.append(record)
                print(f"[{i}/{len(work)}] {futures[future]} rejected={record['rejected_frames']} "
                      f"over={record['published_over_budget']} unknown={record['unresolved_or_empty_frames']} "
                      f"finished={record['finished']} success={record['task_success']}",flush=True)
            except Exception as error:
                errors.append(dict(case=futures[future],error=f'{type(error).__name__}: {error}'));print(errors[-1],flush=True)
            write_json(args.output_dir/'results.json',dict(episodes=records,errors=errors))


if __name__=='__main__':main()
