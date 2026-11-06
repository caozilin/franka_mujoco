"""Read-only observers on exact standard-collector replays of failed seeds.

No controller, trajectory, model or evaluator overrides. Recordings go to a
separate diagnostic directory, never into the training dataset.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['TASKTOL_NOMINAL_CANDIDATE_WORKERS'] = '1'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import mujoco
import numpy as np

import collect_franka_nominal as collection
import extend_franka_nominal_dsp16 as extension
from tasktol.data import collector
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.robot import ee_pose
from tasktol.tasks.evaluation.wipe_whiteboard import WipeWhiteboardEvaluator
from tasktol.tasks.planning.presets import PresetTaskExecutor

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'analysis_results/whiteboard95_pot_departure_diagnosis_20261026'


def footprint_overflow(local, half_xy):
    """Positive means outside the evaluator's cloth footprint plus ink radius."""
    return np.max(np.abs(local[:,:2])-np.asarray(half_xy)-.0018, axis=1)


class Trace:
    def __init__(self):
        self.phase = ''
        self.subtask = 0
        self.target = None
        self.rotation = None
        self.evaluator = None
        self.rows = []
        self.first_pot_contacts = {}
        self.contact_steps = {}
        self.physics_steps = 0
        self.min_overflow = np.full(183, np.inf)
        self.min_unshifted_overflow = np.full(183, np.inf)
        self.coverage_best = [None]*183
        self.wipe_states = []
        self.model = self.data = None
        self.placement_xy = np.zeros(3)

    def observe(self, backend):
        model, data = backend.model, backend.data
        self.model, self.data = model, data
        self.physics_steps += 1
        if isinstance(self.evaluator, WipeWhiteboardEvaluator):
            self.whiteboard(backend)
            return
        evaluator = self.evaluator
        if evaluator is None or not hasattr(evaluator, 'open_lid'):
            return
        robot = evaluator.open_lid.safety.robot_bodies
        pot = model.body('teleop_pot').id
        phase_key = f'{self.subtask}/{self.phase}'
        found = []
        for index, c in enumerate(data.contact):
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if c.dist > 0 or not ((b1 == pot and b2 in robot) or (b2 == pot and b1 in robot)):
                continue
            values = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, values)
            found.append(dict(geoms=[model.geom(g1).name, model.geom(g2).name],
                distance_mm=float(c.dist*1000), normal_force_n=float(values[0]),
                position=c.pos.tolist()))
        if found:
            self.contact_steps[phase_key] = self.contact_steps.get(phase_key, 0)+1
            if phase_key not in self.first_pot_contacts:
                self.first_pot_contacts[phase_key] = dict(time_s=float(data.time),
                    ee_position=ee_pose(data, backend.handles)[0].tolist(),
                    target_position=self.target.tolist(), contacts=found)

    def whiteboard(self, backend):
        model, data, evaluator = backend.model, backend.data, self.evaluator
        # 200 Hz geometry diagnostics; the unchanged evaluator remains at the
        # full physics rate. Ink IDs that remain at the end are preserved.
        if self.physics_steps % 5 or self.phase != 'Wipe whiteboard':
            return
        touching = set()
        for contact in data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if evaluator.board_geom in pair:
                touching.update(pair.intersection(evaluator.cloth_geoms))
        marks = data.geom_xpos[list(evaluator.marks)]
        ee, rotation = ee_pose(data, backend.handles)
        body = evaluator.eraser_body
        local_eraser = rotation.T@(data.xpos[body]-ee)
        self.wipe_states.append(dict(time_s=float(data.time), eraser=data.xpos[body].tolist(),
            ee=ee.tolist(), target=self.target.tolist(), remaining=len(evaluator.remaining),
            touching=[model.geom(g).name for g in touching],
            eraser_relative_to_ee=local_eraser.tolist(),
            eraser_up_z=float(data.xmat[body].reshape(3,3)[2,2]),
            ee_tracking_error_mm=float(1000*np.linalg.norm(ee-self.target))))
        for cloth in touching:
            r = data.geom_xmat[cloth].reshape(3,3)
            if r[2,2] < .8:
                continue
            local = (marks-data.geom_xpos[cloth])@r
            overflow = footprint_overflow(local, model.geom_size[cloth,:2])
            shifted_local = (marks-(data.geom_xpos[cloth]-self.placement_xy))@r
            shifted_overflow = footprint_overflow(shifted_local, model.geom_size[cloth,:2])
            improves = np.flatnonzero(overflow < self.min_overflow)
            for i in improves:
                self.coverage_best[i] = dict(time_s=float(data.time), cloth=model.geom(cloth).name,
                    local_xy_mm=(1000*local[i,:2]).tolist(),
                    half_xy_mm=(1000*model.geom_size[cloth,:2]).tolist(),
                    overflow_mm=float(1000*overflow[i]))
            self.min_overflow = np.minimum(self.min_overflow, overflow)
            self.min_unshifted_overflow = np.minimum(self.min_unshifted_overflow, shifted_overflow)

    def control_row(self, backend):
        if self.target is None:
            return
        ee, rotation = ee_pose(backend.data, backend.handles)
        row = dict(time_s=float(backend.data.time), phase=self.phase, subtask=self.subtask,
            ee=ee.tolist(), target=self.target.tolist(),
            tracking_error_mm=float(1000*np.linalg.norm(ee-self.target)))
        if not isinstance(self.evaluator, WipeWhiteboardEvaluator):
            model, data = backend.model, backend.data
            pot = model.body('teleop_pot').id
            row.update(pot=data.xpos[pot].tolist(), lid=data.body('teleop_pot_lid').xpos.tolist(),
                pear=data.body('fruit_task_pear').xpos.tolist())
        self.rows.append(row)

    def summary(self):
        if isinstance(self.evaluator, WipeWhiteboardEvaluator):
            evaluator = self.evaluator
            remaining = [i for i, g in enumerate(evaluator.marks) if g in evaluator.remaining]
            return dict(remaining=[dict(name=self.model.geom(evaluator.marks[i]).name,
                world=self.data.geom_xpos[evaluator.marks[i]].tolist(),
                best_coverage=self.coverage_best[i],
                min_overflow_without_xy_offset_mm=float(1000*self.min_unshifted_overflow[i])) for i in remaining],
                placement_xy_mm=(1000*self.placement_xy).tolist(),
                wiping_samples=len(self.wipe_states),
                contact_fraction=sum(bool(r['touching']) for r in self.wipe_states)/max(1,len(self.wipe_states)),
                maximum_ee_tracking_error_mm=max((r['ee_tracking_error_mm'] for r in self.wipe_states),default=0.))
        phases = []
        for row in self.rows:
            key=(row['subtask'],row['phase'])
            if not phases or key!=(phases[-1]['subtask'],phases[-1]['phase']):
                phases.append(row)
        return dict(first_pot_contacts=self.first_pot_contacts, contact_physics_steps=self.contact_steps,
            phase_starts=phases, worst_pear_approach_error_mm=max((r['tracking_error_mm'] for r in self.rows
                if r['subtask']==1 and r['phase'] in ('Move above pear','Descend to pear')),default=0.))


def diagnose(task_id, seed, output):
    job=next(j for j in collection.collection_jobs(collection.DEFAULT_OUTPUT,100) if j.task.task_id==task_id)
    failures=json.loads((job.output_dir/'failed_episodes/manifest.json').read_text())['failures']
    record=next(r for r in failures if r['seed']==seed)
    original=json.loads((job.output_dir/record['path']/'trajectory.json').read_text())
    destination=output/task_id/f'seed_{seed}'
    if (destination/'report.json').exists():
        return json.loads((destination/'report.json').read_text())
    destination.mkdir(parents=True,exist_ok=True)
    trace=Trace()
    sample=original['episode']['domain_randomization']['semantic_goal_perturbations']
    trace.placement_xy[:2]=[sample.get(f'subtask/0/placement/{axis}',0.) for axis in ('x','y')]
    action=PresetTaskExecutor.trajectory_action
    make_evaluator=collector.create_task_evaluator
    interval=PresetSimulationBackend.run_control_interval

    def take_action(executor):
        index=executor.index
        result=action(executor)
        if result is not None:
            frame=executor.frames[index]
            trace.phase=result.phase
            trace.subtask=executor.subtask_index
            trace.target=frame.position.copy()
            trace.rotation=frame.rotation.copy()
        return result

    def create_evaluator(*args,**kwargs):
        trace.evaluator=make_evaluator(*args,**kwargs)
        return trace.evaluator

    def observe_interval(backend,**kwargs):
        previous=kwargs.get('physics_observer')
        def observe(step):
            trace.observe(backend)
            if previous:
                previous(step)
        result=interval(backend,**{**kwargs,'physics_observer':observe})
        trace.control_row(backend)
        return result

    config=replace(extension.config_for(job,1,10000),output_dir=destination/'recording',batch_size=1)
    started=time.monotonic()
    with patch.object(PresetTaskExecutor,'trajectory_action',take_action), \
         patch.object(collector,'create_task_evaluator',create_evaluator), \
         patch.object(PresetSimulationBackend,'run_control_interval',observe_interval):
        episode=collector._collect_episode(config,record['episode_index'],seed,
            record['instruction_index'],record['instruction'])
    replay=json.loads((config.output_dir/episode['path']/'trajectory.json').read_text())
    old, new=original['trajectory'],replay['trajectory']
    same_count=len(old)==len(new)
    max_position_difference=max((np.linalg.norm(np.array(a['ee_state']['position_m'])-
        np.array(b['ee_state']['position_m'])) for a,b in zip(old,new)),default=0.) if same_count else None
    result=dict(task=task_id,seed=seed,seconds=time.monotonic()-started,
        original_result=original['episode']['result'],replayed_result=replay['episode']['result'],
        same_frame_count=same_count, max_replayed_position_difference_m=max_position_difference,
        same_randomization=original['episode']['domain_randomization']==replay['episode']['domain_randomization'],
        summary=trace.summary())
    collector._atomic_write_json(destination/'trace.json',dict(control=trace.rows,wipe=trace.wipe_states))
    collector._atomic_write_json(destination/'report.json',result)
    return result


def summarize_reports(output):
    results=[]
    for path in sorted(output.glob('*/seed_*/report.json')):
        r=json.loads(path.read_text())
        contacts=r['summary'].get('first_pot_contacts',{})
        first=next((dict(phase=phase,**row) for phase,row in contacts.items() if phase.startswith('1/')),None)
        results.append(dict(task=r['task'],seed=r['seed'],
            exact_replay=(r['same_frame_count'] and r['same_randomization']
                          and r['max_replayed_position_difference_m']==0.),
            original_result=r['original_result'], first_pear_departure_contact=first,
            maximum_pear_approach_tracking_error_mm=r['summary'].get('worst_pear_approach_error_mm')))
    white=output/'wipe_whiteboard/seed_95/trace.json'
    geometry=None
    if white.exists():
        job=next(j for j in collection.collection_jobs(collection.DEFAULT_OUTPUT,100)
                 if j.task.task_id=='wipe_whiteboard')
        rows=json.loads((job.output_dir/'failed_episodes/manifest.json').read_text())['failures']
        record=next(r for r in rows if r['seed']==95)
        document=json.loads((job.output_dir/record['path']/'trajectory.json').read_text())
        spec=extension.annotation.base_spec(dict(task='wipe_whiteboard',seed=95),document)
        prepared=extension.annotation.prepare_dataset_nominal_trial(spec,tuple(document['trajectory']))
        m,data=prepared.model,prepared.data
        v=m.geom('wipe_mark_1_60').pos[:2]-m.geom('wipe_mark_1_00').pos[:2]
        angle=math.atan2(-v[0],v[1])
        across=data.body('wipe_board').xmat.reshape(3,3)@np.array([math.cos(angle),math.sin(angle),0.])
        marks=np.array([data.geom(f'wipe_mark_{r}_{i:02d}').xpos for r in range(3) for i in range(61)])
        coord=marks@across
        width=float(np.ptp(coord)); mid=float(.5*(min(coord)+max(coord)))
        rows=json.loads(white.read_text())['wipe']
        eraser=np.array([r['eraser'] for r in rows]);target=np.array([r['target'] for r in rows])
        geometry=dict(ink_width_mm=width*1000, cloth_width_mm=100.,
            ideal_each_side_margin_mm=(.100-width)*500,
            commanded_cross_track_offset_mm=float(np.mean(target@across-mid)*1000),
            eraser_vs_target_cross_track_offset_mm=float(np.mean((eraser-target)@across)*1000),
            actual_eraser_cross_track_offset_mm=float(np.mean(eraser@across-mid)*1000))
    result=dict(replays=results,whiteboard_geometry=geometry,
        production_changes=False, original_dataset_modified=False,
        backend='unchanged standard collector + PresetSimulationBackend; read-only observers')
    collector._atomic_write_json(output/'diagnosis_summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--case',action='append',choices=('whiteboard95','pot75','pot81','pot84','pot91'))
    args=parser.parse_args()
    for case in args.case or ['whiteboard95','pot75','pot81','pot84','pot91']:
        task='wipe_whiteboard' if case.startswith('whiteboard') else 'round_handle_pot_pear_sequence'
        seed=int(case.removeprefix('whiteboard').removeprefix('pot'))
        print('REPLAY',case,flush=True)
        result=diagnose(task,seed,args.output)
        print(json.dumps(dict(task=task,seed=seed,seconds=result['seconds'],
            same_frame_count=result['same_frame_count'],
            max_replayed_position_difference_m=result['max_replayed_position_difference_m'],
            same_randomization=result['same_randomization']),ensure_ascii=False),flush=True)
    print(json.dumps(summarize_reports(args.output),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
