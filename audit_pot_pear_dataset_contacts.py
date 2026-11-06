"""Reproduce archived pear-pot episodes through the standard collector.

The pre-fix departure policy/cache identity is restored only inside the audit
process. A verdict requires exact equality with the archived retained frames.
No dataset files, controller, evaluator, physics loop or success rules change.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['TASKTOL_NOMINAL_CANDIDATE_WORKERS'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import mujoco
import numpy as np

import collect_franka_nominal as collection
import extend_franka_nominal_dsp16 as extension
from diagnose_whiteboard_pot_failures import Trace
from tasktol.data import collector
from tasktol.simulation import nominal_plan_table
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.tasks.planning.pot_fruit_sequence import RoundHandlePotPearSequence
from tasktol.tasks.planning.presets import PresetTaskExecutor

ROOT = Path(__file__).resolve().parent
TASK = 'round_handle_pot_pear_sequence'
OUTPUT = ROOT/'analysis_results/pot_pear_dataset_contact_audit_20261026'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare_trajectory(original, replay):
    """Exact dynamic/reference states, not just final success or endpoints."""
    keys = ('joint_state', 'ee_state', 'gripper_state', 'action', 'phase',
            'subtask_index', 'nominal_target_pose', 'index', 'time_s', 'video_frame_index')
    old, new = original['trajectory'], replay['trajectory']
    differences = [i for i, (a, b) in enumerate(zip(old, new))
                   if any(a.get(key) != b.get(key) for key in keys)]
    same_dr = original['episode']['domain_randomization'] == replay['episode']['domain_randomization']
    same_result = original['episode']['result'] == replay['episode']['result']
    return dict(exact=(len(old) == len(new) and not differences and same_dr and same_result),
        original_frames=len(old), replayed_frames=len(new), same_randomization=same_dr,
        same_result=same_result, differing_frames=differences[:10],
        differing_frame_count=len(differences), compared_fields=list(keys))


class ContactTrace(Trace):
    def __init__(self):
        super().__init__()
        self.events = {}
        self.robot_bodies = None
        self.pot_bodies = None

    def observe(self, backend):
        model, data = backend.model, backend.data
        self.physics_steps += 1
        if self.evaluator is None:
            return
        if self.robot_bodies is None:
            self.robot_bodies = self.evaluator.open_lid.safety.robot_bodies
            pot = int(model.body('teleop_pot').id)
            self.pot_bodies = {pot}
            for body in range(pot + 1, model.nbody):
                if int(model.body_parentid[body]) in self.pot_bodies:
                    self.pot_bodies.add(body)
        key = f'{self.subtask}/{self.phase}'
        found = False
        for index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            ba, bb = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
            if contact.dist > 0 or not (
                (ba in self.robot_bodies and bb in self.pot_bodies)
                or (bb in self.robot_bodies and ba in self.pot_bodies)
            ):
                continue
            found = True
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            row = self.events.setdefault(key, dict(first_time_s=float(data.time),
                last_time_s=float(data.time), physics_steps=0, maximum_penetration_mm=0.,
                peak_normal_force_n=0., geom_pairs=[]))
            row['last_time_s'] = float(data.time)
            row['maximum_penetration_mm'] = max(row['maximum_penetration_mm'], -1000*float(contact.dist))
            row['peak_normal_force_n'] = max(row['peak_normal_force_n'], float(force[0]))
            pair = sorted((model.geom(a).name, model.geom(b).name))
            if pair not in row['geom_pairs']:
                row['geom_pairs'].append(pair)
        if found:
            self.events[key]['physics_steps'] += 1


def audit_episode(payload):
    record, output, *options = payload
    fixed = bool(options and options[0] == 'fixed')
    job = next(j for j in collection.collection_jobs(collection.DEFAULT_OUTPUT, 100)
               if j.task.task_id == TASK)
    source = job.output_dir/record['path']
    destination = Path(output)/f"seed_{record['seed']}"
    report_path = destination/'report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if any(sha(source/name) != digest for name, digest in report['source_sha256'].items()):
            raise ValueError(f'Source changed for seed {record["seed"]}')
        return report
    destination.mkdir(parents=True, exist_ok=True)
    originals = {p.name: sha(p) for p in source.iterdir() if p.is_file()}
    original = json.loads((source/'trajectory.json').read_text())
    trace = ContactTrace()
    action = PresetTaskExecutor.trajectory_action
    make_evaluator = collector.create_task_evaluator
    interval = PresetSimulationBackend.run_control_interval
    identity = nominal_plan_table.selection_identity
    departure_height = RoundHandlePotPearSequence._pot_departure_height
    next_subtask = PresetTaskExecutor.plan_next_subtask
    height_queries = []
    selected_departures = []

    def historical_departure(planner, *args, **kwargs):
        height = departure_height(planner, *args, **kwargs)
        height_queries.append(height)
        return height if fixed else None

    def observe_plan(executor, *args, **kwargs):
        height_queries.clear()
        result = next_subtask(executor, *args, **kwargs)
        if executor.subtask_index == 1 and height_queries:
            selected_departures.append(height_queries[-1])
        return result

    def historical_identity(**kwargs):
        result = identity(**kwargs)
        result.pop('pear_pot_departure_policy', None)
        return result

    def take_action(executor):
        index = executor.index
        result = action(executor)
        if result is not None:
            trace.phase = result.phase
            trace.subtask = executor.subtask_index
            trace.target = executor.frames[index].position.copy()
        return result

    def create_evaluator(*args, **kwargs):
        trace.evaluator = make_evaluator(*args, **kwargs)
        return trace.evaluator

    def observe_interval(backend, **kwargs):
        previous = kwargs.get('physics_observer')
        def observe(step):
            trace.observe(backend)
            if previous:
                previous(step)
        result = interval(backend, **{**kwargs, 'physics_observer': observe})
        trace.control_row(backend)
        return result

    config = replace(extension.config_for(job, 1, 10000),
        output_dir=destination/'recording', batch_size=1)
    started = time.monotonic()
    with ExitStack() as policy, \
         patch.object(RoundHandlePotPearSequence, '_pot_departure_height', historical_departure), \
         patch.object(PresetTaskExecutor, 'plan_next_subtask', observe_plan), \
         patch.object(PresetTaskExecutor, 'trajectory_action', take_action), \
         patch.object(collector, 'create_task_evaluator', create_evaluator), \
         patch.object(PresetSimulationBackend, 'run_control_interval', observe_interval):
        if not fixed:
            policy.enter_context(patch.object(nominal_plan_table, 'selection_identity', historical_identity))
        episode = collector._collect_episode(config, record.get('replacement_index', record['episode_index']), record['seed'],
            record['instruction_index'], record['instruction'])
    replay = json.loads((config.output_dir/episode['path']/'trajectory.json').read_text())
    comparison = compare_trajectory(original, replay)
    intact = all(sha(source/name) == digest for name, digest in originals.items())
    departure = {k: v for k, v in trace.events.items() if k.startswith('1/')
                 and k.split('/', 1)[1] in ('Move above pear', 'Descend to pear')}
    report = dict(seed=record['seed'], source=str(source), source_sha256=originals,
        policy='fixed' if fixed else 'historical', collected_record=episode,
        recorded_episode=str(config.output_dir/episode['path']),
        source_unchanged=intact, seconds=time.monotonic()-started,
        reproduction=comparison, physics_steps=trace.physics_steps,
        pot_contacts=trace.events, departure_contacts=departure,
        departure_rule_triggered=any(height is not None for height in selected_departures),
        selected_departure_safe_heights_m=selected_departures,
        verdict=(('fixed_qualified' if replay['episode']['result']['success'] and not trace.events
                  else 'fixed_failed_or_pot_contact') if fixed else
                 'unverified_reproduction' if not comparison['exact'] else
                 'resample_recommended' if trace.events else 'no_pot_contact_detected'),
        maximum_pear_approach_tracking_error_mm=trace.summary()['worst_pear_approach_error_mm'],
        original_result=original['episode']['result'], replayed_result=replay['episode']['result'])
    if not intact:
        raise RuntimeError('Dataset hash guard failed')
    collector._atomic_write_json(report_path, report)
    collector._atomic_write_json(destination/'trace.json', trace.rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, action='append')
    parser.add_argument('--include-failed', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    job = next(j for j in collection.collection_jobs(collection.DEFAULT_OUTPUT, 100)
               if j.task.task_id == TASK)
    manifest = job.output_dir/'manifest.json'
    initial_manifest_sha256 = sha(manifest)
    rows = json.loads(manifest.read_text())['episodes']
    if args.include_failed:
        rows += json.loads((job.output_dir/'failed_episodes/manifest.json').read_text())['failures']
    if args.seed:
        rows = [r for r in rows if r['seed'] in args.seed]
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(audit_episode, (row, str(args.output))): row['seed'] for row in rows}
        for future in as_completed(futures):
            report = future.result()
            reports.append(report)
            summary = dict(completed=len(reports), total=len(rows), workers=args.workers,
                dataset_unchanged=(sha(manifest) == initial_manifest_sha256
                                  and all(r['source_unchanged'] for r in reports)),
                exact_reproductions=sum(r['reproduction']['exact'] for r in reports),
                departure_rule_triggered=sorted(r['seed'] for r in reports if r['departure_rule_triggered']),
                resample_recommended=sorted(r['seed'] for r in reports if r['verdict']=='resample_recommended'),
                unverified=sorted(r['seed'] for r in reports if not r['reproduction']['exact']),
                reports=sorted(reports, key=lambda r: r['seed']))
            collector._atomic_write_json(args.output/'summary.json', summary)
            print(f"[{len(reports)}/{len(rows)}] seed={report['seed']} {report['verdict']} "
                  f"exact={report['reproduction']['exact']} phases={list(report['pot_contacts'])}", flush=True)


if __name__ == '__main__':
    main()
