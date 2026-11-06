"""Replay the existing three long-task tolerance cohorts without installing them."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['TASKTOL_NOMINAL_CANDIDATE_WORKERS'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from diagnose_long_task_handoffs import replay_case
from extend_franka_nominal_dsp16 import lock
from tasktol.data.collector import _atomic_write_json
from tasktol.data.tolerance_labels import write_tolerance_labels, load_rotation_tolerance

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'datasets/franka_nominal80_tolerance20'
TASKS = {
    'stack': ('color_block_stack/stack_yellow_red_purple', 2),
    'pot': ('round_handle_pot_pear_sequence/round_handle_pot_pear_sequence', 3),
    'apple_banana': ('banana_apple_to_tray/apple_then_banana_to_tray', 2),
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_plan(output):
    cases = []
    for task, (relative, count) in TASKS.items():
        group = []
        for path in sorted((DATASET / 'panda' / relative).glob('episode_*/trajectory.json')):
            meta = read(path)['episode']
            if not meta.get('tolerance_execution', {}).get('enabled'):
                continue
            group.append(dict(task=task, seed=meta['seed'], semantic_subtasks=count,
                source=str(path.parent),
                input_sha256={name: sha(path.parent / name) for name in
                    ('trajectory.json', 'tolerance_labels.json', 'main_rgb.mp4', 'wrist_rgb.mp4')}))
        if len(group) != 20:
            raise ValueError(f'{task}: expected 20 existing tolerance episodes, got {len(group)}')
        cases.extend(group)
    sources = [ROOT / 'diagnose_long_task_handoffs.py', Path(__file__).resolve(),
               *sorted((ROOT / 'tasktol').rglob('*.py'))]
    plan = dict(dataset=str(DATASET), cases=cases, target=60,
        policy='Replay original caps with fixed runtime; no Bayesian relabeling or dataset installation',
        render_resolution=[640, 480], diagnostic_constraint_tolerance_deg=.001,
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources})
    path = output / 'plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('Source cohort, inputs or code changed; use a new output directory')
    _atomic_write_json(path, plan)
    return plan


def verify_inputs(case):
    for name, digest in case['input_sha256'].items():
        if sha(Path(case['source']) / name) != digest:
            raise ValueError(f'Original input changed: {case["source"]}/{name}')


def run_case(payload):
    case, output = payload
    output = Path(output)
    verify_inputs(case)
    identity = dict(case=case, plan_sha256=sha(output / 'plan.json'))
    receipt = output / 'reports' / f'{case["task"]}_seed_{case["seed"]}.json'
    if receipt.exists():
        saved = read(receipt)
        if saved['identity'] != identity:
            raise ValueError('Incompatible completed case')
        return saved
    started = time.monotonic()
    try:
        root = output / 'recordings'
        partial = root / f'{case["task"]}_seed_{case["seed"]}_'
        summary_path = partial / 'tolerance/summary.json'
        if summary_path.exists():
            summary = read(summary_path)
        else:
            if partial.exists():
                archive = output / 'interrupted' / f'{partial.name}_{time.time_ns()}'
                archive.parent.mkdir(parents=True, exist_ok=True)
                partial.rename(archive)
            summary = replay_case(case['task'], case['seed'], root, width=640, height=480)
        episode = Path(summary['recording_root']) / summary['result']['path']
        document = read(episode / 'trajectory.json')
        meta = document['episode']
        issues = []
        if not summary['result']['success']:
            issues.append('physical_task_failure')
        if not summary['all_solve_feasible']:
            issues.append('optimizer_infeasible')
        if summary['maximum_constraint_violation_deg'] > .001:
            issues.append('hard_box_diagnostic_violation')
        if summary['maximum_realtime_frame_error_deg'] > 1e-6:
            issues.append('wrong_tolerance_frame')
        if meta['subtask_count'] != case['semantic_subtasks']:
            issues.append('wrong_semantic_subtask_count')
        if len(summary['boundaries']) != case['semantic_subtasks'] - 1:
            issues.append('missing_semantic_boundary')
        if len(meta['tolerance_execution']['successor_replans']) != case['semantic_subtasks'] - 1:
            issues.append('missing_live_replan')
        if any(row['handoff_anchor_mismatch_deg'] > 1e-6 for row in summary['boundaries']):
            issues.append('non_atomic_handoff')
        if not issues:
            caps = meta['tolerance_execution']['subtask_rotation_tolerance_rad']
            if not (episode / 'tolerance_labels.json').exists():
                write_tolerance_labels(episode, [dict(subtask_index=i, pregrasp=box[0], postgrasp=box[1])
                    for i, box in enumerate(caps)], expected_trajectory_sha256=sha(episode/'trajectory.json'),
                    source=dict(method='existing search boxes physically revalidated after long-task handoff fix',
                        reoptimized=False, original_episode=case['source'],
                        original_input_sha256=case['input_sha256'], verification_plan_sha256=identity['plan_sha256']))
            load_rotation_tolerance(episode)
        report = dict(identity=identity, passed=not issues, issues=issues,
                      summary=summary, staged_episode=str(episode))
    except Exception:
        report = dict(identity=identity, passed=False, issues=['exception'], error=traceback.format_exc())
    verify_inputs(case)
    report['seconds'] = time.monotonic() - started
    _atomic_write_json(receipt, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=Path,
        default=ROOT/'analysis_results/long_task_tolerance60_fixed_replay_20261027')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        lock(locks, output/'.pipeline.lock')
        lock(locks, DATASET/'.collection.lock')
        plan = make_plan(output)
        reports = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            pending = {pool.submit(run_case, (case, str(output))): case for case in plan['cases']}
            while pending:
                done, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
                for future in done:
                    case = pending.pop(future)
                    report = future.result()
                    reports.append(report)
                    print(json.dumps(dict(done=len(reports), total=60, task=case['task'],
                        seed=case['seed'], passed=report['passed'], issues=report['issues'])), flush=True)
                progress = dict(complete=not pending, done=len(reports), total=60, workers=args.workers,
                    passed=sum(r['passed'] for r in reports),
                    failures=[dict(task=r['identity']['case']['task'], seed=r['identity']['case']['seed'],
                        issues=r['issues']) for r in reports if not r['passed']])
                _atomic_write_json(output/'progress.json', progress)
        for case in plan['cases']:
            verify_inputs(case)
        _atomic_write_json(output/'completion_audit.json', dict(**progress, original_inputs_unchanged=True,
            reoptimized=False, installed=False, reports=reports))
        print(json.dumps(progress), flush=True)


if __name__ == '__main__':
    main()
