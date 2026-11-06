"""Build a resumable 80 nominal + 20 tolerance dataset for every task.

Uses the prefix of the existing causal DSP histories (initialization +16),
then the standard collector with its optional signed tolerance configuration.
There is no private simulator, optimizer, controller, or physics loop here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['TASKTOL_NOMINAL_CANDIDATE_WORKERS'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

import collect_franka_nominal as nominal
import extend_franka_nominal_dsp16 as extension
import label_franka_nominal_dsp as annotation
from tasktol.data import collector
from tasktol.data.tolerance_labels import write_tolerance_labels, load_rotation_tolerance

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'analysis_results/franka_nominal80_tolerance20_dsp16_20261026'
DATASET = ROOT/'datasets/franka_100_nominal80_tolerance20_dr_dsp16'
FILES = extension.FILES


def choose_prefix(report, extra=16):
    n = report['design']['unique_initial_count']
    rows = report['observations'][:n+extra]
    if not report['complete'] or len(rows) != n+extra:
        raise ValueError('Need the complete structured initialization +16 prefix')
    if [r['index'] for r in rows] != list(range(len(rows))):
        raise ValueError('Nonchronological source history')
    feasible = [r for r in rows if r['success']]
    if not feasible:
        raise ValueError('No qualified point within the first 16 extra samples')
    return min(feasible, key=lambda r: (r['velocity_rad_s'], r['index'])), n


def release_score(result):
    angular = result['evaluation']['sqp_rotation_release']
    if not angular['trajectory_complete'] or angular['sampling_stride'] != 1:
        raise ValueError('Only complete dense actual-release statistics may rank data')
    values = []
    for segment in angular['subtasks']:
        stages = []
        for stage in ('pregrasp', 'postgrasp'):
            row = segment[stage]
            value = row['peak_angle_deg']
            if row['samples'] == 0:
                if value is not None:
                    raise ValueError('Unsampled stage has a fabricated angle')
                value = 0.
            if value is None or not np.isfinite(value) or value < 0:
                raise ValueError('Invalid release angle')
            stages.append(float(value))
        values.append(stages)
    return float(sum(sum(pair) for pair in values)), values


def case_from_history(task, record, source):
    episode = source/record['path']
    document = annotation.read(episode/'trajectory.json')
    label = annotation.read(episode/'tolerance_labels.json')
    load_rotation_tolerance(episode)
    selected, history, scores, caps = [], [], [], []
    for trial in label['source']['selected_trials']:
        folder = Path(trial['path']).parents[2]
        report_path = folder/'annotation.json'
        report = annotation.read(report_path)
        row, initial = choose_prefix(report)
        path = Path(row['raw_trial_path'])
        if annotation.sha(path) != row['raw_trial_sha256']:
            raise ValueError('Changed selected raw feedback')
        raw = annotation.read(path)
        # Early audited +32 reports predate explicit per-report policy fields.
        # Their authorized policy is still fixed: whiteboard >0, others >=5mm.
        expected = annotation.feedback(raw['result'],
            report.get('clearance_m', 0. if task=='wipe_whiteboard' else .005),
            report.get('clearance_strict', task=='wipe_whiteboard'))
        if any(row[k] != value for k, value in expected.items()):
            raise ValueError('Selected row differs from backend feedback')
        if raw['point'] != row['actual_pre_caps_deg']+row['actual_post_caps_deg']:
            raise ValueError('Selected bounds differ from evaluated bounds')
        score, peaks = release_score(raw['result'])
        scores.append(dict(sum_deg=score, stage_peaks_deg=peaks))
        selected.append(dict(path=str(path), sha256=row['raw_trial_sha256'], index=row['index']))
        history.append(dict(path=str(report_path), sha256=annotation.sha(report_path),
                            initial_points=initial, additional_points=16))
        caps.append([row['actual_pre_caps_deg'], row['actual_post_caps_deg']])
    if not caps:
        raise ValueError('Missing semantic searches')
    values = np.radians(np.asarray(caps))
    aliases = label['source']['observed_to_semantic_subtask']
    subtasks = [dict(subtask_index=int(observed), pregrasp=values[i, 0].tolist(),
                    postgrasp=values[i, 1].tolist())
                for observed, i in sorted(aliases.items(), key=lambda pair: int(pair[0]))]
    return dict(task=task, record=record, episode=str(episode),
        files_sha256={name: annotation.sha(episode/name) for name in FILES[:3]},
        old_label_sha256=annotation.sha(episode/'tolerance_labels.json'),
        caps_rad=values.tolist(), subtasks=subtasks, selected_trials=selected,
        histories=history, actual_release_by_semantic_subtask=scores,
        release_score_deg=sum(row['sum_deg'] for row in scores), aliases=aliases)


def prepare(source, dataset, output, *, accept_preflight_source_update=False):
    path = output/'plan.json'
    if path.exists():
        plan = annotation.read(path)
        if plan['source'] != str(source) or plan['dataset'] != str(dataset):
            raise ValueError('Dataset inputs changed')
        changed={name:annotation.sha(ROOT/name) for name,digest in plan['code_sha256'].items()
                 if annotation.sha(ROOT/name)!=digest}
        if changed and accept_preflight_source_update:
            if (output/'uniform16_audit.json').exists() or (output/'copied').exists():
                raise ValueError('Cannot change collection code after production dataset preparation')
            if set(changed)-{'build_franka_mixed20.py','tasktol/data/collector.py'}:
                raise ValueError('Unexpected backend or algorithm change')
            annotation.write(output/'preflight_source_update.json',dict(
                previous_plan_sha256=annotation.sha(path),
                previous_code_sha256={name:plan['code_sha256'][name] for name in changed},
                new_code_sha256=changed,
                reason='Match authored zero-bound FlatRange semantics and semantic-indexed long-task masks before production collection'))
            plan['code_sha256'].update(changed)
            annotation.write(path,plan)
        annotation.verify_code(plan)
        return plan
    tasks = []
    jobs = nominal.collection_jobs(source, 100)
    for job in jobs:
        manifest = annotation.read(job.output_dir/'manifest.json')
        extension.validate_entries(manifest['episodes'], 100)
        cases = [case_from_history(job.task.task_id, row, job.output_dir) for row in manifest['episodes']]
        cases.sort(key=lambda r: (-r['release_score_deg'], r['record']['seed'], r['record']['episode_index']))
        tasks.append(dict(task=job.task.task_id, relative_path=str(job.output_dir.relative_to(source)),
            manifest=manifest, ranked_cases=cases))
        print(json.dumps(dict(event='ranked', task=job.task.task_id,
            top20_seeds=[r['record']['seed'] for r in cases[:20]],
            top_score_deg=cases[0]['release_score_deg'])), flush=True)
    plan = dict(source=str(source), dataset=str(dataset), tasks=tasks,
        extra=16, nominal_per_task=80, tolerance_per_task=20,
        ranking='sum over semantic subtasks of PRE peak SO(3) angle + POST peak SO(3) angle; descending; seed tie-break',
        failure_policy='keep original nominal and advance down fixed ranking until 20 physical successes',
        code_sha256={str(p.relative_to(ROOT)): annotation.sha(p) for p in annotation.source_files()},
        created_utc=datetime.now(timezone.utc).isoformat())
    annotation.write(path, plan)
    return plan


def uniform_labels(plan, output):
    """Change labels only, never original JSON trajectories or camera data."""
    manifest_hash = annotation.sha(output/'plan.json')
    for task in plan['tasks']:
        for case in task['ranked_cases']:
            folder = Path(case['episode'])
            annotation.verify_base(case)
            current = annotation.read(folder/'tolerance_labels.json')
            source = dict(method='BoTorch DSP CBO causal prefix: initialization +16 extra queries',
                label_policy=annotation.SEARCH_SOLUTION_LABEL_POLICY,
                additional_queries_per_subtask=16, uniform_budget_plan_sha256=manifest_hash,
                trajectory_sha256=case['files_sha256']['trajectory.json'],
                observed_to_semantic_subtask=case['aliases'],
                selected_trials=case['selected_trials'], source_histories=case['histories'])
            if current['source'] != source or current['subtasks'] != case['subtasks']:
                if (annotation.sha(folder/'tolerance_labels.json') != case['old_label_sha256']
                        and current['source'].get('uniform_budget_plan_sha256') != manifest_hash):
                    raise ValueError('Original labels changed unexpectedly')
                write_tolerance_labels(folder, case['subtasks'],
                    expected_trajectory_sha256=case['files_sha256']['trajectory.json'], source=source, overwrite=True)
            load_rotation_tolerance(folder)
    annotation.write(output/'uniform16_audit.json', dict(complete=True,
        episodes=sum(len(task['ranked_cases']) for task in plan['tasks']),
        base_files_unchanged=True, extra_queries_per_subtask=16,
        plan_sha256=manifest_hash, rule='best qualified velocity within initialization + first16, never later points'))


def copy_nominal_base(plan, output):
    dataset, source = Path(plan['dataset']), Path(plan['source'])
    dataset.mkdir(parents=True, exist_ok=True)
    for name in ('collection_plan.json', 'source_update_history.json'):
        if (source/name).exists() and not (dataset/name).exists():
            shutil.copy2(source/name, dataset/name)
    for task in plan['tasks']:
        original, target = source/task['relative_path'], dataset/task['relative_path']
        target.mkdir(parents=True, exist_ok=True)
        for name in ('instructions.json', 'task_metadata.json'):
            if not (target/name).exists():
                shutil.copy2(original/name, target/name)
        manifest_path = target/'manifest.json'
        if not manifest_path.exists():
            annotation.write(manifest_path, task['manifest'])
        for case in task['ranked_cases']:
            folder, dest = Path(case['episode']), target/case['record']['path']
            marker = output/'copied'/task['task']/f"seed_{case['record']['seed']}.json"
            if marker.exists():
                continue
            dest.mkdir(exist_ok=True)
            for name in FILES:
                shutil.copy2(folder/name, dest/name)
                if annotation.sha(folder/name) != annotation.sha(dest/name):
                    raise ValueError('Copy hash mismatch')
            annotation.write(marker, dict(complete=True, destination=str(dest)))
    annotation.write(dataset/'mixed_dataset_plan.json', dict(plan=str(output/'plan.json'),
        plan_sha256=annotation.sha(output/'plan.json'), nominal_per_task=80, tolerance_per_task=20,
        original_seed_sets_preserved=True, extra_queries_per_subtask=16))


def collect_case(payload):
    case, output = payload
    root = Path(output)/'tolerance_rollouts'/case['task']/f"seed_{case['record']['seed']}"
    receipt = root/'report.json'
    collector_hash=annotation.sha(Path(collector.__file__))
    if receipt.exists():
        saved=annotation.read(receipt)
        if saved.get('collector_sha256')==collector_hash:
            return saved
        if (Path(output)/'uniform16_audit.json').exists():
            raise ValueError('Collector changed after production started')
        archive=Path(output)/'obsolete_preflight'/case['task']/f"seed_{case['record']['seed']}_{time.time_ns()}"
        archive.parent.mkdir(parents=True,exist_ok=True)
        root.rename(archive)
    job = next(j for j in nominal.collection_jobs(Path(output), 100) if j.task.task_id == case['task'])
    config = replace(extension.config_for(job, 1, 10000), output_dir=root/'recording', batch_size=1,
        subtask_rotation_tolerance_rad=case['caps_rad'])
    row = case['record']
    try:
        folder = collector._episode_directory(config.output_dir, row['episode_index'], row['seed'])
        if folder.exists():
            # Reuse only an actually completed standard collector episode.
            if not (folder/'trajectory.json').exists():
                interrupted = root/'interrupted'/f'{folder.name}_{time.time_ns()}'
                interrupted.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(interrupted)
            else:
                document = annotation.read(folder/'trajectory.json')
                episode = dict(row, frames=len(document['trajectory']),
                    source_frames=document['episode']['frame_filter']['source_frame_count'],
                    removed_frames=document['episode']['frame_filter']['removed_frame_count'],
                    success=document['episode']['result']['success'],
                    termination_reason=document['episode']['result']['termination_reason'])
        if not (folder/'trajectory.json').exists():
            episode = collector._collect_episode(config, row['episode_index'], row['seed'],
                row['instruction_index'], row['instruction'])
            document = annotation.read(folder/'trajectory.json')
        if episode['success']:
            if len(case['caps_rad']) == 1:
                old = annotation.read(Path(case['episode'])/'trajectory.json')['trajectory']
                original_actions = [f['action'] for f in old if np.linalg.norm(f['action'][:6]) > 1e-12]
                new_actions = [f['action'] for f in document['trajectory'] if np.linalg.norm(f['action'][:6]) > 1e-12]
                if len(original_actions) != len(new_actions) or not np.allclose(original_actions, new_actions, atol=1e-11, rtol=0.):
                    raise ValueError('Single-subtask nominal actions changed')
            n = len(case['caps_rad'])
            labels = [dict(subtask_index=i, pregrasp=case['caps_rad'][min(i,n-1)][0],
                           postgrasp=case['caps_rad'][min(i,n-1)][1])
                      for i in sorted({f['subtask_index'] for f in document['trajectory']})]
            if not (folder/'tolerance_labels.json').exists():
                write_tolerance_labels(folder, labels,
                    expected_trajectory_sha256=annotation.sha(folder/'trajectory.json'),
                    source=dict(method='execute uniform DSP16 nominal-trajectory labels through shared physical collector',
                        nominal_source=case['episode'], selected_trials=case['selected_trials'],
                        additional_queries_per_subtask=16, long_successors='live replan; original labeled caps retained'))
            load_rotation_tolerance(folder)
        report = dict(task=case['task'], seed=row['seed'], success=episode['success'],
            episode=episode, folder=str(folder), ranking_score_deg=case['release_score_deg'],
            successor_replans=document['episode']['tolerance_execution']['successor_replans'])
    except Exception as error:
        import traceback
        report = dict(task=case['task'], seed=row['seed'], success=False,
                      error=str(error), traceback=traceback.format_exc())
    report['collector_sha256']=collector_hash
    annotation.write(receipt, report)
    return report


def collect_selected(plan, output, workers, *, smoke=False):
    tasks = plan['tasks']
    if smoke:
        examples = [next(t for t in tasks if t['task']==task)['ranked_cases'][0] for task in
                    ('geometry_plate_ball','geometry_region_cylinder_upright','round_handle_pot_pear_sequence')]
        with ProcessPoolExecutor(max_workers=min(workers,3), mp_context=multiprocessing.get_context('spawn')) as pool:
            reports = list(pool.map(collect_case, [(case,str(output)) for case in examples]))
        annotation.write(output/'smoke.json', reports)
        print(json.dumps(reports), flush=True)
        if not all(r['success'] for r in reports):
            raise ValueError('Review smoke failures before starting batch')
        return
    successes = {t['task']: [] for t in tasks}
    failures = {t['task']: [] for t in tasks}
    next_rank = {t['task']:20 for t in tasks}
    by_task = {t['task']:t for t in tasks}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {}
        def submit(case):
            pending[pool.submit(collect_case,(case,str(output)))] = case
        for rank in range(20):
            for task in tasks:
                submit(task['ranked_cases'][rank])
        while pending:
            done,_ = wait(pending,timeout=20,return_when=FIRST_COMPLETED)
            for future in done:
                case=pending.pop(future)
                report=future.result()
                task=case['task']
                (successes if report['success'] else failures)[task].append(report)
                if not report['success'] and next_rank[task]<100:
                    submit(by_task[task]['ranked_cases'][next_rank[task]])
                    next_rank[task]+=1
                print(json.dumps(dict(event='tolerance_episode',task=task,seed=report['seed'],
                                      success=report['success'],task_successes=len(successes[task]))),flush=True)
            annotation.write(output/'progress.json',dict(stage='tolerance_collection',complete=False,
                successful=sum(map(len,successes.values())),target=20*len(tasks),
                failed=sum(map(len,failures.values())),workers=workers,
                tasks={t:dict(successful=len(successes[t]),failed=len(failures[t])) for t in successes}))
    annotation.write(output/'selection_results.json',dict(successes=successes,failures=failures))
    if any(len(rows)!=20 for rows in successes.values()):
        raise ValueError('Insufficient successful tolerance executions; no fabricated mix')
    return successes


def install(plan, output, successes):
    dataset=Path(plan['dataset'])
    for task in plan['tasks']:
        root=dataset/task['relative_path']
        manifest=annotation.read(root/'manifest.json')
        indexed={r['seed']:r for r in manifest['episodes']}
        chosen=successes[task['task']]
        for report in chosen:
            row=report['episode']; seed=row['seed']; staged=Path(report['folder'])
            target=root/indexed[seed]['path']
            load_rotation_tolerance(staged)
            hashes={name:annotation.sha(staged/name) for name in FILES}
            if not all((target/name).exists() and annotation.sha(target/name)==digest for name,digest in hashes.items()):
                # Only the new copied dataset is replaced. Original nominal
                # trajectories/videos remain in their original dataset.
                for name in FILES:
                    shutil.copy2(staged/name,target/name)
            indexed[seed]=dict(row,path=target.name,execution_variant='tolerance',
                               ranking_actual_release_deg=report['ranking_score_deg'])
        chosen_seeds={r['seed'] for r in chosen}
        for seed,row in indexed.items():
            if seed not in chosen_seeds:
                row['execution_variant']='nominal'
        manifest.update(episodes=sorted(indexed.values(),key=lambda r:r['episode_index']),
                        last_operation='uniform DSP16, 80 nominal +20 physical tolerance',
                        composition=dict(nominal=80,tolerance=20))
        annotation.write(root/'manifest.json',manifest)
        metadata=annotation.read(root/'task_metadata.json')
        metadata['dataset_composition']=dict(nominal=80,tolerance=20)
        metadata['controller']['method']='shared IPOPT: nominal Specific or labeled stage-relative tolerance per episode'
        metadata['controller']['action_semantics']='preset nominal increments, never realized release'
        annotation.write(root/'task_metadata.json',metadata)
    audit_dataset(plan,output)


def audit_dataset(plan, output, *, publish_dataset_progress=True):
    dataset=Path(plan['dataset']); total=tolerance_count=0
    for task in plan['tasks']:
        root=dataset/task['relative_path']; manifest=annotation.read(root/'manifest.json')
        extension.validate_entries(manifest['episodes'],100)
        if sum(r.get('execution_variant')=='tolerance' for r in manifest['episodes'])!=20:
            raise ValueError('Wrong 80/20 composition')
        cases={c['record']['seed']:c for c in task['ranked_cases']}
        for row in manifest['episodes']:
            folder=root/row['path']; case=cases[row['seed']]
            load_rotation_tolerance(folder)
            document=annotation.read(folder/'trajectory.json')
            if not document['episode']['result']['success']:
                raise ValueError('Failed training episode')
            n=len(document['trajectory'])
            if any(count!=n for count in document['episode']['video_frame_counts'].values()):
                raise ValueError('State/video frame misalignment')
            annotation.verify_base(case) # Original trajectories/videos immutable.
            if row['execution_variant']=='nominal':
                if any(annotation.sha(folder/name)!=digest for name,digest in case['files_sha256'].items()):
                    raise ValueError('Nominal copy changed')
            else:
                tolerance_count+=1
                info=document['episode']['tolerance_execution']
                if info['subtask_rotation_tolerance_rad']!=case['caps_rad']:
                    raise ValueError('Wrong executed tolerance box')
                if len(case['caps_rad'])>1 and len(info['successor_replans'])!=len(case['caps_rad'])-1:
                    raise ValueError('Missing live successor replanning')
            total+=1
    result=dict(complete=True,dataset=str(dataset),episodes=total,nominal_episodes=total-tolerance_count,
        tolerance_episodes=tolerance_count,extra_queries_per_subtask=16,original_base_files_unchanged=True,
        finished_utc=datetime.now(timezone.utc).isoformat())
    annotation.write(output/'completion_audit.json',result)
    if publish_dataset_progress:
        annotation.write(dataset/'progress.json',result)
    annotation.write(output/'progress.json',dict(stage='complete',**result))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=nominal.DEFAULT_OUTPUT)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--accept-preflight-source-update',action='store_true')
    args=parser.parse_args()
    source,dataset,output=args.source.resolve(),args.dataset.resolve(),args.output.resolve()
    if source==dataset or args.workers<1:
        parser.error('Require a separate output dataset and positive workers')
    output.mkdir(parents=True,exist_ok=True);dataset.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        extension.lock(locks,output/'.pipeline.lock')
        extension.lock(locks,source/'.collection.lock')
        extension.lock(locks,dataset/'.collection.lock')
        plan=prepare(source,dataset,output,
            accept_preflight_source_update=args.accept_preflight_source_update)
        if args.prepare_only:
            return
        if args.smoke:
            collect_selected(plan,output,args.workers,smoke=True)
            return
        uniform_labels(plan,output)
        copy_nominal_base(plan,output)
        successes=collect_selected(plan,output,args.workers)
        install(plan,output,successes)
        print(json.dumps(annotation.read(output/'completion_audit.json')),flush=True)


if __name__=='__main__':
    main()
