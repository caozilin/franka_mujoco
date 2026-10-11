"""Deterministic rotation-penalty calibration from the frozen 100-seed table.

Rebuild reference orientations through the shared executor; never replay a
candidate when collecting. Preserve all source tables and backend results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import copy
from unittest.mock import patch

from benchmark_nominal_plan_table import make_spec
from tasktol.counterfactual.runner import _setup_trial
from tasktol.simulation.nominal_plan_table import (
    candidate_rotation_summary, digest, frame_records, select_nominal_candidate,
    write_record, ROTATION_SCORE_POLICY, SELECTION_METRIC, code_digest,
    rank_nominal_observations, nominal_selection_score, selection_identity,
    selection_cache_path, entry_lock,
)
from tasktol.simulation.robot import ee_pose

SOURCE = Path('analysis_results/nominal_plan_absolute_first100_dr_stride2_20261011')
OUTPUT = Path('analysis_results/nominal_rotation_calibration_20261011')
ANCHORS = (43, 57, 86, 16, 10, 93)
POWERS = (1., 1.5, 2.)
SCALE_DEG = 180.
SAFETY_FRACTION = .5


def read_checked(path):
    record = json.loads(Path(path).read_text())
    assert record['content_sha256'] == digest({
        k: v for k, v in record.items() if k != 'content_sha256'})
    return record


def collect(source):
    summary = json.loads((source / 'summary.json').read_text())
    assert summary['complete'] and summary['completed'] == 100
    records = []
    for saved in summary['results']:
        path = Path(saved['table_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == saved['table_sha256']
        entry = read_checked(path)
        assert entry['identity']['schema_version'] == 4
        captured = []

        def capture(*args, **kwargs):
            captured.extend(kwargs['build_candidate'](i)['frames'] for i in range(4))
            # Return the frozen choice, independent of the current ranking
            # version. The task still builds its reference through its normal
            # executor. No old/new table is changed during collection.
            return entry['selected_index'], dict(
                path=str(path.resolve()), entry_key=entry['entry_key'],
                selected_candidate_id=entry['selected_candidate_id'],
                selection_metric='total_joint_travel_rad',
                selected_total_joint_travel_rad=entry['observations'][entry['selected_index']]['total_joint_travel_rad'],
                rotation_score_policy=None, selected_rotation_deg=None, selected_score=None,
                feasible_candidates=sum(o['feasible'] for o in entry['observations']),
                candidate_count=4, cache_hit=True)

        with patch('tasktol.simulation.nominal_plan_table.select_nominal_candidate', side_effect=capture), \
             patch('tasktol.counterfactual.runner.run_counterfactual_trial', side_effect=AssertionError('Collection replayed')), \
             patch('tasktol.counterfactual.runner.mujoco.mj_step', side_effect=AssertionError('Collection stepped physics')):
            _, data, handles, _, _, _ = _setup_trial(make_spec(saved['seed']), kinematic_only=True)
        initial_rotation = ee_pose(data, handles)[1]
        observations = []
        for frames, observation in zip(captured, entry['observations']):
            assert digest(frame_records(frames)) == observation['reference_sha256']
            observations.append(dict(observation, **candidate_rotation_summary(frames, initial_rotation)))
        records.append(dict(seed=saved['seed'], selected_index=entry['selected_index'],
            source_table_path=str(path.resolve()), source_table_sha256=saved['table_sha256'],
            observations=observations))
    return dict(source_experiment=str(source.resolve()), records=records,
                collection_candidate_replays=0, collection_physics_steps=0)


def score(observation, weight, power):
    return nominal_selection_score(observation, dict(
        weight=weight, power=power, scale_deg=SCALE_DEG, travel_floor_rad=1e-12))


def evaluate(records, weight, power):
    results = []
    for record in records:
        observations = record['observations']
        before = observations[record['selected_index']]
        index = min((i for i, o in enumerate(observations) if o['feasible']),
                    key=lambda i: (score(observations[i], weight, power), i))
        after = observations[index]
        results.append(dict(seed=record['seed'], original_index=record['selected_index'], selected_index=index,
            original_candidate=before['candidate_id'], selected_candidate=after['candidate_id'],
            original_rotation_deg=before['total_rotation_deg'], rotation_deg=after['total_rotation_deg'],
            grasp_rotation_deg=after['grasp_rotation_deg'], placement_rotation_deg=after['placement_rotation_deg'],
            total_joint_travel_rad=after['total_joint_travel_rad'],
            rotation_reduction_deg=before['total_rotation_deg'] - after['total_rotation_deg'],
            travel_increase_pct=100 * (after['total_joint_travel_rad'] / before['total_joint_travel_rad'] - 1)))
    return dict(weight=weight, power=power, scale_deg=SCALE_DEG,
        changed_seeds=[r['seed'] for r in results if r['original_index'] != r['selected_index']],
        selected_either_gt90=sum(r['grasp_rotation_deg'] > 90 or r['placement_rotation_deg'] > 90 for r in results),
        total_rotation_reduction_deg=sum(r['rotation_reduction_deg'] for r in results),
        mean_travel_increase_pct=statistics.mean(r['travel_increase_pct'] for r in results),
        maximum_travel_increase_pct=max(r['travel_increase_pct'] for r in results), results=results)


def tune(records):
    by_seed = {r['seed']: r for r in records}
    trials = []
    for power in POWERS:
        limits = []
        for seed in ANCHORS:
            record = by_seed[seed]
            winner = record['observations'][record['selected_index']]
            winner_penalty = (winner['total_rotation_deg'] / SCALE_DEG) ** power
            for alternative in record['observations']:
                if not alternative['feasible'] or alternative['total_rotation_deg'] >= winner['total_rotation_deg']:
                    continue
                difference = winner_penalty - (alternative['total_rotation_deg'] / SCALE_DEG) ** power
                gain = math.log(alternative['total_joint_travel_rad'] / winner['total_joint_travel_rad'])
                assert gain > 0
                limits.append(dict(seed=seed, alternative=alternative['candidate_id'],
                                   maximum_weight=gain / difference, log_travel_gain=gain))
        limiting = min(limits, key=lambda r: (r['maximum_weight'], r['seed'], r['alternative']))
        weight = SAFETY_FRACTION * limiting['maximum_weight']
        trial = evaluate(records, weight, power)
        trial.update(limiting_constraint=limiting, anchor_limits=limits,
                     coefficient_safety_fraction=SAFETY_FRACTION)
        assert all(r['selected_index'] == r['original_index']
                   for r in trial['results'] if r['seed'] in ANCHORS)
        trials.append(trial)
    # Among the margin-protected shapes, reduce total reference rotation most.
    # Ties prefer smaller kinematic loss, then the simpler exponent.
    chosen = max(trials, key=lambda t: (t['total_rotation_reduction_deg'],
                                      -t['mean_travel_increase_pct'], -t['power']))
    return dict(anchors=list(ANCHORS), powers=list(POWERS), coefficient_safety_fraction=SAFETY_FRACTION,
        fitting_scope='In-sample policy calibration on 100 seeds, not held-out validation',
        objective='Maximize total rotation reduction subject to all anchor pairwise log-gain margins >=50%',
        chosen_policy=dict(weight=chosen['weight'], power=chosen['power'], scale_deg=SCALE_DEG,
                           travel_floor_rad=1e-12), trials=trials, chosen=chosen)


def install(records, chosen_policy):
    """Re-rank verified v4 observations into separate v5 records, no solves."""
    if chosen_policy != ROTATION_SCORE_POLICY:
        raise ValueError('Fitted policy does not match the shared selector')
    installed = []
    for record in records:
        source_path = Path(record['source_table_path'])
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != record['source_table_sha256']:
            raise ValueError('Historical source table changed')
        source = read_checked(source_path)
        identity = selection_identity(scene=source['identity']['scene'], task=source['identity']['task'],
            robot_uid=source['identity']['robot_uid'], episode_seed=source['identity']['episode_seed'],
            candidates=source['candidates'],
            domain_randomization_enabled=source['identity']['domain_randomization_enabled'])
        entry = copy.deepcopy(source)
        observations = copy.deepcopy(record['observations'])
        for old, observation in zip(source['observations'], observations):
            assert all(observation[k] == v for k, v in old.items())
            observation['selection_score'] = nominal_selection_score(observation) if observation['feasible'] else None
        selected = rank_nominal_observations(observations)
        entry.update(identity=identity, entry_key=digest(identity), observations=observations,
            selection_metric=SELECTION_METRIC, rotation_score_policy=dict(ROTATION_SCORE_POLICY),
            selected_index=selected, selected_candidate_id=observations[selected]['candidate_id'],
            ranking_code_sha256=code_digest(), migration_provenance=dict(
                source_table_path=str(source_path.resolve()), source_table_sha256=record['source_table_sha256'],
                policy='Reuse unchanged sparse FK observations; verified reference hashes; re-rank only'))
        path = selection_cache_path(identity)
        with entry_lock(path):
            if path.exists():
                existing = read_checked(path)
                if existing['identity'] != identity or existing['observations'] != observations or existing['selected_index'] != selected:
                    raise ValueError('Existing destination differs; refusing to overwrite')
            else:
                write_record(path, entry)
        installed.append(dict(seed=record['seed'], path=str(path.resolve()),
                              selected_candidate_id=entry['selected_candidate_id']))
    return installed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--install', action='store_true')
    args = parser.parse_args()
    collection_path = args.output / 'observations.json'
    if collection_path.exists():
        collection = read_checked(collection_path)
        if collection['source_experiment'] != str(args.source.resolve()):
            raise ValueError('Collection belongs to a different source experiment')
    else:
        collection = collect(args.source)
        write_record(collection_path, collection)
    result = tune(collection['records'])
    write_record(args.output / 'tuning.json', result)
    for trial in result['trials']:
        print(json.dumps({k: trial[k] for k in ('weight', 'power', 'changed_seeds', 'selected_either_gt90',
            'total_rotation_reduction_deg', 'mean_travel_increase_pct', 'maximum_travel_increase_pct',
            'limiting_constraint')}, ensure_ascii=False))
    print('CHOSEN', result['chosen_policy'])
    if args.install:
        installed = install(collection['records'], result['chosen_policy'])
        write_record(args.output / 'installation.json', dict(records=installed,
            installed=len(installed), candidate_replays=0, physics_steps=0))
        print('Installed', len(installed), 're-ranked shared tables; no candidate replay')


if __name__ == '__main__':
    main()
