"""Read-only summaries of recorded DSP annotations; never perform queries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from tasktol.data.collector import _atomic_write_json


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'analysis_results/franka_50_nominal_dsp_joint32_20261026'


def read(path):
    return json.loads(path.read_text())


def improvement(baseline, selected):
    if baseline is None or selected is None or baseline <= 0:
        return None
    return 100 * (baseline-selected)/baseline


def qualified_velocity(row):
    return row['velocity_rad_s'] if row is not None and row['success'] else None


def summarize(output):
    manifest = read(output/'manifest.json')
    rows, tasks = [], {}
    for job in manifest['jobs']:
        task = tasks.setdefault(job['task'], dict(expected_episodes=0, searched_episodes=0,
            labeled_episodes=0, no_feasible_episodes=0, error_episodes=0, subtask_searches=0,
            expected_subtask_searches=0))
        task['expected_episodes'] += 1
        task['expected_subtask_searches'] += job['semantic_count']
        directory = output/'cases'/job['relative_case']
        report_path = directory/'report.json'
        if not report_path.exists():
            task['error_episodes'] += int((directory/'error.json').exists())
            continue
        report = read(report_path)
        task['searched_episodes'] += 1
        task['labeled_episodes'] += int(report['labeled'])
        task['no_feasible_episodes'] += int(not report['labeled'])
        for i in range(job['semantic_count']):
            annotation = read(directory/f'subtask_{i:02d}'/'annotation.json')
            observations = annotation['observations']
            ninit = annotation['design']['unique_initial_count']
            initial = [r for r in observations[:ninit] if r['success']]
            initial_v = min((r['velocity_rad_s'] for r in initial), default=None)
            best = annotation['best']
            best_v = qualified_velocity(best)
            metrics = annotation['metrics'] or {}
            row = dict(task=job['task'], seed=job['seed'], episode_index=job['episode_index'],
                semantic_subtask=i, feasible=best is not None, initial_queries=ninit,
                extra_queries=annotation['additional_queries'],
                selected_query_index=best['index'] if best else None,
                selected_is_adaptive=best['index'] >= ninit if best else None,
                zero_velocity_rad_s=qualified_velocity(observations[0]),
                full30_velocity_rad_s=qualified_velocity(observations[1]),
                initial_best_velocity_rad_s=initial_v, selected_velocity_rad_s=best_v,
                improvement_over_initial_pct=improvement(initial_v, best_v),
                improvement_over_zero_pct=improvement(qualified_velocity(observations[0]), best_v),
                improvement_over_full30_pct=improvement(qualified_velocity(observations[1]), best_v),
                selected_clearance_mm=best['minimum_clearance_m']*1000 if best else None,
                clearance_threshold_mm=annotation.get('clearance_m', .005)*1000,
                clearance_comparison='>' if annotation.get('clearance_strict', False) else '>=',
                acceleration_rad_s2=metrics.get('mean_joint_acceleration_rad_s2'),
                mY=metrics.get('mean_manipulability'),
                sigma_min_normalized=metrics.get('minimum_sigma_min_velocity_normalized'),
                selected_pre_caps_deg=json.dumps(best['actual_pre_caps_deg']) if best else None,
                selected_post_caps_deg=json.dumps(best['actual_post_caps_deg']) if best else None)
            rows.append(row)
            task['subtask_searches'] += 1
    for name, stats in tasks.items():
        subset = [r for r in rows if r['task'] == name]
        differences = [r['improvement_over_initial_pct'] for r in subset
                       if r['improvement_over_initial_pct'] is not None]
        stats.update(initial_queries=sum(r['initial_queries'] for r in subset),
            extra_queries=sum(r['extra_queries'] for r in subset),
            adaptive_selected_subtasks=sum(r['selected_is_adaptive'] is True for r in subset),
            feasible_subtasks=sum(r['feasible'] for r in subset),
            comparable_initial_subtasks=len(differences),
            mean_improvement_over_initial_pct=mean(differences) if differences else None,
            improved_over_initial_by_0_1pct=sum(v > .1 for v in differences))
    result = dict(scope='recorded completed cases only; incomplete batch is not a final result',
        total_episodes=len(manifest['jobs']), searched_episodes=sum(t['searched_episodes'] for t in tasks.values()),
        labeled_episodes=sum(t['labeled_episodes'] for t in tasks.values()),
        subtask_searches=len(rows), tasks=tasks,
        interpretation='Positive improvement means lower speed; means are per-subtask ratios, not ratios of aggregate means')
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result, rows = summarize(args.output)
    _atomic_write_json(args.output/'annotation_summary.json', result)
    if rows:
        with (args.output/'annotation_cases.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({k: result[k] for k in ('total_episodes', 'searched_episodes', 'labeled_episodes', 'subtask_searches')}))


if __name__ == '__main__':
    main()
