"""Read-only best-so-far curves for completed nominal-dataset DSP searches."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from summarize_franka_dsp_labels import DEFAULT_OUTPUT, improvement, read


BUDGETS = (0, 4, 8, 12, 16, 20, 24, 28, 32)


def best_feasible(rows):
    return min((r for r in rows if r['success']),
               key=lambda r: (r['velocity_rad_s'], r['index']), default=None)


def case_curve(annotation, budgets=BUDGETS):
    observations = annotation['observations']
    ninit = annotation['design']['unique_initial_count']
    if len(observations) < ninit + max(budgets):
        raise ValueError('Incomplete recorded search; cannot invent future observations')
    initial = best_feasible(observations[:ninit])
    final = best_feasible(observations[:ninit + max(budgets)])
    zero = observations[0]
    v0 = zero['velocity_rad_s'] if zero['success'] else None
    vi = initial['velocity_rad_s'] if initial else None
    vf = final['velocity_rad_s'] if final else None
    result = []
    for budget in budgets:
        best = best_feasible(observations[:ninit + budget])
        velocity = best['velocity_rad_s'] if best else None
        regret = (100*(velocity-vf)/vf if velocity is not None and vf and vf > 0 else None)
        result.append(dict(extra_queries=budget, initial_queries=ninit,
            feasible=best is not None, selected_query_index=best['index'] if best else None,
            velocity_rad_s=velocity, zero_velocity_rad_s=v0, initial_velocity_rad_s=vi,
            final32_velocity_rad_s=vf,
            improvement_over_zero_pct=improvement(v0, velocity),
            improvement_over_initial_pct=improvement(vi, velocity),
            regret_to_final32_pct=regret))
    return result


def aggregate(rows):
    def avg(key):
        values = [r[key] for r in rows if r[key] is not None]
        return mean(values) if values else None

    regret = [r['regret_to_final32_pct'] for r in rows
              if r['regret_to_final32_pct'] is not None]
    gains = [r['improvement_over_initial_pct'] for r in rows
             if r['improvement_over_initial_pct'] is not None]
    return dict(subtask_searches=len(rows), feasible_subtasks=sum(r['feasible'] for r in rows),
        comparable_zero=sum(r['improvement_over_zero_pct'] is not None for r in rows),
        comparable_initial=len(gains), mean_velocity_rad_s=avg('velocity_rad_s'),
        mean_improvement_over_zero_pct=avg('improvement_over_zero_pct'),
        mean_improvement_over_initial_pct=avg('improvement_over_initial_pct'),
        median_improvement_over_initial_pct=median(gains) if gains else None,
        mean_regret_to_final32_pct=avg('regret_to_final32_pct'),
        within_0_1pct_of_final32_count=sum(v <= .1 for v in regret),
        within_1pct_of_final32_count=sum(v <= 1. for v in regret),
        improved_over_initial_gt_0_1pct_count=sum(v > .1 for v in gains),
        improved_over_initial_gt_1pct_count=sum(v > 1. for v in gains))


def analyze(output):
    manifest = read(output/'manifest.json')
    cases, groups, stages = [], defaultdict(list), defaultdict(list)
    for job in manifest['jobs']:
        for stage in range(job['semantic_count']):
            annotation = read(output/'cases'/job['relative_case']/f'subtask_{stage:02d}'/'annotation.json')
            for row in case_curve(annotation):
                item = dict(task=job['task'], seed=job['seed'],
                    episode_index=job['episode_index'], semantic_subtask=stage, **row)
                cases.append(item)
                groups[(job['task'], row['extra_queries'])].append(item)
                stages[(job['task'], stage, row['extra_queries'])].append(item)
    overall = [dict(extra_queries=b, **aggregate([r for r in cases if r['extra_queries'] == b]))
               for b in BUDGETS]
    per_task = [dict(task=t, extra_queries=b, **aggregate(rows))
                for (t, b), rows in sorted(groups.items())]
    per_stage = [dict(task=t, semantic_subtask=s, extra_queries=b, **aggregate(rows))
                 for (t, s, b), rows in sorted(stages.items())]
    task_equal = [dict(extra_queries=b,
        mean_improvement_over_zero_pct=mean(r['mean_improvement_over_zero_pct']
            for r in per_task if r['extra_queries'] == b),
        mean_improvement_over_initial_pct=mean(r['mean_improvement_over_initial_pct']
            for r in per_task if r['extra_queries'] == b)) for b in BUDGETS]
    return dict(source=str(output.resolve()), budgets=list(BUDGETS),
        interpretation='Recorded-history prefixes, not independent reruns with different stopping budgets. '
                       'Positive gain means lower velocity. Means are individual percentage gains. '
                       'Long-task semantic subtasks counted separately. Final32 is a reference, not global truth.',
        overall=overall, task_equal_weighted=task_equal, tasks=per_task,
        semantic_subtasks=per_stage), cases


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result, cases = analyze(args.output)
    (args.output/'budget_curve_analysis.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for name, rows in [('overall', result['overall']), ('by_task', result['tasks']),
                       ('by_subtask', result['semantic_subtasks']), ('cases', cases)]:
        write_csv(args.output/f'budget_curve_{name}.csv', rows)
    print(json.dumps(dict(overall=result['overall'], task_equal_weighted=result['task_equal_weighted']), indent=2))


if __name__ == '__main__':
    main()
