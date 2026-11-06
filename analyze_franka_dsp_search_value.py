"""Summarize tolerance/search gains from existing annotations, without new queries."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from summarize_franka_dsp_labels import DEFAULT_OUTPUT, summarize


def aggregate(rows):
    """Each observation is one independently annotated semantic subtask."""
    zero = [r['improvement_over_zero_pct'] for r in rows
            if r['improvement_over_zero_pct'] is not None]
    initial = [r['improvement_over_initial_pct'] for r in rows
               if r['improvement_over_initial_pct'] is not None]
    episodes = defaultdict(list)
    for row in rows:
        episodes[(row['task'], row['episode_index'])].append(row)
    noninitial = sum(r['selected_is_adaptive'] is True for r in rows)
    count = len(rows)
    result = dict(subtask_searches=count, episodes=len(episodes),
        comparable_zero=len(zero), comparable_initial=len(initial),
        mean_improvement_over_zero_pct=mean(zero) if zero else None,
        median_improvement_over_zero_pct=median(zero) if zero else None,
        noninitial_selected_subtasks=noninitial,
        noninitial_selected_pct=100*noninitial/count if count else None,
        episodes_with_any_noninitial_selection=sum(
            any(r['selected_is_adaptive'] is True for r in group)
            for group in episodes.values()),
        mean_improvement_over_initial_pct=mean(initial) if initial else None,
        median_improvement_over_initial_pct=median(initial) if initial else None,
        maximum_improvement_over_initial_pct=max(initial) if initial else None)
    for threshold, name in ((.1, '0_1'), (1., '1'), (5., '5')):
        n = sum(v > threshold for v in initial)
        result[f'improved_over_initial_gt_{name}pct_count'] = n
        result[f'improved_over_initial_gt_{name}pct_rate'] = (
            100*n/len(initial) if initial else None)
    return result


def analyze(rows):
    tasks, stages = defaultdict(list), defaultdict(list)
    for row in rows:
        tasks[row['task']].append(row)
        stages[(row['task'], row['semantic_subtask'])].append(row)
    return dict(
        definitions=dict(
            best='minimum qualified velocity among recorded initialization + 32 queries; not a global optimum guarantee',
            zero_gain='100 * (V_zero - V_best) / V_zero, arithmetic mean of individual ratios',
            initial_gain='100 * (V_initial_best - V_best) / V_initial_best',
            noninitial='selected query index >= deduplicated initial query count; any strictly lower speed counts',
            long_tasks='independently annotated semantic subtasks, not a stitched full-task replay',
            materiality='0.1%, 1%, 5% are reporting thresholds only; labels and acceptance remain unchanged'),
        overall=aggregate(rows),
        tasks={task: aggregate(group) for task, group in sorted(tasks.items())},
        semantic_subtasks=[dict(task=task, semantic_subtask=stage, **aggregate(group))
                           for (task, stage), group in sorted(stages.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    _, rows = summarize(args.output)
    result = analyze(rows)
    result['source'] = str(args.output.resolve())
    (args.output/'search_value_analysis.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    task_rows = [dict(task=task, **stats) for task, stats in result['tasks'].items()]
    with (args.output/'search_value_by_task.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(task_rows[0]))
        writer.writeheader()
        writer.writerows(task_rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
