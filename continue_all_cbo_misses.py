"""Continue all prior misses in the current POST-first, pure-FK PRE cohort.

No new backend calls: ask/tell consumes only the selected cached trial. The
finite-grid optimum is used solely for retrospective first-hit diagnosis.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import candidates, digest, read, sha
from continue_cbo_until_hit import first_hit

SOURCE = Path('analysis_results/post_then_pre_clearance_kinematic_20261009')
DIMENSION = Path('analysis_results/dimension_budget_kinematic_20261009')
INSPECTIONS = (Path('analysis_results/cbo_trace32_inspection_20261009'),
               Path('analysis_results/cbo_first_hit_inspection_20261009'))
OUTPUT = Path('analysis_results/cbo_all_misses_first_hit_20261009')


def first_exact(observations, optimum):
    return next((i+1 for i, o in enumerate(observations) if o['success'] and
                 abs(o['velocity_rad_s']-optimum) <= 1e-9), None)


def load_state(path):
    saved = read(path)
    if saved['config_sha256'] != digest(saved['config']):
        raise ValueError(f'Changed checkpoint: {path}')
    return unpack(saved['state'])


def select_latest(base, alternatives):
    """Merge only exact-prefix continuations; never restart or pick a new seed."""
    best, prefix = base, load_state(base)
    for path in sorted(alternatives):
        state = load_state(path)
        a, b = prefix['observations'], state['observations']
        common = min(len(a), len(b))
        if a[:common] != b[:common] or prefix['objective_normalization'] != state['objective_normalization']:
            raise ValueError(f'Divergent continuation: {path}')
        if len(b) > len(a):
            best, prefix = path, state
    return best, prefix


def prepare(source=SOURCE, dimension=DIMENSION, inspections=INSPECTIONS):
    analysis = read(dimension/'analysis.json')
    if not analysis['complete']:
        raise ValueError('Finish the source experiment')
    traces = {}
    for root in inspections:
        for path in sorted(root.rglob('trace.json')):
            row = read(path)
            key = (row['case'], row['arm'], row['repeat'])
            traces.setdefault(key, []).append(path.parent/'search.json')
    selected, excluded = [], []
    for case in analysis['cases']:
        name = case['case']
        if case.get('optimum') is None:
            excluded.append(dict(case=name, status=case['status'],
                                 reason='No complete finite-grid optimum', domain_size=case.get('domain_size')))
            continue
        root = dimension/'extra'/name if case['extra'] else source/'cases'/name
        summary = read(root/'search_summary.json')
        design = summary['pre_design']
        reference = root/'pre/grid_points.json'
        truth = read(reference)['points']
        if [r['pre_caps_deg'] for r in truth] != candidates(design):
            raise ValueError(f'Incomplete grid: {name}')
        optimum = min(r['velocity_rad_s'] for r in truth if r['success'])
        if abs(optimum-case['optimum']) > 1e-9:
            raise ValueError('Changed truth optimum')
        for run in case['runs']:
            if run['old']['exact']:
                continue
            arm, repeat = run['arm'], run['repeat']
            base = root/'pre/search'/f'{arm}_{repeat:03d}.json' if case['extra'] else dimension/'continuation'/name/f'{arm}_{repeat:03d}.json'
            latest, state = select_latest(base, traces.get((name, arm, repeat), []))
            obs = state['observations']
            if first_exact(obs[:min(16,len(obs))], optimum) is not None:
                raise ValueError('Already hit in original 16 queries')
            if [o['pre_caps_deg'] for o in obs[:len(design['initial_caps_deg'])]] != design['initial_caps_deg']:
                raise ValueError('Changed initial order')
            if len({o['index'] for o in obs}) != len(obs):
                raise ValueError('Duplicate query')
            for o in obs:
                if o['post_caps_deg'] != summary['selected_post_caps_deg']:
                    raise ValueError('Changed POST')
                if sha(o['raw_trial_path']) != o['raw_trial_sha256']:
                    raise ValueError('Changed cached trial')
                point = truth[o['index']]
                if any(o[k] != point[k] for k in ('success','velocity_rad_s','pre_caps_deg','post_caps_deg')):
                    raise ValueError('Query differs from oracle')
            hit = first_exact(obs, optimum)
            selected.append(dict(case=name, arm=arm, repeat=repeat, dimensions=design['effective_dimensions'],
                initial_count=len(design['initial_caps_deg']), domain_size=len(truth), optimum=optimum,
                original_budget=run['old']['queries'], dimension_budget=run['new']['queries'],
                case_root=str(root.resolve()), source=str(latest.resolve()), source_sha256=sha(latest),
                base_source=str(base.resolve()), base_source_sha256=sha(base),
                reference=str(reference.resolve()), reference_sha256=sha(reference),
                summary_sha256=sha(root/'search_summary.json'),
                starting_queries=len(obs), previously_first_exact_query=hit,
                chosen_optimum=obs[hit-1] if hit is not None else None))
    post_audit = {}
    for name in ('post_joint_grid_cbo_kinematic_5deg_20261009', 'post_clearance_cbo_paired_kinematic_20261009'):
        path = Path('analysis_results')/name/'analysis.json'
        post_audit[name] = dict(source=str(path.resolve()), sha256=sha(path), summaries=read(path)['summaries']['all'])
    return dict(scope='Current POST-first pure-FK PRE: original75 + six supplementary exhaustive cases; A/B, three repeats',
        source_analysis_sha256=sha(dimension/'analysis.json'), runs=selected, excluded=excluded,
        post_audit=post_audit, pending=sum(r['previously_first_exact_query'] is None for r in selected),
        code_sha256={p:sha(p) for p in (__file__, 'continue_cbo_until_hit.py', 'inspect_cbo_trace32.py',
                                     'benchmark_paper_cbo.py', 'benchmark_paper_cbo_clearance_only.py')},
        step_definition='Distinct search queries including deduplicated initialization; excludes the 30-degree probes',
        termination='Diagnostic first exact hit within 1e-9 rad/s; finite grid only; no acquisition changes',
        new_backend_calls=0)


def finish_record(record, observations, output):
    hit = first_exact(observations, record['optimum'])
    if hit is None:
        raise ValueError('Continuation did not find the optimum')
    return dict(record, complete=True, first_exact_query=hit,
                first_exact_bo_query=max(0,hit-record['initial_count']),
                queries_beyond_original_budget=hit-record['original_budget'],
                newly_requested_queries=max(0,hit-record['starting_queries']),
                chosen_optimum=observations[hit-1], result_path=str(output.resolve()))


def continue_one(job):
    record, root = job
    output = Path(root)/'cases'/record['case']/f"{record['arm']}_{record['repeat']:03d}"
    target = output/'summary.json'
    if target.exists():
        saved = read(target)
        if saved['source_sha256'] != record['source_sha256']:
            raise ValueError('Changed resumed source')
        return saved
    state = load_state(Path(record['source']))
    if record['previously_first_exact_query'] is None:
        result = first_hit(Path(record['source']), Path(record['case_root']), output/'continuation')
        observations = read(Path(result['checkpoint']))
        state = unpack(observations['state'])
    result = finish_record(record, state['observations'], target)
    # The old experiment files remain unchanged.
    if sha(record['source']) != record['source_sha256'] or sha(record['base_source']) != record['base_source_sha256']:
        raise ValueError('Source checkpoint modified')
    write_json(target, result)
    return result


def summarize(rows):
    queries = [r['first_exact_query'] for r in rows]
    return dict(runs=len(rows), cases=len({r['case'] for r in rows}), all_exact=all(r['complete'] for r in rows),
        maximum_first_hit=max(queries, default=None), minimum_first_hit=min(queries, default=None),
        mean_first_hit=sum(queries)/len(queries) if queries else None,
        first_hit_histogram=dict(sorted(Counter(queries).items())),
        new_queries=sum(r['newly_requested_queries'] for r in rows),
        methods={arm:dict(runs=len(rs), max_first_hit=max((r['first_exact_query'] for r in rs),default=None),
            mean_first_hit=sum(r['first_exact_query'] for r in rs)/len(rs) if rs else None)
            for arm in ('a','b') for rs in [[r for r in rows if r['arm']==arm]]})


def report(rows, manifest):
    s = summarize(rows)
    lines = ['# 此前未命中最优的贝叶斯搜索：首次命中步数', '',
        f"原16步未命中的{s['runs']}条搜索、{s['cases']}个实例，续接后全部命中完整离散网格最优。首次命中总查询数为{s['minimum_first_hit']}～{s['maximum_first_hit']}，平均{s['mean_first_hit']:.2f}。本轮新增查询{s['new_queries']}次，新增正式后端调用0。", '',
        'A为普通贝叶斯；B额外接收完整轨迹中仅0～5mm净空失败的速度。重复编号从1起算。总查询含去重初始点，30°探测单列、不计入此列；额外BO数=总查询−初始点数。', '',
        '每条从已有最长兼容检查点继续，保留固定POST、完整观测前缀、GP超参数、模型随机流和冻结归一化。若旧延长实验已命中，直接提取首次命中位置；尚未命中的逐步执行原ask/tell，选定后才读取该点反馈。枚举最优用于事后计数和本次诊断终止，正式搜索仍需独立预算/终止条件。', '',
        '| 实例 | 方法 | 重复 | k | 网格N | 初始点 | 原预算 | 维数预算 | 本轮起点 | 首次最优总查询 | 初始后BO数 | 相比原预算增加 | 本轮新增 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:(r['case'],r['arm'],r['repeat'])):
        lines.append(f"| {r['case']} | {r['arm'].upper()} | {r['repeat']+1} | {r['dimensions']} | {r['domain_size']} | {r['initial_count']} | {r['original_budget']} | {r['dimension_budget']} | {r['starting_queries']} | {r['first_exact_query']} | {r['first_exact_bo_query']} | {r['queries_beyond_original_budget']} | {r['newly_requested_queries']} |")
    lines += ['', '## 各实例首次命中总查询数', '', '| 实例 | A三次重复 | B三次重复 |', '|---|---|---|']
    for case in sorted({r['case'] for r in rows}):
        by_arm = []
        for arm in ('a','b'):
            values = {r['repeat']:r['first_exact_query'] for r in rows if r['case']==case and r['arm']==arm}
            by_arm.append('、'.join(str(values[i]) if i in values else '≤16（本轮未延长）' for i in range(3)))
        lines.append(f"| {case} | {by_arm[0]} | {by_arm[1]} |")
    lines += ['', '## 单列未具备全局参照的实例', '']
    for r in manifest['excluded']:
        lines.append(f"- {r['case']}：{r['status']}；N={r['domain_size']}。")
    lines += ['', '两个随机球→tray实例（N=1176）没有完整枚举最优参照，四个多子任务案例为已有后端配置异常，均不计入未命中或最优命中率。旧仿真/旧初始点/旧模型消融是其他协议，未混入本轮当前纯运动学续搜。', '',
        'POST已有33例、每例三次普通搜索和A/B配对搜索，均已在原预算内命中对应枚举最优，无待续搜记录。', '',
        '复现：`UV_CACHE_DIR=/tmp/franka_advice_uv_cache uv run python continue_all_cbo_misses.py --workers 10`。每次采样保存检查点，可中断恢复；同条件随机状态与采样顺序保持一致。']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    os.environ.update(_THREAD_ENV)
    manifest = prepare()
    immutable_json(args.output/'manifest.json', manifest)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(continue_one,(r,str(args.output))) for r in manifest['runs']]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            progress = dict(completed=len(rows), total=len(futures), case=row['case'], arm=row['arm'],
                repeat=row['repeat'], first_exact_query=row['first_exact_query'])
            write_json(args.output/'progress.json', progress)
            print(progress,flush=True)
    rows.sort(key=lambda r:(r['case'],r['arm'],r['repeat']))
    result = dict(complete=True, summary=summarize(rows), runs=rows, excluded=manifest['excluded'],
                  new_backend_calls=0, manifest_sha256=sha(args.output/'manifest.json'))
    write_json(args.output/'results.json',result)
    (args.output/'report_zh.md').write_text(report(rows,manifest))
    write_json(args.output/'completion.json',dict(complete=True,**summarize(rows)))
    print(result['summary'],flush=True)


if __name__ == '__main__':
    main()
