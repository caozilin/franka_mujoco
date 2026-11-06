"""Budget curves for nontrivial, exhaustive POST-first PRE instances.

Resource-policy calibration, not a new BO algorithm. Uses unchanged author
Spearmint CEI and the maintained uncensored three-model implementation.
Only queried outcomes enter ask/tell; oracle optima are never stopping rules.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_three_model_cbo import solver_outcome
from benchmark_three_model_uncensored import (
    FullTableSuccessSearch, FullTableThreeModelSearch, regenerate,
)

SOURCE = Path('analysis_results/post_then_pre_clearance_kinematic_20261009')
EXTRA = Path('analysis_results/dimension_budget_kinematic_20261009/extra')
CORRECTED = Path('analysis_results/three_model_uncensored_kinematic_20261009')
OUTPUT = Path('analysis_results/search_space_budget_kinematic_20261009')
REPORT = Path('experiment_records/2026-10-09_search_space_budget/results_zh.md')
BUDGETS = (16, 24, 32, 40)
TOLERANCES = {'exact': 0., 'near_0.1pct': .001, 'near_1pct': .01}
ARMS = ('a', 't1')


def size_bin(n):
    if n < 1:
        raise ValueError('Empty domain')
    return 'N<=16' if n <= 16 else '17<=N<=64' if n <= 64 else '65<=N<=256' if n <= 256 else 'N>256'


def optimum_and_initial(rows, initials):
    feasible = [r['velocity_rad_s'] for r in rows if r['success']]
    if not feasible:
        return None, None
    initial_set = {tuple(c) for c in initials}
    selected = [r['velocity_rad_s'] for r in rows if r['success'] and tuple(r['pre_caps_deg']) in initial_set]
    return min(feasible), min(selected, default=None)


def reached(value, optimum, tolerance):
    return value is not None and value <= optimum * (1 + tolerance) + 1e-9


def assign_split(cases):
    """Instance-level split, stratified by N; never split paired repeats."""
    groups = defaultdict(list)
    for c in cases:
        groups[c['size_bin']].append(c)
    for group in groups.values():
        ordered = sorted(group, key=lambda c: (stable_seed(20261009, 'budget_holdout', c['case']), c['case']))
        count = max(1, math.ceil(len(group) * .3)) if len(group) >= 2 else 0
        for i, c in enumerate(ordered):
            c['split'] = 'validation' if i < count else 'calibration'


def prepare(output):
    settings = dict(read(SOURCE/'manifest.json')['settings'], budget=40)
    cases, excluded = [], []
    corrected_manifest = read(CORRECTED/'manifest.json')
    corrected = {c['case']: c for c in corrected_manifest['cases']}
    roots = sorted((SOURCE/'cases').glob('*/*')) + sorted(EXTRA.glob('*/*'))
    for root in roots:
        reference = root/'pre/grid_points.json'
        if not reference.exists():
            excluded.append(dict(case='/'.join(root.parts[-2:]), reason='no_complete_reference'))
            continue
        summary = read(root/'search_summary.json')
        rows = read(reference)['points']
        design = summary['pre_design']
        if [r['pre_caps_deg'] for r in rows] != candidates(design):
            raise ValueError('Reference is not the complete frozen domain')
        optimum, initial = optimum_and_initial(rows, design['initial_caps_deg'])
        name = '/'.join(root.parts[-2:])
        if optimum is None or reached(initial, optimum, 0):
            excluded.append(dict(case=name, reason='no_feasible_reference' if optimum is None else 'initial_exact_optimum'))
            continue
        configuration = dict(summary['pre_config'], root=str((output/'oracle'/name).resolve()),
            kinematic_continue_after_table_contact=True,
            backend_observation_policy='no_table_abort; all optimizer/other hard failures retained',
            current_backend_sha256=sha('tasktol/counterfactual/runner.py'))
        configuration.pop('config_sha256', None)
        configuration['config_sha256'] = digest(configuration)
        immutable_json(Path(configuration['root'])/'base_config.json', configuration)
        checkpoints = {}
        if name in corrected:
            ref = CORRECTED/'reference'/name/'grid_points.json'
            for arm in ARMS:
                for repeat in range(3):
                    path = CORRECTED/'search'/name/f'{arm}_{repeat:03d}.json'
                    checkpoints[f'{arm}_{repeat}'] = dict(path=str(path.resolve()), sha256=sha(path))
        else:
            ref = reference
        seeds = [read(root/'pre/search'/f'a_{r:03d}.json')['config']['search_seed'] for r in range(3)]
        cases.append(dict(case=name, root=str(root.resolve()), reference=str(ref.resolve()),
            reference_sha256=sha(ref), summary_sha256=sha(root/'search_summary.json'),
            domain_size=len(rows), k=design['effective_dimensions'], initial_count=len(design['initial_caps_deg']),
            initial_caps_deg=design['initial_caps_deg'], fixed_post_caps_deg=summary['selected_post_caps_deg'],
            optimum=optimum, initial_velocity=initial,
            initial_gap_pct=None if initial is None else 100*(initial-optimum)/optimum,
            size_bin=size_bin(len(rows)), seeds=seeds, prior_checkpoints=checkpoints,
            already_corrected=name in corrected, new_stage_config=configuration))
    assign_split(cases)
    code = {p:sha(p) for p in (__file__, 'benchmark_three_model_uncensored.py',
        'benchmark_three_model_cbo.py', 'benchmark_paper_cbo_clearance_only.py',
        'benchmark_paper_cbo.py', 'benchmark_custom_layout_pre_grid.py', 'tasktol/counterfactual/runner.py')}
    manifest = dict(cases=cases, excluded=excluded, settings=settings, code_sha256=code,
        budgets=list(BUDGETS), tolerances=TOLERANCES, arms=list(ARMS),
        selection='All complete current POST-first PRE grids; exclude initial exact optima',
        normalization='unchanged frozen common initial anchors', physics_steps=0,
        calibration_target='95% eligible-run hit rate at 0.1% velocity gap; exact and 1% also reported',
        split='fixed hash rank within prespecified N bins; 30% instance holdout rounded up',
        stopping='min(40,N), independent of oracle optimum; all budgets are prefixes of one trace',
        near_denominator='separately exclude initial points already within each tolerance',
        scope='Current 81 exhaustive instances only; no older/different POST, grids or simulation mixtures')
    immutable_json(output/'manifest.json', manifest)
    return manifest


def collect_reference(output, manifest, workers):
    rows_by_case, jobs = {}, []
    for c in manifest['cases']:
        if sha(c['reference']) != c['reference_sha256']:
            raise ValueError('Changed source reference')
        rows_by_case[c['case']] = []
        for p in read(c['reference'])['points']:
            if not c['already_corrected'] and p['reason']=='robot_table_collision' and not p['trajectory_complete']:
                jobs.append((c,p))
                rows_by_case[c['case']].append(None)
            else:
                if sha(p['raw_trial_path']) != p['raw_trial_sha256']:
                    raise ValueError('Changed source trajectory')
                value = p if 'solver_pass' in p else solver_outcome(p, read(p['raw_trial_path']))
                rows_by_case[c['case']].append(value)
    regenerated = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(regenerate, job) for job in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            name, caps, value = f.result()
            regenerated[name,caps] = value
            if i%10==0 or i==len(jobs):
                print(f'reference {i}/{len(jobs)}', flush=True)
    for c in manifest['cases']:
        old = read(c['reference'])['points']
        rows = [p if p is not None else regenerated[c['case'],tuple(o['pre_caps_deg'])]
                for p,o in zip(rows_by_case[c['case']],old)]
        if [(r['success'],r['velocity_rad_s']) for r in rows] != [(r['success'],r['velocity_rad_s']) for r in old]:
            raise ValueError('Full table observations changed qualified reference')
        immutable_json(output/'reference'/c['case']/'grid_points.json', dict(points=rows))
    write_json(output/'reference_completion.json', dict(complete=True, regenerated_points=len(jobs)))


def search_one(job):
    output, case, arm, repeat, manifest = job
    output = Path(output)
    reference = output/'reference'/case['case']/'grid_points.json'
    rows = read(reference)['points']
    seed = case['seeds'][repeat]
    config = dict(case=case['case'], arm=arm, repeat=repeat, seed=seed,
        settings=manifest['settings'], code_sha256=manifest['code_sha256'],
        reference_sha256=sha(reference), initial_caps_deg=case['initial_caps_deg'])
    target = output/'search'/case['case']/f'{arm}_{repeat:03d}.json'
    state, elapsed, source_state = None, 0., None
    prior = case['prior_checkpoints'].get(f'{arm}_{repeat}')
    if prior:
        if sha(prior['path']) != prior['sha256']:
            raise ValueError('Changed original search')
        saved = read(prior['path'])
        source_state = unpack(saved['state'])
        if saved['config']['seed'] != seed:
            raise ValueError('Changed paired seed')
        state, elapsed = deepcopy(source_state), saved['compute_seconds']
    if target.exists():
        saved = read(target)
        if saved['config_sha256'] != digest(config):
            raise ValueError('Changed budget checkpoint')
        state, elapsed = unpack(saved['state']), saved['compute_seconds']
    cls = FullTableThreeModelSearch if arm=='t1' else FullTableSuccessSearch
    settings = manifest['settings']
    search = cls([r['pre_caps_deg'] for r in rows], seed, retain=arm=='t1',
        initial_caps=case['initial_caps_deg'], state=state, cache=Path(settings['cache']),
        burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'])
    while len(search.state['observations']) < min(40,len(rows)):
        start = time.monotonic()
        index = search.ask()
        row = rows[index]
        search.tell_outcome(index, row)
        search.state['observations'][-1].update({k:row[k] for k in (
            'post_caps_deg', 'reason', 'raw_trial_path', 'raw_trial_sha256')})
        elapsed += time.monotonic()-start
        write_json(target, dict(config=config, config_sha256=digest(config), compute_seconds=elapsed,
            state=pack(search.state)))
    obs = search.state['observations']
    if source_state and obs[:len(source_state['observations'])] != source_state['observations']:
        raise ValueError('Continuation changed original 16-query prefix')
    if [o['pre_caps_deg'] for o in obs[:case['initial_count']]] != case['initial_caps_deg']:
        raise ValueError('Initial sequence changed')
    if len({o['index'] for o in obs}) != len(obs):
        raise ValueError('Duplicate query')
    write_json(target, dict(config=config, config_sha256=digest(config), compute_seconds=elapsed,
        state=pack(search.state)))
    return dict(case=case['case'], arm=arm, repeat=repeat, queries=len(obs))


def score_prefix(obs, optimum, budget):
    prefix = obs[:budget]
    best = min((o['velocity_rad_s'] for o in prefix if o['success']), default=None)
    return dict(queries=len(prefix), best_velocity=best,
        gap_pct=None if best is None else 100*(best-optimum)/optimum,
        hits={name:reached(best,optimum,tol) for name,tol in TOLERANCES.items()})


def summarize(runs, cases, split, bucket, arm, budget, metric):
    eligible = {c['case'] for c in cases if c['split']==split and c['size_bin']==bucket and
        not reached(c['initial_velocity'],c['optimum'],TOLERANCES[metric])}
    selected = [r for r in runs if r['case'] in eligible and r['arm']==arm]
    hits = sum(r['scores'][str(budget)]['hits'][metric] for r in selected)
    gaps = [r['scores'][str(budget)]['gap_pct'] for r in selected]
    finite = [g for g in gaps if g is not None]
    return dict(instances=len(eligible), runs=len(selected), hits=hits,
        hit_rate=hits/len(selected) if selected else None,
        mean_gap_pct=sum(finite)/len(finite) if finite else None, infeasible_runs=sum(g is None for g in gaps))


def choose_budget(values, target=.95):
    return next((budget for budget, rate in values if rate is not None and rate >= target), None)


def analyze(output, manifest):
    runs=[]
    for c in manifest['cases']:
        for arm in ARMS:
            for repeat in range(3):
                path=output/'search'/c['case']/f'{arm}_{repeat:03d}.json'
                saved=read(path)
                if saved['config_sha256'] != digest(saved['config']):
                    raise ValueError('Invalid checkpoint fingerprint')
                obs=unpack(saved['state'])['observations']
                runs.append(dict(case=c['case'],arm=arm,repeat=repeat,
                    first_hits={name:next((i+1 for i,o in enumerate(obs) if o['success'] and
                        reached(o['velocity_rad_s'],c['optimum'],tol)),None) for name,tol in TOLERANCES.items()},
                    scores={str(b):score_prefix(obs,c['optimum'],min(b,c['domain_size'])) for b in BUDGETS}))
    curves=[]
    rules=[]
    buckets=('N<=16','17<=N<=64','65<=N<=256','N>256')
    for arm in ARMS:
        for bucket in buckets:
            for metric in TOLERANCES:
                for split in ('calibration','validation'):
                    for budget in BUDGETS:
                        curves.append(dict(arm=arm,size_bin=bucket,metric=metric,split=split,budget=budget,
                            **summarize(runs,manifest['cases'],split,bucket,arm,budget,metric)))
            values=[(r['budget'],r['hit_rate']) for r in curves if r['arm']==arm and
                r['size_bin']==bucket and r['metric']=='near_0.1pct' and r['split']=='calibration']
            chosen=choose_budget(values)
            rules.append(dict(arm=arm,size_bin=bucket,chosen_budget=chosen,
                validation=None if chosen is None else summarize(runs,manifest['cases'],'validation',bucket,arm,chosen,'near_0.1pct')))
    analysis=dict(complete=True,cases=manifest['cases'],runs=runs,curves=curves,rules=rules,
        counts=dict(cases=len(manifest['cases']), runs=len(runs),
            excluded=Counter(c['reason'] for c in manifest['excluded']),
            split=Counter(c['split'] for c in manifest['cases']),
            size_bins=Counter(c['size_bin'] for c in manifest['cases'])))
    write_json(output/'analysis.json',analysis)
    lines=['# 搜索空间大小与预算：排除初始精确最优', '',
        f"共{len(manifest['cases'])}个实例，普通BO(A)与完整三模型(T1)各3次重复。",
        '固定POST、5°完整网格、初始点、作者先验、归一化及随机流。所有搜索运行到min(N,40)，16/24/32/40为同一轨迹的前缀，不以枚举最优提前终止。', '',
        '精确最优采用1e-9 rad/s数值容差；近最优分别为0.1%与1%。每项命中统计分别排除初始点已达标的实例，因此各列分母可能不同。重复不等于独立实例。', '',
        '| 方法 | N分层 | 数据集 | 判据 | 实例数 | 16次 | 24次 | 32次 | 40次 |',
        '|---|---|---|---|---:|---|---|---|---|']
    for arm in ARMS:
        for bucket in buckets:
            for split in ('calibration','validation'):
                for metric in TOLERANCES:
                    rows=[r for r in curves if (r['arm'],r['size_bin'],r['split'],r['metric'])==(arm,bucket,split,metric)]
                    vals=['—' if not r['runs'] else f"{r['hits']}/{r['runs']} ({100*r['hit_rate']:.1f}%)" for r in rows]
                    lines.append(f"| {arm.upper()} | {bucket} | {split} | {metric} | {rows[0]['instances']} | "+' | '.join(vals)+' |')
    lines += ['', '## 预设95%近最优率的预算规则', '',
        '只用制定集选择达到0.1%近最优率≥95%的最小测试预算，留出集不参与调整。未达标不强行给出预算。该规则为项目资源配置，不是新增BO算法或理论保证。', '',
        '| 方法 | N分层 | 制定集选中预算 | 留出验证 |', '|---|---|---:|---|']
    for r in rules:
        v=r['validation']
        value='—' if not v or not v['runs'] else f"{v['hits']}/{v['runs']} ({100*v['hit_rate']:.1f}%)"
        lines.append(f"| {r['arm'].upper()} | {r['size_bin']} | {r['chosen_budget'] or '40内未达标/样本不足'} | {value} |")
    lines += ['', '## 实例与首次命中', '',
        '| 实例 | N | k | 初始点 | 初始误差% | 分组 | A精确/0.1%首次命中 | T1精确/0.1%首次命中 |',
        '|---|---:|---:|---:|---:|---|---|---|']
    for c in manifest['cases']:
        cells=[]
        for arm in ARMS:
            rs=[r for r in runs if r['case']==c['case'] and r['arm']==arm]
            cells.append('、'.join(f"{r['first_hits']['exact'] or '未命中'}/{r['first_hits']['near_0.1pct'] or '未命中'}" for r in rs))
        gap='无可行初始点' if c['initial_gap_pct'] is None else f"{c['initial_gap_pct']:.6f}"
        lines.append(f"| {c['case']} | {c['domain_size']} | {c['k']} | {c['initial_count']} | {gap} | {c['split']} | {' | '.join(cells)} |")
    lines += ['', f"数据：`{output.resolve()}`。每次采样原子保存完整检查点，可中断恢复；仅旧接触截断点复用统一正式FK后端补全，其余不重新模拟。",
        'N较大的完整参照少，不能从小样本外推到任意大网格；初始点筛选使本实验是非平凡实例条件下的评估，不能替代自然任务分布的整体命中率。',
        '算法依据：Gelbart et al., Bayesian Optimization with Unknown Constraints (UAI 2014)，https://arxiv.org/abs/1403.5607；沿用仓库固定Spearmint作者实现，未修改GP/CEI。', '']
    # Text artifacts use apply_patch through the normal editing workflow.
    write_json(output/'report_payload.json',dict(markdown='\n'.join(lines)))
    write_json(output/'completion.json',dict(complete=True,searches=len(runs)))
    return analysis


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('workers must be positive')
    os.environ.update(_THREAD_ENV)
    manifest=read(args.output/'manifest.json') if args.analyze_only else prepare(args.output)
    print(f"selected {len(manifest['cases'])} instances; splits={Counter(c['split'] for c in manifest['cases'])}",flush=True)
    if args.prepare_only:
        return
    if not args.analyze_only:
        collect_reference(args.output,manifest,args.workers)
        jobs=[(str(args.output),c,a,r,manifest) for c in manifest['cases'] for a in ARMS for r in range(3)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(search_one,j) for j in jobs]
            for i,f in enumerate(as_completed(futures),1):
                result=f.result()
                print(f"search {i}/{len(jobs)} {result}",flush=True)
    analyze(args.output,manifest)


if __name__=='__main__':
    main()
