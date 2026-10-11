"""Audit saved exhaustive grids; never run a planner or simulation.

An optimum is velocity-minimal among successful points of the saved grid.
The maximum is the componentwise maximum of the *enumerated* domain.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess

VELOCITY_TOL = 1e-9
ANGLE_TOL = 1e-8


def read(path):
    return json.loads(Path(path).read_text())


def coordinate(values):
    # Preserve legacy 1.7e-11-degree grid levels for coverage validation.
    # Count physically meaningful changed dimensions with ANGLE_TOL below.
    return tuple(round(float(v), 12) for v in values)


def evaluate(points, levels, expected_count=None):
    """Validate Cartesian coverage before interpreting any optimum."""
    levels = [sorted(set(coordinate(axis))) for axis in levels]
    expected = set(itertools.product(*levels))
    observed = [coordinate(p['caps']) for p in points]
    if expected_count is not None and expected_count != len(expected):
        raise ValueError('Declared count disagrees with Cartesian domain')
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError('Incomplete or duplicate Cartesian grid')
    if any(p.get('runtime_error') for p in points):
        raise ValueError('Unresolved runtime error')
    maximum = tuple(max(axis) for axis in levels)
    k = sum(max(axis)-min(axis) > ANGLE_TOL for axis in levels)
    valid = [p for p in points if p['success'] and p['velocity'] is not None
             and math.isfinite(p['velocity'])]
    if any(p['success'] and p not in valid for p in points):
        raise ValueError('Successful point lacks a finite velocity')
    result = dict(maximum_deg=maximum, dimensions=k, grid_size=len(points),
                  successful_points=len(valid), has_optimum=bool(valid))
    if not valid:
        return result
    best = min(p['velocity'] for p in valid)
    optima = [p for p in valid if abs(p['velocity'] - best) <= VELOCITY_TOL]

    def changes(p):
        return sum(abs(a-b) > ANGLE_TOL for a, b in zip(coordinate(p['caps']), maximum))

    changed = [changes(p) for p in optima]
    axis = [p for p in valid if changes(p) <= 1]
    axis_best = min((p['velocity'] for p in axis), default=None)
    result.update(best_velocity_rad_s=best, optimal_caps_deg=[p['caps'] for p in optima],
                  optimal_changed_dimensions=changed, minimum_changed_dimensions=min(changed),
                  maximum_is_optimal=0 in changed, any_optimum_exactly_one=1 in changed,
                  any_optimum_at_most_one=min(changed) <= 1,
                  axis_best_velocity_rad_s=axis_best,
                  axis_relative_gap=None if axis_best is None else (axis_best-best)/best,
                  axis_within_one_percent=axis_best is not None and axis_best <= best*1.01+VELOCITY_TOL)
    return result


def summarize(rows):
    feasible = [r for r in rows if r['has_optimum']]
    n = len(feasible)
    fields = ['maximum_is_optimal', 'any_optimum_exactly_one',
              'any_optimum_at_most_one', 'axis_within_one_percent']
    return dict(total=len(rows), feasible=n, no_success=len(rows)-n,
                counts={f: sum(r[f] for r in feasible) for f in fields},
                percentages={f: 100*sum(r[f] for r in feasible)/n if n else None for f in fields},
                minimum_changes_histogram=dict(sorted(Counter(r['minimum_changed_dimensions'] for r in feasible).items())),
                dimensions_histogram=dict(sorted(Counter(r['dimensions'] for r in rows).items())))


def modern(path):
    d = read(path)
    wrapper = d.get('grid_config', {})
    cfg = d.get('config', wrapper.get('config', wrapper))
    if not cfg:
        name = 'grid_config.json' if (path.parent/'grid_config.json').exists() else 'base_config.json'
        cfg = read(path.parent/name)
    design = d.get('design', wrapper.get('design'))
    if design is None:
        design = read(path.parent/'initial_design.json') if (path.parent/'initial_design.json').exists() else cfg
    stage = cfg.get('search_stage', 'pregrasp')
    key = 'post_caps_deg' if stage == 'postgrasp' else 'pre_caps_deg'
    case = cfg['case']
    case_id = cfg.get('case_id') or f"{case['task_id']}/{case.get('layout_name') or 'seed_'+str(case['seed']).zfill(3)}"
    mode = cfg.get('execution_mode', 'simulation')
    group = ('current_kinematic_' if mode == 'kinematic' else 'historical_simulation_') + stage
    points = [dict(caps=p[key], success=p['success'], velocity=p.get('velocity_rad_s'),
                   runtime_error=p.get('runtime_error', False)) for p in d['points']]
    result = evaluate(points, design['levels_deg'], design.get('grid_point_count'))
    result.update(case_id=case_id, task_id=case['task_id'], stage=stage, group=group,
                  source=str(path.resolve()), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  canonical_source=str(Path(d.get('source_grid', path)).resolve()),
                  fixed_other_caps_deg=cfg.get('fixed_pre_caps_deg' if stage == 'postgrasp' else 'fixed_post_caps_deg', cfg.get('post_caps_deg')),
                  scope='six_signed_directions', points=points)
    return result


def legacy(path):
    d = read(path)
    symmetric = 'candidates' in d
    if symmetric:
        points = [dict(caps=p['pre_tolerance_caps_deg_xyz'], success=p['success'],
                       velocity=(p.get('metrics') or {}).get('overall', {}).get('mean_joint_velocity_rad_s'))
                  for p in d['candidates']]
        if not points:
            raise ValueError('No enumeration: baseline failed before grid construction')
        task = d['dataset_task_id']
        instance = 'seed_'+str(d['seed']).zfill(3)
        count = d['candidate_count']
        group = path.parents[2].name
        scope = 'three_symmetric_axes_legacy'
        levels = [sorted({p['caps'][i] for p in points}) for i in range(3)]
        if 'grid_deg' in d:
            levels = [d['grid_deg'] if active else [0] for active in d['pre_rotation_mask']]
    else:
        key = 'pre_bounds_deg' if 'pre_bounds_deg' in d['points'][0] else 'pre_tolerance_bounds_deg'
        points = [dict(caps=p[key], success=p['success'], velocity=p.get('mean_joint_velocity_rad_s')) for p in d['points']]
        task = d.get('task_id', 'geometry_region_cylinder_upright')
        instance = d.get('layout', d.get('case_name', 'layout_01'))
        count = math.prod(d.get('grid_shape', d.get('shape')))
        levels = [sorted({p['caps'][i] for p in points}) for i in range(6)]
        if 'caps_deg' in d:
            for axis, values in zip(d['direction_indices'], d['caps_deg']):
                levels[axis] = values
        elif 'x_reductions_deg' in d:
            for axis, reductions in zip(d['axes'], [d['x_reductions_deg'], d['y_reductions_deg']]):
                levels[axis] = [d['initial_bounds_deg'][axis]-r for r in reductions]
        group = 'legacy_selected_two_axes'
        scope = 'selected_two_signed_axes'
    result = evaluate(points, levels, count)
    result.update(case_id=f'{task}/{instance}', task_id=task, stage='pregrasp', group=group,
                  source=str(path.resolve()), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), scope=scope)
    return result


def matching_copy(a, b):
    """Rich reference exports preserve feasibility/velocity; verify, not assume."""
    ap = {coordinate(p['caps']): p for p in a['points']}
    bp = {coordinate(p['caps']): p for p in b['points']}
    if ap.keys() != bp.keys() or a['case_id'] != b['case_id'] or a['stage'] != b['stage']:
        return False
    for key, p in ap.items():
        q = bp[key]
        if p['success'] != q['success']:
            return False
        if p['success'] and abs(p['velocity']-q['velocity']) > VELOCITY_TOL:
            return False
    return True


def run(root):
    paths = subprocess.check_output(['rg', '--files', 'analysis_results', 'benchmark_results', '-g', '*.json'], cwd=root, text=True).splitlines()
    selected = []
    old_roots = {'pre_tolerance_grid_delta_q_20x3', 'pre_tolerance_adaptive_grid_delta_q_20x3', 'pre_tolerance_normal_flow_delta_q_20x3'}
    for name in sorted(paths):
        p = Path(name)
        if p.name == 'grid_points.json' or p.name == 'grid.json':
            selected.append((root/p, p.name == 'grid_points.json'))
        elif p.name == 'result.json' and len(p.parts) == 5 and p.parts[1] in old_roots:
            selected.append((root/p, False))
        elif p.name == 'summary.json' and (p.parts[1] == 'coupled_pre_grids_20260927' or p.parts[1].startswith('lying_cylinder_layout01_pre_grid_')):
            selected.append((root/p, False))
    rows, excluded, copies = [], [], []
    originals = {}
    protocol_copies = defaultdict(list)
    for path, is_modern in selected:
        try:
            row = modern(path) if is_modern else legacy(path)
        except (ValueError, KeyError, IndexError) as error:
            excluded.append(dict(source=str(path), reason=str(error)))
            continue
        if is_modern:
            origin = row['canonical_source']
            if origin in originals:
                previous = originals[origin]
                if not matching_copy(previous, row):
                    raise ValueError(f'Conflicting reference copy: {path}')
                copies.append(dict(source=row['source'], canonical_source=origin))
                continue
            context = (row['group'], row['case_id'], tuple(row['maximum_deg']),
                       tuple(row['fixed_other_caps_deg'] or []))
            previous = next((p for p in protocol_copies[context] if matching_copy(p, row)), None)
            if previous is not None:
                copies.append(dict(source=row['source'], canonical_source=previous['source']))
                originals[origin] = previous
                continue
            originals[origin] = row
            protocol_copies[context].append(row)
        rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    modern_pre = [r for r in rows if r['scope'] == 'six_signed_directions' and r['stage'] == 'pregrasp']
    latest = {}
    # Current pure-FK takes precedence over historical physical replay of the same scene.
    for row in sorted(modern_pre, key=lambda r: (r['group'].startswith('current'), r['source'])):
        latest[row['case_id']] = row
    groups['unique_modern_pre_latest_per_instance'] = list(latest.values())
    output = dict(velocity_tie_tolerance_rad_s=VELOCITY_TOL, angle_change_tolerance_deg=ANGLE_TOL,
                  scanned_grid_files=len(selected),
                  distinct_grids=len(rows), duplicate_exports=len(copies), excluded=excluded, copies=copies,
                  summaries={g: dict(all=summarize(rs), multidimensional=summarize([r for r in rs if r['dimensions'] >= 2]),
                                    by_task={t: summarize([r for r in rs if r['task_id'] == t]) for t in sorted({r['task_id'] for r in rs})})
                             for g, rs in groups.items()},
                  unique_latest_sources={key: row['source'] for key, row in sorted(latest.items())},
                  cases=[{k: v for k, v in r.items() if k != 'points'} for r in rows])
    return output


def report(data):
    latest = data['summaries']['unique_modern_pre_latest_per_instance']['all']
    current = data['summaries']['current_kinematic_pregrasp']
    ca, cm = current['all'], current['multidimensional']
    labels = {'historical_simulation_pregrasp': '旧5°仿真 PRE，固定POST30°',
              'current_kinematic_pregrasp': '当前5°纯运动学 PRE，先选POST',
              'current_kinematic_postgrasp': '当前5°纯运动学 POST，PRE全0',
              'legacy_selected_two_axes': '旧2°选定两轴网格',
              'pre_tolerance_grid_delta_q_20x3': '旧三轴对称固定网格（最高45°）',
              'pre_tolerance_adaptive_grid_delta_q_20x3': '旧三轴自适应网格',
              'pre_tolerance_normal_flow_delta_q_20x3': '旧三轴normal-flow网格',
              'unique_modern_pre_latest_per_instance': '六维PRE逐实例去重，优先当前记录'}
    lines = ['# 最大容差盒单维变化的最优解覆盖率', '',
             f"六维方向容差的完整枚举共覆盖 {latest['total']} 个不同seed/自定义实例；其中 {latest['feasible']} 个有成功组合，{latest['no_success']} 个无成功组合。逐实例优先当前纯运动学记录，恰好一维变化可达到最优的比例为 {latest['counts']['any_optimum_exactly_one']}/{latest['feasible']} = {latest['percentages']['any_optimum_exactly_one']:.1f}%；最大盒本身最优占 {latest['percentages']['maximum_is_optimal']:.1f}%，二者合计 {latest['percentages']['any_optimum_at_most_one']:.1f}%。", '',
             f"当前纯运动学PRE的{ca['feasible']}例中，恰好一维{ca['counts']['any_optimum_exactly_one']}例、最大盒最优{ca['counts']['maximum_is_optimal']}例，合计{ca['counts']['any_optimum_at_most_one']}例（{ca['percentages']['any_optimum_at_most_one']:.2f}%）。仅考虑至少两维的{cm['feasible']}例，单维变化覆盖精确最优{cm['counts']['any_optimum_exactly_one']}例，加最大盒共{cm['counts']['any_optimum_at_most_one']}例（{cm['percentages']['any_optimum_at_most_one']:.2f}%）；但单维扫描达到1%以内误差的有{cm['counts']['axis_within_one_percent']}例（{cm['percentages']['axis_within_one_percent']:.2f}%）。", '',
             f"结论：最大盒附近单维扫描适合作为低成本初始探测，不能替代联合搜索。当前多维实例中{cm['feasible']-cm['counts']['any_optimum_at_most_one']}/{cm['feasible']}需要联合改变至少两维才能达到精确最优。", '',
             '只读取保存的完整笛卡尔积枚举，不运行实验。最优：成功组合中全局速度指标最小；并列误差阈值为 1e-9 rad/s。最大值取实际枚举域的逐维上限，不取原始释放峰值或统一30°。', '',
             '“恰好一维”表示并列最优中存在仅一维与最大盒不同的组合；“至多一维”还包含最大盒本身最优。角度变化按1e-8°数值容差判定。失败组合即使留有轨迹指标也不参与最优解比较。无成功组合不计入比例分母。', '',
             '| 数据组 | 完整网格 | 有最优解 | 无成功 | 最大盒最优 | 恰好一维 | 至多一维 | 单维扫描达到1%误差 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for group, info in data['summaries'].items():
        for label, key in [('', 'all'), ('（至少两维）', 'multidimensional')]:
            s = info[key]
            def rate(field):
                return f"{s['counts'][field]}/{s['feasible']} ({s['percentages'][field]:.2f}%)" if s['feasible'] else '—'
            lines.append(f"| {labels[group]}{label} | {s['total']} | {s['feasible']} | {s['no_success']} | {rate('maximum_is_optimal')} | {rate('any_optimum_exactly_one')} | {rate('any_optimum_at_most_one')} | {rate('axis_within_one_percent')} |")
    lines += ['', '## 当前纯运动学 PRE 分任务', '', '| 任务 | 可比较实例 | 最大盒最优 | 恰好一维 | 至多一维 | 至少两维必须同时改变 |', '|---|---:|---:|---:|---:|---:|']
    for task, s in data['summaries']['current_kinematic_pregrasp']['by_task'].items():
        c = s['counts']; n = s['feasible']
        lines.append(f"| {task} | {n} | {c['maximum_is_optimal']} | {c['any_optimum_exactly_one']} | {c['any_optimum_at_most_one']} | {n-c['any_optimum_at_most_one']} |")
    lines += ['', '## 全部六维 PRE 逐实例去重，分任务', '',
              '| 任务 | 实例数 | 无成功 | 恰好一维/有最优解 | 至多一维/有最优解 |',
              '|---|---:|---:|---:|---:|']
    for task, s in data['summaries']['unique_modern_pre_latest_per_instance']['by_task'].items():
        c = s['counts']; n = s['feasible']
        lines.append(f"| {task} | {s['total']} | {s['no_success']} | {c['any_optimum_exactly_one']}/{n} | {c['any_optimum_at_most_one']}/{n} |")
    lines += ['', '## 范围与复现', '',
              f"扫描 {data['scanned_grid_files']} 个候选枚举文件，保留 {data['distinct_grids']} 个不同协议网格；去除 {data['duplicate_exports']} 份导出副本，排除 {len(data['excluded'])} 份不完整/无枚举记录。副本逐点核对成功标签和成功速度，速度差不能超过1e-9 rad/s。", '',
              '同一seed在旧仿真和当前纯运动学、不同固定POST或不同分度值下不是同一个函数，故主表分组。unique_modern_pre_latest_per_instance 每个任务/seed或自定义布局只计一次，优先当前纯运动学，否则采用原始5°仿真枚举；此汇总混合后端，仅作已有案例覆盖率描述。', '',
              '更早三轴对称网格、选定两轴网格单列，不与当前六个正负方向混合。三轴早期网格可能达到45°，不用于当前30°规则的结论。旧自适应网格按保存的candidate_count与完整笛卡尔积核对。', '',
              '这些最优解仅限保存的离散搜索盒。枚举盒来自30°探测的释放量，部分探测未完成；本统计不证明盒外不存在更优解。已有seed曾优先选择失败/退化案例，也不代表全部训练数据的随机总体。', '',
              '复现：`UV_CACHE_DIR=/tmp/franka_advice_uv_cache uv run python analyze_optimum_single_axis.py`。详细JSON包含每个网格最大盒、全部并列最优、改变维数、单维扫描最优速度和原始文件SHA256。']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('analysis_results/optimum_single_axis_20261009'))
    args = parser.parse_args()
    result = run(Path.cwd())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (args.output/'report_zh.md').write_text(report(result))
    print(json.dumps({g: x['all'] for g, x in result['summaries'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
