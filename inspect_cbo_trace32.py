"""Continue an immutable cached FK search (default 32) and export every step."""
from copy import deepcopy
from pathlib import Path
import argparse

from tasktol.data.annotation_io import write_json
from analyze_paper_cbo import score_run
from benchmark_paper_cbo import pack, unpack
from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch
from benchmark_post_then_pre_clearance import immutable_json, observe, trial_file
from benchmark_stage_joint_search import candidates, digest, read, sha


def continue_trace(checkpoint, case_root, output, budget=32):
    saved=read(checkpoint)
    if saved['config_sha256']!=digest(saved['config']):
        raise ValueError('Changed source checkpoint')
    summary=read(case_root/'search_summary.json')
    design,config=summary['pre_design'],summary['pre_config']
    domain=candidates(design)
    prefix=unpack(saved['state'])
    original_config=saved['config']
    if 'original_config' in original_config:
        # Resume this inspector's own checkpoint without restarting its models.
        original_config=original_config['original_config']
    if 'settings' not in original_config:
        # A dimension-budget continuation points back to the original model
        # settings via its immutable source experiment, not a new RNG seed.
        source=Path('analysis_results/post_then_pre_clearance_kinematic_20261009')/'cases'/config['case_id']/'pre/search'/checkpoint.name
        original=read(source)
        if original_config['source_checkpoint_sha256']!=sha(source):
            raise ValueError('Wrong original settings')
        original_config=original['config']
    settings=original_config['settings']
    target=min(budget,len(domain))
    if target<len(prefix['observations']):
        raise ValueError('Cannot truncate source checkpoint')
    pinned=dict(source_checkpoint=str(checkpoint.resolve()),source_sha256=sha(checkpoint),
        summary_sha256=sha(case_root/'search_summary.json'), budget=budget,
        code_sha256={p:sha(p) for p in (__file__,'benchmark_paper_cbo.py','benchmark_paper_cbo_clearance_only.py')},
        original_config=original_config)
    immutable_json(output/'manifest.json',pinned)
    state=deepcopy(prefix)
    path=output/'search.json'
    if path.exists():
        record=read(path)
        if record['config_sha256']!=digest(pinned):
            raise ValueError('Changed continuation')
        state=unpack(record['state'])
    search=ClearanceOnlySearch(domain,original_config['search_seed'],retain=original_config['arm']=='b',
        reburn=False,cache=Path(settings['cache']),initial_caps=design['initial_caps_deg'],
        objective_normalization='initial_feasible',burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'],state=state)
    while len(search.state['observations'])<target:
        i=search.ask()
        if not trial_file(config,domain[i]).exists():
            raise ValueError('Inspection requires cached outcomes; no new backend calls')
        row=observe(config,domain[i])
        search.tell_outcome(i,row)
        search.state['observations'][-1].update(row)
        write_json(path,dict(config=pinned,config_sha256=digest(pinned),state=pack(search.state)))
    if search.state['observations'][:len(prefix['observations'])]!=prefix['observations'] or search.state['objective_normalization']!=prefix['objective_normalization']:
        raise ValueError('Prefix or normalization changed')
    for o in search.state['observations']:
        if o['post_caps_deg']!=summary['selected_post_caps_deg'] or sha(o['raw_trial_path'])!=o['raw_trial_sha256']:
            raise ValueError('Changed POST or raw trial')
    write_json(path,dict(config=pinned,config_sha256=digest(pinned),state=pack(search.state)))
    # Full reference is for AFTER-search inspection only.
    reference=read(case_root/'pre/grid_points.json')
    if [r['pre_caps_deg'] for r in reference['points']]!=domain:
        raise ValueError('Incomplete truth grid')
    feasible=[r for r in reference['points'] if r['success']]
    optimum=min(r['velocity_rad_s'] for r in feasible)
    best_rows=[r for r in feasible if abs(r['velocity_rad_s']-optimum)<=1e-9]
    observations=search.state['observations']
    result=dict(case=config['case_id'],arm=original_config['arm'],repeat=original_config['repeat'],
        search_seed=original_config['search_seed'],initial_count=len(design['initial_caps_deg']),
        domain_size=len(domain),feasible_count=len(feasible),selected_post_caps_deg=summary['selected_post_caps_deg'],
        initial_design=design,normalization=search.state['objective_normalization'],
        optimum=optimum,optimum_points=best_rows,scores={str(b):score_run(observations,optimum,b,len(domain)) for b in (16,target)},
        observations=observations,diagnostics=search.state['diagnostics'],new_backend_calls=0)
    write_json(output/'trace.json',result)
    lines=[f'# PRE {len(observations)}查询逐点记录','',f"实例：{result['case']}；方法{result['arm'].upper()}，重复{result['repeat']}（0起算），搜索随机种子{result['search_seed']}。",
        f"固定POST六维上限°：{result['selected_post_caps_deg']}。候选{len(domain)}个，合格{len(feasible)}个，网格最优速度{optimum:.12f} rad/s。",
        '坐标顺序Rx−、Rx+、Ry−、Ry+、Rz−、Rz+，数值是上限而非释放削减量。标注合格还要求5mm净空。',
        f"初始点{result['initial_count']}个；延长来自原检查点，不重置GP、随机流或归一化；新增正式后端调用0。",
        '', '| 查询 | 阶段 | PRE六维上限° | 结果 | 完整轨迹原始速度rad/s | 净空mm | 当时最好合格速度 | 最优差距% |',
        '|---:|---|---|---|---:|---:|---:|---:|']
    best=None
    for j,o in enumerate(observations,1):
        if o['success']:best=min(best,o['velocity_rad_s']) if best is not None else o['velocity_rad_s']
        v=o['observed_velocity_rad_s'] if o['trajectory_complete'] else None
        minimum=o['minimum_clearance_m']
        lines.append(f"| {j} | {'初始' if j<=result['initial_count'] else 'BO'} | {o['pre_caps_deg']} | {'合格' if o['success'] else o['reason']} | "
            + (f'{v:.9f}' if v is not None else '—') + ' | ' + (f'{minimum*1000:.3f}' if minimum is not None else '—')
            + ' | ' + (f'{best:.9f}' if best is not None else '—') + ' | ' + (f'{(best-optimum)/optimum*100:.6f}' if best is not None else '—')+' |')
    lines+=['','失败点的原始速度不作为合格incumbent；A忽略其目标观测，B只接收完整且仅净空失败的速度。未完成轨迹速度留空。',
        '', '## 真值最优盒', '']
    lines += [f"- {r['pre_caps_deg']}，净空{r['minimum_clearance_m']*1000:.6f} mm。" for r in best_rows]
    lines += ['',f"最终评分：{result['scores'][str(target)]}。"]
    (output/'report_zh.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--case-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--budget',type=int,default=32)
    a=p.parse_args()
    r=continue_trace(a.checkpoint,a.case_root,a.output,budget=a.budget)
    print({k:r[k] for k in ('case','arm','repeat','scores','optimum')},flush=True)
