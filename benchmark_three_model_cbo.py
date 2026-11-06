"""Basic independent solver/velocity/clearance CBO, on cached official FK trials.

Uses the pinned Spearmint GP, classifier, hyperparameter sampling and EI.
This is an ask/tell experiment, not an execution backend. Missing/censored
contact outcomes are not invented as complete solver or distance observations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import time

import numpy as np
from scipy.stats import norm

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_paper_cbo import environment_manifest, load_author, pack, stable_seed, unpack
from benchmark_paper_cbo_ablation import feasible_target_ei, validate_outcome
from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch, clearance_only, objective_rows
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import candidates, digest, read, sha

SOURCE = Path('analysis_results/post_then_pre_clearance_kinematic_20261009')
OUTPUT = Path('analysis_results/three_model_cbo_kinematic_20261009')
ARMS = ('t0', 't1')


def solver_outcome(row, raw):
    validate_outcome(row['success'], row)
    rollout = raw['rollout']
    if rollout['execution_mode'] != 'kinematic' or rollout['physics_steps'] != 0:
        raise ValueError('Requires the maintained pure-FK backend')
    evaluation = rollout['counterfactual_result']['evaluation']
    if row['trajectory_complete']:
        if evaluation['optimizer_feasible'] is not True or not evaluation['trajectory_complete']:
            raise ValueError('Complete row disagrees with solver state')
        if row['other_pass'] is not True:
            raise ValueError('Additional acceptance constraint needs a separate model')
        label, provenance = True, 'complete_solver_success'
    elif row['reason'] == 'optimizer_failure' and evaluation['optimizer_feasible'] is False:
        label, provenance = False, 'explicit_optimizer_failure'
    elif row['reason'] == 'robot_self_collision':
        # K denotes a complete admissible kinematic trajectory, not merely
        # successful IPOPT iterates before an abort. Never fit prefix V/c.
        if (evaluation.get('trajectory_complete') is not False
                or evaluation.get('optimizer_feasible') is not True
                or evaluation.get('kinematic_feasible_without_table') is not False
                or 'robot_self_collision' not in evaluation.get('motion_failure_reasons', ())):
            raise ValueError('Self-collision outcome lacks explicit backend evidence')
        label, provenance = False, 'explicit_robot_self_collision'
    elif row['reason'] == 'robot_table_collision' and evaluation['optimizer_feasible'] is True:
        label, provenance = None, 'contact_truncated_solver_unknown'
    else:
        raise ValueError(f"Unsupported incomplete outcome: {row['reason']}")
    record = rollout.get('robot_table_clearance')
    partial = record['distribution']['minimum_m'] if record else None
    return dict(row, solver_pass=label, solver_provenance=provenance,
                censored_clearance_upper_bound_m=partial if label is None else None)


class ThreeModelSearch(ClearanceOnlySearch):
    """Standard independent constrained EI: EI(V) * p(K) * p(c>=5mm)."""
    def __init__(self, caps, seed, *, retain=True, clearance_m=.005, **kwargs):
        super().__init__(caps, seed, retain=retain, **kwargs)
        configuration = dict(retain=retain, clearance_m=clearance_m,
                             clearance_scale_floor_mm=1., missing_contact='exclude_exact_training')
        old = self.state.get('three_model_configuration')
        if old is None and self.state['observations']:
            raise ValueError('Cannot migrate a different-model checkpoint')
        if old is not None and old != configuration:
            raise ValueError('Changed three-model configuration')
        self.state['three_model_configuration'] = configuration
        self.clearance_m = clearance_m
        self.state.setdefault('clearance_hypers', None)
        self.state['model_rng'].setdefault('clearance',
            np.random.RandomState(stable_seed(seed, 'paired_model', 'clearance')).get_state())
        self._freeze_clearance_normalization()

    def _freeze_clearance_normalization(self):
        obs = self.state['observations']
        saved = self.state.get('clearance_normalization')
        if len(obs) < self.initial_points:
            if saved is not None:
                raise ValueError('Clearance normalization frozen before initial design')
            return
        initial = [o for o in obs[:self.initial_points] if o['trajectory_complete']]
        values = np.array([o['minimum_clearance_m'] * 1000 for o in initial])
        mean = float(values.mean()) if len(values) else self.clearance_m * 1000
        scale = max(float(values.std()) if len(values) else 0., 1.)
        anchor = dict(offset_mm=mean, scale_mm=scale,
                      indices=[o['index'] for o in initial], scale_floor_mm=1.)
        if saved is not None and saved != anchor:
            raise ValueError('Changed frozen clearance normalization')
        self.state['clearance_normalization'] = anchor

    def tell_outcome(self, index, row):
        label = row['solver_pass']
        if row['trajectory_complete']:
            if label is not True or row['other_pass'] is not True:
                raise ValueError('Complete outcomes require solver success and other acceptance')
            c = row['minimum_clearance_m']
            if c is None or not np.isfinite(c) or row['clearance_pass'] != (c >= self.clearance_m):
                raise ValueError('Missing or inconsistent exact clearance')
        elif label is True or label not in (False, None):
            raise ValueError('Incomplete solver label cannot be positive')
        super().tell_outcome(index, row)
        self.state['observations'][-1].update({k:row[k] for k in (
            'solver_pass', 'solver_provenance', 'censored_clearance_upper_bound_m')})
        self._freeze_clearance_normalization()

    def _acquisition(self, candidates):
        GP, GPClassifier, average, compute_ei = load_author(self.cache)
        obs, pred = self.state['observations'], self.x[candidates]
        solver_rows = [o for o in obs if o['solver_pass'] is not None]
        distance_rows = [o for o in obs if o['trajectory_complete']]
        models = []
        solver = None
        if solver_rows:
            solver = GPClassifier(self.x.shape[1], likelihood='step', **self.options)
            self.fit_model('constraint', solver, [o['index'] for o in solver_rows],
                           np.array([float(o['solver_pass']) for o in solver_rows]))
            models.append(solver)
        self._freeze_clearance_normalization()
        anchor = self.state['clearance_normalization']
        distance = None
        threshold = (self.clearance_m * 1000 - anchor['offset_mm']) / anchor['scale_mm']
        if distance_rows:
            distance = GP(self.x.shape[1], likelihood='noiseless', **self.options)
            values = np.array([o['minimum_clearance_m'] * 1000 for o in distance_rows])
            self.fit_model('clearance', distance, [o['index'] for o in distance_rows],
                           (values - anchor['offset_mm']) / anchor['scale_mm'])
            models.append(distance)
        def pk():
            return solver.pi(pred, compute_grad=False) if solver else np.full(len(pred), .5)
        def pc():
            if distance is None:
                return np.full(len(pred), .5)
            mu, var = distance.predict(pred)
            return norm.cdf((mu - threshold) / np.sqrt(np.maximum(var, 1e-18)))
        def marginal(fn):
            return average(models, fn) if models else fn()
        probabilities = marginal(lambda: pk() * pc())
        selected = self.selected_objective_rows(obs)
        diagnostic = dict(after_queries=len(obs), candidate_indices=candidates,
            probability_solver=marginal(pk).tolist(), probability_clearance=marginal(pc).tolist(),
            probability_feasible=probabilities.tolist(),
            solver_indices=[o['index'] for o in solver_rows],
            clearance_indices=[o['index'] for o in distance_rows],
            contact_unknown_indices=[o['index'] for o in obs if o['solver_pass'] is None],
            objective_indices=[o['index'] for o in selected],
            added_clearance_indices=[o['index'] for o in selected if not o['success']])
        if distance is not None:
            mu, second = distance.function_over_hypers(lambda: (
                distance.predict(pred)[0], distance.predict(pred)[1] + distance.predict(pred)[0] ** 2))
            diagnostic.update(predicted_clearance_mm=(mu * anchor['scale_mm'] + anchor['offset_mm']).tolist(),
                predicted_clearance_sd_mm=(np.sqrt(np.maximum(second-mu**2,0))*anchor['scale_mm']).tolist())
        feasible = [o for o in obs if o['success']]
        if not feasible:
            scores = probabilities
        else:
            values = np.array([o['observed_velocity_rad_s'] for o in selected])
            mean, scale = self.objective_standardization(values)
            target = (min(o['velocity_rad_s'] for o in feasible) - mean) / scale
            objective = GP(self.x.shape[1], likelihood='noiseless', **self.options)
            self.fit_model('objective', objective, [o['index'] for o in selected], (values-mean)/scale)
            ei = objective.function_over_hypers(lambda: feasible_target_ei(objective,pred,target,compute_ei))
            scores = average([objective] + models, lambda:
                feasible_target_ei(objective,pred,target,compute_ei) * pk() * pc())
            mu, second = objective.function_over_hypers(lambda: (
                objective.predict(pred)[0], objective.predict(pred)[1]+objective.predict(pred)[0]**2))
            diagnostic.update(ei_rad_s=(ei*scale).tolist(),
                predicted_velocity_rad_s=(mu*scale+mean).tolist(),
                predicted_velocity_sd_rad_s=(np.sqrt(np.maximum(second-mu**2,0))*scale).tolist(),
                standardization_mean=mean, standardization_scale=scale)
        diagnostic['cei'] = scores.tolist()
        self.state['diagnostics'].append(diagnostic)
        return scores, probabilities


def prepare(source, output):
    original = read(source/'manifest.json')
    pool = []
    for root in sorted((source/'cases').glob('*/*')):
        reference = root/'pre/grid_points.json'
        if not reference.exists():
            continue
        summary, grid = read(root/'search_summary.json'), read(reference)
        rows = grid['points']
        if [r['pre_caps_deg'] for r in rows] != candidates(summary['pre_design']):
            raise ValueError('Incomplete finite reference')
        count = sum(clearance_only(r) for r in rows)
        pool.append(dict(case='/'.join(root.parts[-2:]), root=str(root.resolve()),
            reference=str(reference.resolve()), reference_sha256=sha(reference),
            summary_sha256=sha(root/'search_summary.json'), domain_size=len(rows),
            clearance_only_points=count, clearance_only_fraction=count/len(rows),
            contact_points=sum(r['reason']=='robot_table_collision' for r in rows)))
    custom = sorted((r for r in pool if '/layout_' in r['case']),key=lambda r:r['case'])
    stress = sorted((r for r in pool if '/seed_' in r['case']),
                    key=lambda r:(-r['clearance_only_fraction'],-r['clearance_only_points'],r['case']))[:6]
    if len(custom)!=12 or len(stress)!=6:
        raise ValueError('Unexpected cohort size')
    selected = custom + stress
    for case in selected:
        root = Path(case['root'])
        summary = read(root/'search_summary.json')
        case.update(initial_caps_deg=summary['pre_design']['initial_caps_deg'],
                    fixed_post_caps_deg=summary['selected_post_caps_deg'], sources={})
        for arm in ('a','b'):
            for repeat in range(3):
                p=root/'pre/search'/f'{arm}_{repeat:03d}.json'
                saved=read(p)
                if saved['config_sha256'] != digest(saved['config']):
                    raise ValueError('Changed source checkpoint')
                case['sources'][f'{arm}_{repeat}']=dict(path=str(p.resolve()),sha256=sha(p),
                                                     seed=saved['config']['search_seed'])
    settings=dict(original['settings'], budget=16, replicates=3)
    manifest=dict(cases=selected,settings=settings,source=str(source.resolve()),
        source_manifest_sha256=sha(source/'manifest.json'),new_backend_calls=0,
        selection='12 custom layouts + six random cases ranked by clearance-only fraction, then count, then ID',
        arms=dict(a='aggregate success + feasible velocity (existing)',
                  b='aggregate success + retained clearance-failure velocity (existing)',
                  t0='solver + continuous clearance + feasible velocity',
                  t1='solver + continuous clearance + retained clearance-failure velocity'),
        environment=environment_manifest(Path(settings['cache'])),
        code_sha256={p:sha(p) for p in (__file__,'benchmark_paper_cbo.py',
            'benchmark_paper_cbo_clearance_only.py','benchmark_paper_cbo_ablation.py')},
        gate='Exploratory: exact16 increases, near1pct16 does not decrease, paired censored-first-hit mean decreases; otherwise do not promote default',
        missing_contact_policy='K unknown, full V/c missing; prefix clearance upper bound stored but not fitted as exact',
        clearance_normalization='common initial complete mean/std in mm, scale floor 1mm; frozen',
        pairing='same source seeds, initial corners, POST, budget, author priors and per-model RNG')
    immutable_json(output/'manifest.json',manifest)
    return manifest


def queried_row(case, point):
    p=Path(point['raw_trial_path'])
    if sha(p)!=point['raw_trial_sha256']:
        raise ValueError('Changed official trial')
    raw=read(p)
    for k in ('success','velocity_rad_s','pre_caps_deg','post_caps_deg','trajectory_complete','reason'):
        if point[k]!=raw[k]:
            raise ValueError('Reference disagrees with trial')
    if point['post_caps_deg']!=case['fixed_post_caps_deg']:
        raise ValueError('Changed POST box')
    return solver_outcome(point,raw)


def run_one(job):
    output,case,arm,repeat,settings,code=job
    if sha(case['reference'])!=case['reference_sha256']:
        raise ValueError('Changed grid')
    points=read(case['reference'])['points']
    seed=case['sources'][f'a_{repeat}']['seed']
    if seed!=case['sources'][f'b_{repeat}']['seed']:
        raise ValueError('Unpaired source RNG')
    config=dict(case=case['case'],arm=arm,repeat=repeat,seed=seed,settings=settings,
                reference_sha256=case['reference_sha256'],code_sha256=code)
    target=Path(output)/'search'/case['case']/f'{arm}_{repeat:03d}.json'
    state,elapsed=None,0.
    if target.exists():
        saved=read(target)
        if saved['config_sha256']!=digest(config):
            raise ValueError('Changed experiment checkpoint')
        state,elapsed=unpack(saved['state']),saved['compute_seconds']
        for o in state['observations']:
            if sha(o['raw_trial_path'])!=o['raw_trial_sha256']:
                raise ValueError('Changed queried outcome')
    search=ThreeModelSearch([p['pre_caps_deg'] for p in points],seed,retain=arm=='t1',
        initial_caps=case['initial_caps_deg'],state=state,cache=Path(settings['cache']),
        burnin=settings['burnin'],mcmc_iters=settings['mcmc_iters'])
    while len(search.state['observations'])<min(settings['budget'],len(points)):
        start=time.monotonic()
        index=search.ask()
        outcome=queried_row(case,points[index])
        search.tell_outcome(index,outcome)
        search.state['observations'][-1].update({k:outcome[k] for k in (
            'post_caps_deg','reason','raw_trial_path','raw_trial_sha256')})
        elapsed+=time.monotonic()-start
        write_json(target,dict(config=config,config_sha256=digest(config),
            state=pack(search.state),compute_seconds=elapsed))
    return dict(case=case['case'],arm=arm,repeat=repeat,queries=len(search.state['observations']),
                compute_seconds=elapsed)


def trace_score(obs,optimum,budget=16):
    best=min((o['velocity_rad_s'] for o in obs if o['success']),default=None)
    def first(gap):
        return next((i+1 for i,o in enumerate(obs) if o['success'] and
                     o['velocity_rad_s']<=optimum*(1+gap)+1e-9),None)
    exact,near=first(0),first(.01)
    return dict(exact=exact is not None,near=near is not None,first_exact=exact,first_near=near,
        first_exact_censored=exact or budget+1,best_velocity_rad_s=best,
        regret_pct=100*(best/optimum-1) if best is not None else None)


def summarize(runs):
    n=len(runs)
    return dict(runs=n,exact=sum(r['exact'] for r in runs),near=sum(r['near'] for r in runs),
                mean_first_exact_censored=float(np.mean([r['first_exact_censored'] for r in runs])),
                mean_regret_pct=float(np.mean([r['regret_pct'] for r in runs]))
                if all(r['regret_pct'] is not None for r in runs) else None)


def analyze(output,manifest):
    runs=[]
    for case in manifest['cases']:
        points=read(case['reference'])['points']
        optimum=min(p['velocity_rad_s'] for p in points if p['success'])
        states={}
        for repeat in range(3):
            for arm in ('a','b','t0','t1'):
                if arm in ('a','b'):
                    source=case['sources'][f'{arm}_{repeat}']
                    if sha(source['path'])!=source['sha256']:
                        raise ValueError('Source checkpoint changed')
                    saved=read(source['path'])
                else:
                    saved=read(output/'search'/case['case']/f'{arm}_{repeat:03d}.json')
                st=unpack(saved['state'])
                obs=st['observations'][:min(16,len(points))]
                if len(obs)!=min(16,len(points)) or len({o['index'] for o in obs})!=len(obs):
                    raise ValueError('Wrong query budget')
                if [o['pre_caps_deg'] for o in obs[:len(case['initial_caps_deg'])]]!=case['initial_caps_deg']:
                    raise ValueError('Changed initial design')
                for o in obs:
                    if any(o[k]!=points[o['index']][k] for k in (
                        'success','velocity_rad_s','pre_caps_deg','post_caps_deg')):
                        raise ValueError('Oracle disagreement')
                states[arm,repeat]=st
                runs.append(dict(case=case['case'],arm=arm,repeat=repeat,
                    custom='/layout_' in case['case'],contact_grid=case['contact_points']>0,
                    clearance_failure_grid=case['clearance_only_points']>0,
                    initial_count=len(case['initial_caps_deg']),domain_size=len(points),
                    **trace_score(obs,optimum),
                    added_objectives_used=len({i for d in st['diagnostics'][:]
                        if d['after_queries']<16 for i in d['added_clearance_indices']}),
                    compute_seconds=saved['compute_seconds']))
            anchors=[states[a,repeat]['objective_normalization'] for a in ('a','b','t0','t1')]
            if any(a!=anchors[0] for a in anchors):
                raise ValueError('Unpaired velocity normalization')
            if states['t0',repeat].get('clearance_normalization')!=states['t1',repeat].get('clearance_normalization'):
                raise ValueError('Unpaired distance normalization')
    summary={}
    for group in ('all','custom','stress','no_contact','contact','clearance_failures'):
        selected=[r for r in runs if group=='all' or (group=='custom' and r['custom']) or
            (group=='stress' and not r['custom']) or (group=='no_contact' and not r['contact_grid']) or
            (group=='contact' and r['contact_grid']) or
            (group=='clearance_failures' and r['clearance_failure_grid'])]
        summary[group]={a:summarize([r for r in selected if r['arm']==a]) for a in ('a','b','t0','t1')}
    paired={}
    for before,after in (('a','t0'),('b','t1'),('t0','t1')):
        a=[r for r in runs if r['arm']==before]
        b=[r for r in runs if r['arm']==after]
        deltas=[v['first_exact_censored']-u['first_exact_censored'] for u,v in zip(a,b)]
        sa,sb=summary['all'][before],summary['all'][after]
        paired[f'{before}_to_{after}']=dict(improved=sum(d<0 for d in deltas),
            degraded=sum(d>0 for d in deltas),tied=sum(d==0 for d in deltas),
            mean_first_hit_delta=float(np.mean(deltas)),
            exact_gains=[dict(case=v['case'],repeat=v['repeat']) for u,v in zip(a,b) if not u['exact'] and v['exact']],
            exact_losses=[dict(case=v['case'],repeat=v['repeat']) for u,v in zip(a,b) if u['exact'] and not v['exact']],
            gate_pass=sb['exact']>sa['exact'] and sb['near']>=sa['near'] and np.mean(deltas)<0)
    result=dict(complete=True,runs=runs,summaries=summary,paired=paired,new_backend_calls=0)
    write_json(output/'analysis.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=10)
    args=parser.parse_args()
    if args.workers<1:
        raise ValueError('Positive worker count required')
    for name in _THREAD_ENV:
        os.environ[name]='1'
    manifest=prepare(args.source,args.output)
    jobs=[(str(args.output),c,a,r,manifest['settings'],manifest['code_sha256'])
          for c in manifest['cases'] for a in ARMS for r in range(3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_one,j):j for j in jobs}
        for i,future in enumerate(as_completed(futures),1):
            result=future.result()
            print(f"{i}/{len(jobs)} {result['case']} {result['arm']} repeat{result['repeat']} queries={result['queries']}",flush=True)
    result=analyze(args.output,manifest)
    print(result['summaries']['all'],flush=True)


if __name__=='__main__':
    main()
