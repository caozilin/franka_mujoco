"""Inspect a recorded four-dimensional PRE search, with POST kept fixed.

No trajectory evaluations are run. Refit the existing T1 once on a COPY of the
final checkpoint, then predict a small 4D grid for interactive conditional
slices. These predictions are not sampled ground truth or marginal effects.
"""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import pack, stable_seed, unpack
from benchmark_stage_joint_search import read, sha
from continuous_t1_search import ContinuousT1Search, load_gradient_author

SOURCE = Path('analysis_results/sequential_continuous_t1_60_extra16_20261019')
CASE = 'geometry_region_cylinder_lying/seed_00000'
OUTPUT = Path('analysis_results/pre4d_lying_cylinder_seed0_20261020')
TEMPLATE = Path(__file__).parent/'visualizations/pre_search_4d.html'
LABELS = ('Rx−', 'Rx＋', 'Ry−', 'Ry＋', 'Rz−', 'Rz＋')


class CapturedT1Search(ContinuousT1Search):
    """Capture existing models without changing fitting or the acquisition."""
    def fit_model(self, name, model, indices, values):
        super().fit_model(name, model, indices, values)
        self.captured_models[name] = model


def compact_observations(rows, active, initial):
    result = []
    for i, row in enumerate(rows):
        speed = row['observed_velocity_rad_s']
        if row['trajectory_complete'] != (speed is not None):
            raise ValueError('Partial trajectories cannot supply a displayed speed')
        result.append(dict(query=i+1, initialization=i < initial,
            caps=[row['actual_pre_caps_deg'][j] for j in active],
            pre_caps_deg=row['actual_pre_caps_deg'], post_caps_deg=row['actual_post_caps_deg'],
            speed=speed, qualified=row['success'], complete=row['trajectory_complete'],
            clearance_mm=None if row['minimum_clearance_m'] is None else row['minimum_clearance_m']*1000,
            reason=row['reason']))
    return result


def grid_axes(anchor):
    base = [0., .5, 1., 2., 5., 10., 15., 20., 25., 30.]
    return [sorted(set(base + [float(value)])) for value in anchor]


def flat_grid_index(indices, shape):
    result = 0
    for index, length in zip(indices, shape):
        result = result*length+index
    return result


def make_predictor(search, *, refit=True, include_constraints=False):
    if refit:
        search.captured_models = {}
        search.fit_acquisition()  # Exactly the existing T1 fitting order and implementation.
    models = search.captured_models
    objective, solver, clearance = (models[k] for k in ('objective', 'constraint', 'clearance'))
    _, _, average, _ = load_gradient_author(search.cache)
    selected = search.selected_objective_rows(search.state['observations'])
    offset, scale = search.objective_standardization(
        np.array([r['observed_velocity_rad_s'] for r in selected]))
    anchor = search.state['clearance_normalization']
    threshold = (5.-anchor['offset_mm'])/anchor['scale_mm']

    def predict(points):
        unit = np.asarray(points, float)/search.maximum[search.active]
        def one_state():
            mean, variance = objective.predict(unit, compute_grad=False)
            cm, cv = clearance.predict(unit, compute_grad=False)
            solver_probability=solver.pi(unit, compute_grad=False)
            clearance_probability=norm.cdf((cm-threshold)/np.sqrt(np.maximum(cv, 1e-18)))
            probability = solver_probability*clearance_probability
            if include_constraints:
                return mean,variance+mean**2,probability,solver_probability,cm,cv+cm**2,clearance_probability
            return mean, variance+mean**2, probability
        averaged=average([objective, solver, clearance], one_state)
        mean, second, probability = averaged[:3]
        values = np.column_stack((mean*scale+offset,
            np.sqrt(np.maximum(second-mean**2, 0.))*scale, np.clip(probability, 0., 1.)))
        if include_constraints:
            pr,cm,cs,pc=averaged[3:]
            values=np.column_stack((values,np.clip(pr,0.,1.),
                cm*anchor['scale_mm']+anchor['offset_mm'],
                np.sqrt(np.maximum(cs-cm**2,0.))*anchor['scale_mm'],np.clip(pc,0.,1.)))
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite GP prediction')
        return values
    return predict


def build(source, case, output):
    source, output = source.resolve(), output.resolve()
    manifest = read(source/'manifest.json')
    root = source/'cases'/case
    selection = read(root/'pregrasp/selection.json')
    checkpoint = root/'pregrasp/search.json'
    before_hash = sha(checkpoint)
    if before_hash != selection['search_sha256']:
        raise ValueError('Changed PRE search checkpoint')
    saved = read(checkpoint)
    state = unpack(pack(unpack(saved['state'])))
    maximum = selection['design']['maximum_caps_deg']
    active = [i for i, v in enumerate(maximum) if v > 0]
    if len(active) != 4:
        raise ValueError('This view requires exactly four active signed directions')
    for row in state['observations']:
        if (row['actual_post_caps_deg'] != selection['fixed_post_caps_deg']
                or sha(row['raw_trial_path']) != row['raw_trial_sha256']):
            raise ValueError('Changed fixed POST or raw observation')
    settings = manifest['settings']
    seed = stable_seed(settings['master_seed'], case, 'pregrasp', 'sequential_continuous_t1')
    search = CapturedT1Search(maximum, seed,
        initial_caps=selection['design']['initial_caps_deg'], state=state,
        cache=Path(settings['cache']), burnin=settings['burnin'], mcmc_iters=settings['mcmc_iters'],
        sobol_points=settings['sobol_points'], restarts=settings['restarts'],
        optimizer_maxiter=settings['optimizer_maxiter'], duplicate_tolerance=settings['duplicate_tolerance'])
    observations = compact_observations(state['observations'], active, selection['initial_queries'])
    qualified = [o for o in observations if o['qualified']]
    best = min(qualified, key=lambda o: (o['speed'], o['query']))
    axes = grid_axes(best['caps'])
    points = np.array(list(product(*axes)))
    print(json.dumps(dict(event='refit_visualization_only', observations=len(observations),
        qualified=len(qualified), grid_points=len(points), new_rollouts=0)), flush=True)
    predict = make_predictor(search)
    values = np.concatenate([predict(points[i:i+2048]) for i in range(0, len(points), 2048)])
    payload = dict(case=case, labels=[LABELS[i] for i in active], active_direction_indices=active,
        fixed_post=selection['fixed_post_caps_deg'], observations=observations,
        initial_queries=selection['initial_queries'], best_query=best['query'], anchor=best['caps'],
        axes=axes, shape=[len(a) for a in axes], pairs=list(combinations(range(4), 2)),
        metrics=['velocity_mean', 'velocity_sd', 'qualified_probability'],
        predictions=np.round(values, 7).tolist(),
        source_checkpoint=str(checkpoint), source_checkpoint_sha256=before_hash,
        refit_note='Final 26-point T1 posterior refit on copied state; not exact archived stepwise posteriors.',
        interpretation='Conditional GP slices; other two coordinates fixed, not projected samples or ground truth.',
        grid_note='Discrete display grid includes the exact speed-best anchor; sliders select these grid coordinates.')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'data.json', payload)
    markup = TEMPLATE.read_text().replace('@@DATA@@', json.dumps(payload, ensure_ascii=False,
        separators=(',', ':')).replace('</', '<\\/'))
    if len(markup.encode()) >= 1_000_000:
        raise ValueError('Inline visualization exceeds 1 MB')
    (output/'pre-search-4d.html').write_text(markup)
    write_json(output/'provenance.json', dict(source=str(checkpoint), source_sha256=before_hash,
        code_sha256=sha(__file__), template_sha256=sha(TEMPLATE), gp_sha256=sha('continuous_t1_search.py'),
        new_rollouts=0, predictions_sha256=sha(output/'data.json')))
    if sha(checkpoint) != before_hash:
        raise ValueError('Visualization modified historical search state')
    print(json.dumps(dict(complete=True, output=str(output), bytes=len(markup.encode()))), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--case', default=CASE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.source, args.case, args.output)


if __name__ == '__main__':
    main()
