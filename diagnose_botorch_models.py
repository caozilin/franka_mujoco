"""Same physical observations, different published priors/warps: no rollout.

Fits the three alternative surrogate configurations to the *same* first25
observations of the original failed lying-cylinder3 run. Predicts its held-out
16th query and the old T1 solution only after training; neither is training data.
This is a counterfactual model diagnostic, not another adaptive search result.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import stable_seed
from benchmark_stage_joint_search import read, sha
from botorch_joint_search import BoTorchJointSearch
from literature_botorch_search import LiteratureJointSearch

SOURCE = Path('analysis_results/botorch_joint_pilot_20261022')
OUTPUT = Path('analysis_results/botorch_model_diagnosis_20261023.json')
CASE = 'geometry_region_cylinder_lying/seed_00003'


def main():
    _limit = threadpool_limits(1)
    torch.set_num_threads(1)
    manifest = read(SOURCE/'manifest.json')
    case = next(c for c in manifest['cases'] if c['case'] == CASE)
    source_path = SOURCE/'cases'/CASE/'search.json'
    state = read(source_path)['state']
    n0 = state['initial_queries']
    training = state['observations'][:n0+15]
    targets = [dict(name='legacy_query16', row=state['observations'][n0+15]),
        dict(name='old_t1_best', row=case['t1']['best'])]
    observed_points = {tuple(r['actual_pre_caps_deg']+r['actual_post_caps_deg']) for r in training}
    if any(tuple(t['row']['actual_pre_caps_deg']+t['row']['actual_post_caps_deg']) in observed_points for t in targets):
        raise ValueError('A diagnostic target was already observed; not a held-out prediction')
    for row in training+[t['row'] for t in targets]:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed physical feedback')
    seed = state['configuration']['seed']
    results = {}
    for profile in ('legacy', 'dsp', 'dsp_warp'):
        cls = BoTorchJointSearch if profile == 'legacy' else LiteratureJointSearch
        options = {} if profile == 'legacy' else dict(profile=profile)
        policy = cls(case['design']['maximum_caps_deg'], seed, case['history'], **options)
        policy._validate_rows(training)
        policy.state['observations'] = deepcopy(training)
        # Only feedback is reused. No old fitted hyperparameters or adaptive
        # diagnostics can initialize these cold per-query fits.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed(seed, 'botorch_fit', len(training)))
            acquisition = policy._fit()
        points = [r['row']['actual_pre_caps_deg']+r['row']['actual_post_caps_deg'] for r in targets]
        x = torch.tensor(np.asarray(points)[:, policy.active]/30., dtype=torch.double).unsqueeze(-2)
        anchor = policy.state['normalization']
        with torch.no_grad():
            v = policy.models['objective'].posterior(x)
            c = policy.models['clearance'].posterior(x)
            r = policy.models['solver'].posterior(x)
            p_r = torch.special.ndtr(r.mean/(1+r.variance).sqrt()).flatten()
            c_mean = (c.mean*anchor['clearance_scale_mm']+anchor['clearance_offset_mm']).flatten()
            c_sd = (c.variance.sqrt()*anchor['clearance_scale_mm']).flatten()
            log_p_c = torch.special.log_ndtr((c_mean-5.)/c_sd)
            p_c = log_p_c.exp()  # Avoid cancellation of erf-based CDF in the far tail.
            v_mean = (v.mean*anchor['velocity_scale']+anchor['velocity_offset']).flatten()
            log_cei = acquisition(x)
        predictions = [dict(name=t['name'], predicted_velocity_rad_s=float(v_mean[i]),
            predicted_clearance_mean_mm=float(c_mean[i]), predicted_clearance_sd_mm=float(c_sd[i]),
            probability_clearance=float(p_c[i]), log_probability_clearance=float(log_p_c[i]),
            probability_solvable=float(p_r[i]),
            log_cei=float(log_cei[i]), true_velocity_rad_s=t['row']['observed_velocity_rad_s'],
            true_clearance_mm=1000*t['row']['minimum_clearance_m'], success=t['row']['success'])
            for i, t in enumerate(targets)]
        lengths = {name: gp.covar_module.base_kernel.lengthscale.detach().flatten().tolist()
            for name, gp in policy.models.items() if name != 'solver'}
        results[profile] = dict(predictions=predictions, lengthscales=lengths,
            fits=policy.fit_diagnostics, configuration=policy.configuration)
    # Record the actual failure geometry/stage; distinguish clearance rejection
    # from contact and incomplete IK, without introducing any private simulation.
    trial = read(targets[0]['row']['raw_trial_path'])['result']
    output = dict(case=CASE, source_search_path=str(source_path.resolve()), source_search_sha256=sha(source_path),
        training_indices=[r['query_index'] for r in training], training_observations=len(training),
        target_points_in_training=False, physical_evaluations=0,
        scope='counterfactual same-data surrogate fits; no native DSP/Warp query sequence inferred',
        active_directions=policy.active.tolist(), source_normalization=anchor,
        failure_geometry=trial['evaluation']['robot_table_clearance'], models=results,
        code_sha256={p: sha(p) for p in (__file__, 'botorch_joint_search.py', 'literature_botorch_search.py', 'uv.lock')})
    write_json(OUTPUT, output)
    for profile, value in results.items():
        print(profile, value['predictions'], flush=True)


if __name__ == '__main__':
    main()
