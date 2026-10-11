"""Recheck the five clearance failures through the canonical trial entry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from benchmark_custom_layout_pre_grid import run_trial

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'analysis_results/post_first_corners_5deg_20261009/geometry_region_cylinder_lying'
OUTPUT = ROOT / 'analysis_results/bias_feedforward_20261009/geometry_region_cylinder_lying'
RECORD = Path(__file__).resolve().parent


def main() -> None:
    backend_hash = hashlib.sha256((ROOT / 'tasktol/simulation/preset_runtime.py').read_bytes()).hexdigest()
    results = []
    for seed in (2, 8, 34, 38, 43):
        source = SOURCE / f'seed_{seed:03d}'
        config = json.loads((source / 'base_config.json').read_text())
        old = json.loads((source / 'trials/postgrasp_0_0_0_0_0_0.json').read_text())
        config['source_config_sha256'] = config.pop('config_sha256')
        config.pop('code_sha256', None)
        config.pop('runner_sha256', None)
        config['backend_sha256'] = backend_hash
        config['trial_runner_sha256'] = hashlib.sha256((ROOT / 'benchmark_custom_layout_pre_grid.py').read_bytes()).hexdigest()
        config['root'] = str(OUTPUT / f'seed_{seed:03d}')
        config['config_sha256'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        Path(config['root']).mkdir(parents=True, exist_ok=True)
        (Path(config['root']) / 'base_config.json').write_text(json.dumps(config, indent=2) + '\n')
        trial = run_trial(config, [0.0] * 6)
        if trial['runtime_error']:
            raise RuntimeError(trial['error'])
        rollout = trial['rollout']
        clearance = rollout['robot_table_clearance']['minimum']
        row = dict(seed=seed, old_minimum_mm=old['rollout']['robot_table_clearance']['minimum']['distance_m'] * 1000,
                   new_minimum_mm=clearance['distance_m'] * 1000,
                   minimum_phase=clearance['phase'], task_success=trial['task_success'],
                   annotation_success=trial['success'], reason=trial['reason'],
                   optimizer_rejected_frames=rollout['optimizer_rejected_frames'],
                   actual_mean_position_error_mm=rollout['trajectory_metric_domains']['actual_1khz']['mean_position_error_m'] * 1000)
        results.append(row)
        print(json.dumps(row), flush=True)
    (RECORD / 'results.json').write_text(json.dumps(dict(backend_sha256=backend_hash, results=results), indent=2) + '\n')
    if not all(row['annotation_success'] for row in results):
        raise RuntimeError('At least one full-backend trial failed annotation checks')


if __name__ == '__main__':
    main()
