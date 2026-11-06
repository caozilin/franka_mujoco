"""Published model ablations on the existing, unchanged BO experiment worker.

Only the search-policy constructor is injected in a scoped process-local
context. Scene creation, nominal hash audit and all real evaluations reuse
benchmark_botorch_joint.run_case and the same formal backend unchanged.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
import os
from pathlib import Path
from statistics import mean
import time
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
import benchmark_botorch_joint as shared
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import read, sha


def prepare(source, output, names, profile, extra):
    old = read(source/'manifest.json')
    shared.verify_historical_context(old, source)
    lookup = {c['case']: c for c in old['cases']}
    if profile not in ('dsp', 'dsp_warp') or len(names) != len(set(names)) or any(n not in lookup for n in names):
        raise ValueError('Unknown profile or case selection')
    cases = [lookup[n] for n in names]
    for c in cases:
        for kind in ('search', 'report'):
            if sha(c[f't1_{kind}_path']) != c[f't1_{kind}_sha256']:
                raise ValueError('Changed T1 control')
        for row in c['history']:
            if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
                raise ValueError('Changed common initialization')
    paths = tuple(dict.fromkeys((__file__, 'literature_botorch_search.py',
        'botorch_joint_search.py', 'benchmark_botorch_joint.py', 'pyproject.toml', 'uv.lock',
        *[p for p in old['code_sha256'] if p != 'uv.lock'])))
    manifest = dict(cases=cases, source=str(source.resolve()),
        source_hashes={p: sha(source/p) for p in ('manifest.json', 'summary.json', 'completion.json')},
        code_sha256={p: sha(p) for p in paths}, backend_code_sha256=old['backend_code_sha256'],
        settings=dict(old['settings'], additional_budget=extra, model_profile=profile),
        policy=dict(fit_maxiter=100, sobol_points=1024, restarts=8, optimizer_maxiter=100),
        imported_feedback='common initial prefix only; all prior adaptive outcomes are controls, never model inputs',
        model_change='official dimension-scaled prior' + (' + official regression input warps' if profile == 'dsp_warp' else ''),
        physical_worker='benchmark_botorch_joint.run_case; unchanged shared formal evaluator',
        references=['https://proceedings.mlr.press/v235/hvarfner24a.html',
            'https://proceedings.mlr.press/v32/snoek14.html',
            'https://botorch.org/docs/next/tutorials/bo_with_warped_gp'], shutdown=False)
    immutable_json(output/'manifest.json', manifest)
    return manifest


def run_case(job):
    # Import/capture the real subclass before temporarily replacing the factory
    # name that the shared worker imports. Restore it on success and failure.
    from literature_botorch_search import LiteratureJointSearch
    profile = job[1]['settings']['model_profile']
    factory = partial(LiteratureJointSearch, profile=profile)
    with patch('botorch_joint_search.BoTorchJointSearch', factory):
        return shared.run_case(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('dsp', 'dsp_warp'), required=True)
    parser.add_argument('--source', type=Path, default=shared.SOURCE)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cases', nargs='+', default=list(shared.PILOT))
    parser.add_argument('--extra', type=int, default=16)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.extra < 1 or args.workers < 1:
        parser.error('Positive budget and workers required')
    os.environ.update(_THREAD_ENV)
    output = (args.output or Path(f'analysis_results/botorch_{args.profile}_pilot_20261023')).resolve()
    manifest = prepare(args.source.resolve(), output, args.cases, args.profile, args.extra)
    if args.prepare_only:
        return
    if (output/'completion.json').exists():
        shared.verify_context(manifest)
        c = read(output/'completion.json')
        if c['manifest_sha256'] != sha(output/'manifest.json') or c['summary_sha256'] != sha(output/'summary.json'):
            raise ValueError('Changed completed experiment')
        print(json.dumps(dict(event='already_complete', profile=args.profile)), flush=True)
        return
    reports, errors, start = [], [], time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, (c, manifest, str(output))): c['case'] for c in manifest['cases']}
        for future in as_completed(jobs):
            try:
                reports.append(future.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=jobs[future], error=str(error), traceback=traceback.format_exc()))
            summary = dict(profile=args.profile, complete=len(reports) == len(jobs) and not errors,
                cases=sorted(reports, key=lambda r: r['case']), errors=errors,
                invocation_wall_seconds=time.monotonic()-start,
                mean_gain_vs_t1_16_pct=mean(r['gain_vs_t1_16_pct'] for r in reports) if reports else None,
                mean_additional_timings={k: mean(r['additional_timings'][k] for r in reports) if reports else None
                    for k in ('fit_seconds', 'acquisition_seconds', 'feedback_seconds', 'total_seconds')})
            write_json(output/'summary.json', summary)
    if errors:
        raise SystemExit('Literature profile failed; inspect saved error; identical command resumes')
    write_json(output/'completion.json', dict(complete=True, cases=len(reports),
        manifest_sha256=sha(output/'manifest.json'), summary_sha256=sha(output/'summary.json')))


if __name__ == '__main__':
    main()
