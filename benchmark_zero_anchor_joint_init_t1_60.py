"""Equal-budget zero-anchor vs full-anchor initialization of continuous joint T1.

Only initialization and experiment scheduling are defined here. The frozen
reduced-initialization experiment worker and its public evaluator are reused.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from statistics import mean
import time

from tasktol.data.annotation_io import write_json
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import joint_initial_design
from benchmark_post_then_pre_clearance import immutable_json
import benchmark_reduced_joint_init_t1_60 as shared
from benchmark_stage_joint_search import read, sha

FULL_ANCHOR = Path('analysis_results/reduced_joint_init_t1_60_extra16_20261021')
OUTPUT = Path('analysis_results/zero_anchor_joint_init_t1_60_extra16_20261021')
PROTOCOL = Path('experiment_records/2026-10-21_zero_anchor_joint_init_t1_60/protocol_zh.md')
CODE_PATHS = tuple(dict.fromkeys((__file__, 'benchmark_reduced_joint_init_t1_60.py',
    *shared.CODE_PATHS, str(shared.PROTOCOL), str(PROTOCOL))))


def zero_anchor_design(pre_maximum, post_maximum):
    original = joint_initial_design(pre_maximum, post_maximum)
    maximum = original['maximum_caps_deg']
    pre, post, zero = maximum[:6], maximum[6:], [0.] * 6
    points = [zero+zero, pre+post, pre+zero, zero+post]
    for i, value in enumerate(maximum):
        if value:
            point = [0.] * 12
            point[i] = value
            points.append(point)
    unique = [list(p) for p in dict.fromkeys(map(tuple, points))]
    full = shared.reduced_initial_design(pre_maximum, post_maximum)
    if (len(unique) != full['unique_initial_count']
            or not set(map(tuple, unique)) <= set(map(tuple, original['initial_caps_deg']))):
        raise ValueError('Zero/full anchor must have equal counts within original design')
    return dict(full, initial_caps_deg=unique, raw_initial_count=len(points),
        policy='same four stage endpoints; then joint-zero single-max in signed coordinate order; stable dedup')


def runner_manifest(manifest):
    """Keep the frozen worker's own protocol guard, plus both hashed protocols.

    This is an experiment-configuration adapter, not an execution backend.
    The new protocol is independently checked and is also a dependency checked
    by the unchanged worker. No module globals or source code are patched.
    """
    return dict(manifest, protocol_sha256=manifest['shared_runner_protocol_sha256'])


def verify_context(manifest):
    if sha(PROTOCOL) != manifest['protocol_sha256']:
        raise ValueError('Changed zero-anchor protocol')
    shared.verify_context(runner_manifest(manifest))
    high = Path(manifest['full_anchor_source'])
    if (sha(high/'manifest.json') != manifest['full_anchor_manifest_sha256']
            or sha(high/'summary.json') != manifest['full_anchor_summary_sha256']
            or sha(high/'completion.json') != manifest['full_anchor_completion_sha256']):
        raise ValueError('Changed equal-budget full-anchor control')


def prepare(full_anchor, output, *, limit=None):
    full_anchor, output = full_anchor.resolve(), output.resolve()
    if limit is not None and not 1 <= limit <= 60:
        raise ValueError('Optional case limit must be 1..60')
    high = read(full_anchor/'manifest.json')
    summary = read(full_anchor/'summary.json')
    completion = read(full_anchor/'completion.json')
    shared.verify_context(high)
    if (not summary['complete'] or len(summary['cases']) != 60
            or high['settings']['additional_budget'] != 16
            or completion['manifest_sha256'] != sha(full_anchor/'manifest.json')
            or completion['summary_sha256'] != sha(full_anchor/'summary.json')):
        raise ValueError('Need frozen completed full-anchor60 extra16 control')
    reports = {r['case']: r for r in summary['cases']}
    cases = []
    for source_case in sorted(high['cases'], key=lambda c:c['case'])[:limit]:
        old = source_case['source_case']
        if (sha(source_case['source_search_path']) != source_case['source_search_sha256']
                or sha(source_case['source_nominal_path']) != source_case['source_nominal_sha256']):
            raise ValueError('Changed original full-design control')
        rows, _ = shared.source_prefix(read(source_case['source_search_path']), old['design'], 16)
        design = zero_anchor_design(old['design']['maximum_caps_deg'][:6],
            old['design']['maximum_caps_deg'][6:])
        keep = set(map(tuple, design['initial_caps_deg']))
        initial = [r for r in rows[:old['design']['unique_initial_count']]
            if tuple(r['pre_caps_deg']) in keep]
        if len(initial) != len(keep):
            raise ValueError('Missing zero-anchor initial observation in original design')
        reference = dict(source_case['reference'], retained_initial_observations=initial)
        report = reports[source_case['case']]
        source_root = full_anchor/'cases'/source_case['case']
        if (report['initial_queries'] != design['unique_initial_count']
                or report['adaptive_queries'] != 16
                or report['search_sha256'] != sha(source_root/'search.json')):
            raise ValueError('Unpaired full-anchor control or budget')
        cases.append(dict(source_case, design=design, reference=reference,
            full_anchor_report_path=str(source_root/'report.json'),
            full_anchor_report_sha256=sha(source_root/'report.json'),
            full_anchor_search_sha256=report['search_sha256'],
            full_anchor_reference=dict(best=report['best'], initial_best=report['initial_best'],
                initial_queries=report['initial_queries'], adaptive_queries=16,
                queries=report['queries'], timings=report['timings'], curves=report['curves'])))
    manifest = dict(high, cases=cases, limit=limit,
        full_anchor_source=str(full_anchor),
        full_anchor_manifest_sha256=sha(full_anchor/'manifest.json'),
        full_anchor_summary_sha256=sha(full_anchor/'summary.json'),
        full_anchor_completion_sha256=sha(full_anchor/'completion.json'),
        code_sha256={p:sha(p) for p in CODE_PATHS}, protocol_sha256=sha(PROTOCOL),
        shared_runner_protocol_sha256=sha(shared.PROTOCOL),
        method='unchanged joint continuous T1; zero-anchor single-max initialization',
        comparison='equal per-case initial count + extra16 vs full-anchor single-zero; also original full design',
        initial_queries=sum(c['design']['unique_initial_count'] for c in cases),
        adaptive_queries=16*len(cases),
        control_initial_queries=sum(c['reference']['initial_queries'] for c in cases))
    path = output/'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Changed zero-anchor resume configuration')
    immutable_json(path, manifest)
    return manifest


def run_case(job):
    case, manifest, output = job
    verify_context(manifest)
    if sha(case['full_anchor_report_path']) != case['full_anchor_report_sha256']:
        raise ValueError('Changed paired full-anchor report')
    report = shared.run_case((case, runner_manifest(manifest), output))
    report.update(initialization='joint-zero single-max',
        full_anchor_control=case['full_anchor_reference'],
        gain_over_full_anchor16_pct=shared.speed_gain(case['full_anchor_reference']['best'], report['best']))
    verify_context(manifest)
    write_json(Path(output)/'cases'/case['case']/'report.json', report)
    return report


def summarize(output, manifest, reports, errors, seconds):
    result = shared.summarize(output, runner_manifest(manifest), reports, errors, seconds)
    result['gain_over_full_anchor_extra16'] = shared.gain_summary([
        r['gain_over_full_anchor16_pct'] for r in reports])
    if reports:
        result['mean_full_anchor_search_seconds'] = mean(
            r['full_anchor_control']['timings']['total_seconds'] for r in reports)
    write_json(output/'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-anchor', type=Path, default=FULL_ANCHOR)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--run-first', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.run_first is not None and args.run_first < 1:
        parser.error('Require positive workers/preflight count')
    os.environ.update(_THREAD_ENV)
    manifest = prepare(args.full_anchor, args.output, limit=args.limit)
    print(json.dumps(dict(event='manifest', cases=len(manifest['cases']),
        initial=manifest['initial_queries'], adaptive=manifest['adaptive_queries'], workers=args.workers)), flush=True)
    if args.prepare_only:
        return
    started, reports, errors = time.monotonic(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case,(c,manifest,str(args.output.resolve()))):c['case']
            for c in manifest['cases'][:args.run_first]}
        for f in as_completed(futures):
            try:
                reports.append(f.result())
            except Exception as error:
                import traceback
                errors.append(dict(case=futures[f], error=f'{type(error).__name__}: {error}',
                    traceback=traceback.format_exc()))
            summarize(args.output, manifest, reports, errors, time.monotonic()-started)
            print(json.dumps(dict(event='case_finished',completed=len(reports),
                total=len(futures),errors=len(errors))), flush=True)
    result = summarize(args.output, manifest, reports, errors, time.monotonic()-started)
    if args.run_first is not None and len(reports)<len(manifest['cases']) and not errors:
        print(json.dumps(dict(event='preflight_complete',cases=len(reports))),flush=True)
        return
    if not result['complete']:
        raise SystemExit('Some cases failed; inspect summary.json; resume identical command')
    write_json(args.output/'completion.json',dict(complete=True,
        manifest_sha256=sha(args.output/'manifest.json'), summary_sha256=sha(args.output/'summary.json'),
        initial_queries=result['initial_queries'],adaptive_queries=result['adaptive_queries']))


if __name__ == '__main__':
    main()
