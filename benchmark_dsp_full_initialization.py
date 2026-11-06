"""Retest bottle7 DSP with the original four-face initialization, extra32.

Scheduling/provenance only: reuse the literature worker and formal evaluator.
Historical adaptive points are controls, never training observations.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

from tasktol.data.annotation_io import write_json
import benchmark_botorch_joint as shared
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_joint_pre_post_t1_60 import best_row, joint_initial_design
import benchmark_literature_botorch as literature
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_reduced_joint_init_t1_60 import speed_gain
from benchmark_stage_joint_search import read, sha

CASE = 'adjust_cylindrical_bottle/seed_00007'
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'analysis_results/botorch_dsp_23_extra48_frozen_20261023'
FULL = ROOT/'analysis_results/joint_pre_post_t1_60_extra64_20261019'
OUTPUT = ROOT/'analysis_results/dsp_full_initial_bottle7_extra32_20261023'
PROTOCOL = ROOT/'experiment_records/2026-10-23_dsp_full_initialization/protocol_zh.md'


def initial_history(saved, maximum):
    """Import exactly the chronological initial prefix, in its original order."""
    design = joint_initial_design(maximum[:6], maximum[6:])
    n = design['unique_initial_count']
    rows = deepcopy(saved['state']['observations'][:n])
    if len(rows) != n or [r['pre_caps_deg'] for r in rows] != design['initial_caps_deg']:
        raise ValueError('Missing or changed complete initial prefix')
    for i, row in enumerate(rows):
        if row['actual_pre_caps_deg']+row['actual_post_caps_deg'] != row['pre_caps_deg']:
            raise ValueError('Changed physical initial coordinates')
        row.update(index=i, query_index=i)
    return design, rows


def prepare():
    old = read(SOURCE/'manifest.json')
    shared.verify_context(old)
    case = deepcopy(next(c for c in old['cases'] if c['case'] == CASE))
    full_manifest = read(FULL/'manifest.json')
    original = next(c for c in full_manifest['cases'] if c['case'] == CASE)
    if original != case['source_case']:
        raise ValueError('Full initialization has different scene/controller provenance')
    # The full-design archive predates backend diagnostic changes. Its scene,
    # spec and every imported outcome must match the frozen current evaluator;
    # shared.run_case replay-audits all initial rows before the first BO ask.
    nominal_path = FULL/'cases'/CASE/'nominal.json'
    if read(nominal_path)['sha256'] != case['nominal_sha256']:
        raise ValueError('Full initialization has different nominal state')
    full_search = FULL/'cases'/CASE/'search.json'
    saved = read(full_search)
    design, rows = initial_history(saved, case['design']['maximum_caps_deg'])
    for row in rows:
        if sha(row['raw_trial_path']) != row['raw_trial_sha256']:
            raise ValueError('Changed full-initial raw feedback')
    retained = {tuple(r['pre_caps_deg']) for r in case['history']}
    if not retained <= {tuple(r['pre_caps_deg']) for r in rows}:
        raise ValueError('Full initialization must contain the reduced design')
    case.update(design=design, history=rows,
        initial_timings=saved['query_timings'][:len(rows)])
    frozen = {str(SOURCE/p): sha(SOURCE/p) for p in
        ('manifest.json', 'summary.json', 'completion.json')}
    for p in (FULL/'manifest.json', full_search, nominal_path,
            SOURCE/'cases'/CASE/'budget_comparison.json'):
        frozen[str(p)] = sha(p)
    frozen.update({r['raw_trial_path']: r['raw_trial_sha256'] for r in rows})
    manifest = dict(old, cases=[case],
        settings=dict(old['settings'], additional_budget=32),
        imported_feedback='original four-face initial prefix only; no adaptive feedback',
        initialization_policy='fresh DSP state and normalization from complete initial design',
        initialization_source_backend_sha256=full_manifest['backend_code_sha256'],
        initialization_acceptance='every imported row replay-audited before first adaptive query',
        initialization_source_sha256=frozen)
    manifest['code_sha256'] = dict(old['code_sha256'],
        **{str(Path(__file__).resolve()): sha(__file__), str(PROTOCOL): sha(PROTOCOL)})
    immutable_json(OUTPUT/'manifest.json', manifest)
    verify(manifest)
    return manifest


def verify(manifest):
    shared.verify_context(manifest)
    if any(sha(p) != h for p, h in manifest['initialization_source_sha256'].items()):
        raise ValueError('Changed initialization or comparison source')


def compare(case, report):
    old = read(SOURCE/'cases'/CASE/'budget_comparison.json')
    reduced = next(r['best'] for r in old['budgets'] if r['extra_budget'] == 32)
    return dict(case=CASE, initial_queries=report['initial_queries'], adaptive_queries=32,
        best=report['best'], reduced_dsp32_best=reduced, t1_extra16_best=case['t1']['best'],
        gain_vs_reduced_dsp32_pct=speed_gain(reduced, report['best']),
        gain_vs_t1_16_pct=speed_gain(case['t1']['best'], report['best']),
        curves=[dict(extra_budget=b,
            best=best_row(case['history']) if b == 0 else report['curves'][b]['best'],
            gain_vs_t1_16_pct=speed_gain(case['t1']['best'], report['curves'][b]['best']))
            for b in (0, 8, 16, 32)])


def main():
    os.environ.update(_THREAD_ENV)
    manifest = prepare()
    case = manifest['cases'][0]
    completion_path = OUTPUT/'completion.json'
    if completion_path.exists():
        completion = read(completion_path)
        if (completion['manifest_sha256'] != sha(OUTPUT/'manifest.json')
                or completion['comparison_sha256'] != sha(OUTPUT/'comparison.json')
                or completion['report_sha256'] != sha(OUTPUT/'cases'/CASE/'report.json')):
            raise ValueError('Changed completed result')
        print(json.dumps(read(OUTPUT/'comparison.json')), flush=True)
        return
    report = literature.run_case((case, manifest, str(OUTPUT)))
    verify(manifest)
    result = compare(case, report)
    write_json(OUTPUT/'comparison.json', result)
    write_json(completion_path, dict(complete=True,
        manifest_sha256=sha(OUTPUT/'manifest.json'),
        comparison_sha256=sha(OUTPUT/'comparison.json'),
        report_sha256=sha(OUTPUT/'cases'/CASE/'report.json')))
    print(json.dumps(dict(event='complete',
        velocity_rad_s=result['best']['velocity_rad_s'],
        gain_vs_reduced_dsp32_pct=result['gain_vs_reduced_dsp32_pct'],
        gain_vs_t1_16_pct=result['gain_vs_t1_16_pct'])), flush=True)


if __name__ == '__main__':
    main()
