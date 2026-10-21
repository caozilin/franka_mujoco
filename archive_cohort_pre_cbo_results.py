"""Freeze completed PRE/POST results and reproduce budget-prefix comparisons.

This utility never starts a robot trial, changes a source result or powers off.
The archive is a private local backup, including the upstream academic license.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import tarfile

ARMS = ('a', 'b', 't0', 't1')
BUDGETS = (0, 2, 4, 8, 12, 16)
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'analysis_results/tolerance_cohort_pre_four_cbo_extra16_20261012'
OUTPUT = ROOT/'analysis_results/frozen_pre_cbo_300_extra16_20261013'


def read(path):
    return json.loads(Path(path).read_text())


def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def emit(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def analyze(summary):
    cases = defaultdict(dict)
    prefixes = {}
    for result in summary['results']:
        case, arm = result['case'], result['arm']
        if arm in cases[case]:
            raise ValueError('Duplicate result')
        cases[case][arm] = result
        observations = read(result['search_path'])['state']['observations']
        n0 = result['initial_queries']
        if len(observations) != result['queries']:
            raise ValueError('Incomplete search trace')
        prefixes[case, arm] = {b:min(o['velocity_rad_s'] for o in observations[:n0+b]
                                   if o['success']) for b in BUDGETS}
        if abs(prefixes[case, arm][16]-result['velocity_rad_s']) > 1e-10:
            raise ValueError('Selection differs from final observed best')
    if any(set(rows) != set(ARMS) for rows in cases.values()):
        raise ValueError('Missing paired arm')
    reference = {c:min(r['velocity_rad_s'] for r in rows.values()) for c,rows in cases.items()}
    groups = {'all':list(cases), 'not_exhausted_at_16':[
        c for c,rows in cases.items() if not rows['a']['domain_exhausted']]}
    result = dict(reference='best qualified observation across four arms through extra16; '
        'continuous optimum is not known', cases=len(cases), budgets=list(BUDGETS),
        exhaustive_cases=sum(rows['a']['domain_exhausted'] for rows in cases.values()),
        arms={}, pairs={}, per_case=[])
    for arm in ARMS:
        curves = {}
        for group,names in groups.items():
            if not names:
                continue
            curves[group] = {}
            for budget in BUDGETS:
                gaps = [100*(prefixes[c,arm][budget]/reference[c]-1) for c in names]
                curves[group][str(budget)] = dict(cases=len(names),
                    matched_reference=sum(g <= 1e-8 for g in gaps),
                    within_0_1pct=sum(g <= .1+1e-8 for g in gaps),
                    within_1pct=sum(g <= 1+1e-8 for g in gaps),
                    mean_gap_pct=mean(gaps), max_gap_pct=max(gaps),
                    mean_improvement_vs_initial_pct=mean(100*(1-
                        prefixes[c,arm][budget]/prefixes[c,arm][0]) for c in names))
        gains = [100*(1-prefixes[c,arm][16]/prefixes[c,arm][8]) for c in cases]
        result['arms'][arm] = dict(curves=curves, tail_8_to_16=dict(
            improved=sum(v>1e-8 for v in gains), improved_over_0_1pct=sum(v>.1+1e-8 for v in gains),
            improved_over_1pct=sum(v>1+1e-8 for v in gains), mean_gain_pct=mean(gains),
            max_gain_pct=max(gains)), logical_queries=sum(r[arm]['queries'] for r in cases.values()),
            model_seconds=sum(r[arm]['model_seconds'] for r in cases.values()))
    for baseline,variant in (('a','b'),('a','t0'),('t0','t1'),('a','t1')):
        pair = {}
        for budget in BUDGETS:
            gains = [100*(1-prefixes[c,variant][budget]/prefixes[c,baseline][budget]) for c in cases]
            pair[str(budget)] = dict(better=sum(v>1e-8 for v in gains),
                worse=sum(v< -1e-8 for v in gains), tied=sum(abs(v)<=1e-8 for v in gains),
                mean_improvement_pct=mean(gains))
        result['pairs'][variant+'_vs_'+baseline] = pair
    for case,rows in cases.items():
        result['per_case'].append(dict(case=case,group=rows['a']['group'],
            domain_size=rows['a']['domain_size'], domain_exhausted=rows['a']['domain_exhausted'],
            reference_velocity_rad_s=reference[case],
            prefixes={a:prefixes[case,a] for a in ARMS}))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.relative_to(ROOT)
    if output.exists():
        raise ValueError('Snapshot destination exists; do not overwrite an archive')
    summary, audit, complete, manifest = [read(SOURCE/name) for name in
        ('summary.json','audit.json','completion.json','manifest.json')]
    if (not summary['complete'] or summary['completed_cases'] != 300
            or summary['completed_runs'] != 1200 or not audit['complete'] or not complete['complete']
            or complete['audit_sha256'] != checksum(SOURCE/'audit.json')):
        raise ValueError('Require audited completed 300-case experiment')
    for key,name in (('summary_sha256','summary.json'),('labels_sha256','pre_labels.json'),
                     ('manifest_sha256','manifest.json')):
        if audit[key] != checksum(SOURCE/name):
            raise ValueError('Changed completed result')
    patch = read(audit['resume_patch_path'])
    if checksum(audit['resume_patch_path']) != audit['resume_patch_sha256']:
        raise ValueError('Changed repair provenance')
    for relative,sha in patch['preserved_completed_files'].items():
        if checksum(SOURCE/relative) != sha:
            raise ValueError('Changed original completed case')
    files = set()
    def add(path):
        path = Path(path).resolve()
        path.relative_to(ROOT)
        if path.is_dir():
            files.update(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        else:
            if not path.is_file():
                raise FileNotFoundError(path)
            files.add(path)
    add(SOURCE)
    add(Path(manifest['source_post_labels']).parent)
    add(ROOT/'analysis_results/tolerance_cohort_25hard_5improvable_20261012')
    for case in manifest['cases']:
        label = case['source_label']
        pair_path = Path(label['source_pair_path'])
        if checksum(pair_path) != label['source_pair_sha256']:
            raise ValueError('Changed source screening evidence')
        add(pair_path)
        if (pair_path.parent/'base_config.json').exists():
            add(pair_path.parent/'base_config.json')
        pair = read(pair_path)
        for path,sha in zip(pair['raw_trial_paths'], pair['raw_trial_sha256'], strict=True):
            if checksum(path) != sha:
                raise ValueError('Changed source screening trial')
            add(path)
    for result in summary['results']:
        if checksum(result['search_path']) != result['search_sha256']:
            raise ValueError('Changed search checkpoint')
        for obs in read(result['search_path'])['state']['observations']:
            if checksum(obs['raw_trial_path']) != obs['raw_trial_sha256']:
                raise ValueError('Changed queried trajectory')
    for path in ROOT.glob('*.py'):
        add(path)
    for path in (ROOT/'tasktol').rglob('*.py'):
        add(path)
    for path in (ROOT/'tests').rglob('*.py'):
        add(path)
    for path in ('pyproject.toml','uv.lock','AGENTS.md',
                 'experiment_records/2026-10-12_pre_four_cbo_extra16',
                 'experiment_records/2026-10-12_post_cohort_extra8',
                 'experiment_records/2026-10-12_tolerance_cohort',
                 'experiment_records/2026-10-13_pre_cbo_archive_and_continuous_design',
                 'analysis_results/spearmint_reference/python3',
                 'analysis_results/spearmint_reference/provenance.json'):
        add(ROOT/path)
    output.mkdir(parents=True)
    emit(output/'analysis.json', analyze(summary))
    emit(output/'snapshot_manifest.json', dict(schema_version=1,
        source=str(SOURCE), cases=300, runs=1200, physics_steps=0,
        source_completion_sha256=checksum(SOURCE/'completion.json'),
        files={str(p.relative_to(ROOT)):checksum(p) for p in sorted(files)},
        storage_scope='private same-disk archive; not an offsite backup',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        git_diff=subprocess.check_output(['git','diff','--binary'],cwd=ROOT,text=True)))
    archive = output/'results_snapshot.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for path in sorted(files | {output/'analysis.json',output/'snapshot_manifest.json'}):
            tar.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
    expected = read(output/'snapshot_manifest.json')['files']
    expected.update({str(p.relative_to(ROOT)):checksum(p) for p in
                     (output/'analysis.json', output/'snapshot_manifest.json')})
    with tarfile.open(archive,'r:gz') as tar:
        for name,sha in expected.items():
            if hashlib.file_digest(tar.extractfile(name),'sha256').hexdigest() != sha:
                raise ValueError('Archive integrity check failed: '+name)
    emit(output/'archive_metadata.json',dict(complete=True, archive=str(archive),
        archive_sha256=checksum(archive),bytes=archive.stat().st_size, source_files=len(files),
        snapshot_manifest_sha256=checksum(output/'snapshot_manifest.json'),
        analysis_sha256=checksum(output/'analysis.json'), archive_contents_verified=True))
    print(read(output/'archive_metadata.json'),flush=True)


if __name__ == '__main__':
    main()
