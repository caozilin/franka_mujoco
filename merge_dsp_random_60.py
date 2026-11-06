"""Publish the complete paired cohort with explicit original/retry provenance."""
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_dsp_random_60 import aggregate
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import read, sha

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT/'analysis_results/dsp_random_60_extra32_paired_20261023'
RETRY = ROOT/'analysis_results/dsp_random_60_retry5_20261023'
OUTPUT = ROOT/'analysis_results/dsp_random_60_final_20261023'


def combine(original, recovered, cases):
    expected = {c['case'] for c in cases}
    errors = {e['case'] for e in original['errors']}
    reports = {r['case']: r for r in original['cases']}
    replacement = {r['case']: r for r in recovered['cases']}
    if (set(reports) & errors or set(reports) | errors != expected
            or set(replacement) != errors or not all(r['complete'] for r in replacement.values())):
        raise ValueError('Incomplete or unpaired recovery; never drop failed cases')
    reports.update(replacement)
    return [reports[c] for c in sorted(expected)]


def main():
    base = read(ORIGINAL/'manifest.json')
    original = read(ORIGINAL/'summary.json')
    retry = read(RETRY/'recovery_summary.json')
    reports = combine(original, retry, base['cases'])
    if len(reports) != 60:
        raise ValueError('Require all60')
    recovered = {r['case'] for r in retry['cases']}
    origins = {}
    for report in reports:
        source = RETRY if report['case'] in recovered else ORIGINAL
        directory = source/'cases'/report['case']
        if report != read(directory/'report.json'):
            raise ValueError('Changed source report')
        origins[report['case']] = dict(directory=str(directory),
            manifest_path=str(source/'manifest.json'), manifest_sha256=sha(source/'manifest.json'),
            report_path=str(directory/'report.json'), report_sha256=sha(directory/'report.json'),
            fit_policy='official first-success up to5' if source == RETRY else 'first attempt accepted')
    manifest = dict(base, report_origins=origins,
        publication='first-success CBO; completed first-attempt results retained, failed cases replayed with official fit retries',
        source_experiments={str(p): sha(p) for p in (
            ORIGINAL/'manifest.json', ORIGINAL/'summary.json', RETRY/'manifest.json', RETRY/'recovery_summary.json')},
        original_errors=original['errors'], recovered_cases=sorted(recovered),
        merge_script=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)))
    immutable_json(OUTPUT/'manifest.json', manifest)
    summary = dict(complete=True, expected_cases=60, completed_cases=60, errors=[],
        original_errors=original['errors'], recovered_cases=sorted(recovered),
        cases=reports, comparison=aggregate(reports),
        timing_scope='per-case paired search cost; original and retry run provenance retained')
    write_json(OUTPUT/'summary.json', summary)
    write_json(OUTPUT/'completion.json', dict(complete=True, cases=60,
        manifest_sha256=sha(OUTPUT/'manifest.json'), summary_sha256=sha(OUTPUT/'summary.json')))
    print(dict(complete=True, cases=60, recovered=sorted(recovered)), flush=True)


if __name__ == '__main__':
    main()
