"""Complete failed paired cases with BoTorch's standard first-success retries.

Successful first-attempt fits are identical to the original configuration.
Failed cases are rerun fresh, including paired random evaluations and timing.
The original experiment and its failed checkpoints remain untouched.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

from tasktol.data.annotation_io import write_json
import botorch_joint_search as engine
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import read, sha

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'analysis_results/dsp_random_60_extra32_paired_20261023'
OUTPUT = ROOT/'analysis_results/dsp_random_60_retry5_20261023'
PROTOCOL = ROOT/'experiment_records/2026-10-23_dsp_random_60/fit_retry_zh.md'


def retry_factory(original, trace):
    def fit(mll, *args, **kwargs):
        optimizer = kwargs['optimizer']
        def logged(*a, **kw):
            result = optimizer(*a, **kw)
            trace.append(dict(model=type(mll).__name__, status=result.status.name,
                iterations=int(result.step), message=result.message))
            return result
        kwargs.update(max_attempts=5, optimizer=logged)
        return original(mll, *args, **kwargs)
    return fit


def main():
    os.environ.update(_THREAD_ENV)
    experiment = runpy.run_path(str(ROOT/'benchmark_dsp_random_60.py'))
    old = read(SOURCE/'manifest.json')
    experiment['verify'](old)
    manifest = deepcopy(old)
    manifest['settings']['model_fit_max_attempts'] = 5
    manifest['retry_policy'] = 'official BoTorch first-success max_attempts=5; not best-of-five'
    manifest['retry_parent_manifest'] = dict(path=str(SOURCE/'manifest.json'), sha256=sha(SOURCE/'manifest.json'))
    manifest['code_sha256'].update({str(Path(__file__).resolve()): sha(__file__), str(PROTOCOL): sha(PROTOCOL)})
    immutable_json(OUTPUT/'manifest.json', manifest)
    # The manifest always fixes all60; only cases that actually failed are run.
    errors = read(SOURCE/'summary.json')['errors']
    lookup = {c['case']: c for c in manifest['cases']}
    reports = []
    for failure in errors:
        if failure['error'] != 'All attempts to fit the model have failed.':
            raise ValueError('Non-fitting error requires separate diagnosis')
        trace = []
        with patch.object(engine, 'fit_gpytorch_mll', retry_factory(engine.fit_gpytorch_mll, trace)):
            report = experiment['run_case']((lookup[failure['case']], manifest, str(OUTPUT)))
        if trace:
            write_json(OUTPUT/'cases'/failure['case']/'fit_attempts.json', dict(
                attempts=trace, policy='first success, up to five official attempts',
                all_attempt_time_included_in_query_selection=True))
        reports.append(report)
    write_json(OUTPUT/'recovery_summary.json', dict(complete=True, cases=reports,
        parent_manifest_sha256=sha(SOURCE/'manifest.json'), manifest_sha256=sha(OUTPUT/'manifest.json')))
    print(json.dumps(dict(event='recovered', cases=[r['case'] for r in reports])), flush=True)


if __name__ == '__main__':
    main()
