"""Finalize the frozen experiment, explicitly excluding unsupported long plans.

No runtime exception is relabeled as an infeasible trajectory.  Only the
documented segmented-plan/FK schema error is accepted by this recovery step.
"""
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_dimension_budget import OUTPUT, analyze, extra_reference, parallel
from benchmark_stage_joint_search import read, sha


def finalize(output=OUTPUT, workers=10):
    manifest = read(output/'manifest.json')
    excluded = []
    for record in manifest['extra']:
        root = output/'extra'/record['case']
        summary = root/'search_summary.json'
        if summary.exists():
            saved=read(summary)
            status=saved['status']
            if status=='backend_configuration_error':
                if sha(saved['raw_probe_path']) != saved['raw_probe_sha256']:
                    raise ValueError('Changed unsupported probe')
                excluded.append(record['case'])
            elif status!='searches_complete':
                raise ValueError(f'Unexpected recovery status: {status}')
            continue
        probe=root/'post/trials/baseline_30.json'
        row=read(probe)
        if (record['semantic_subtask_count']<=1 or not row['runtime_error'] or
                row.get('error')!="KeyError: 'sqp_subtask_stage_release_extrema_deg'"):
            raise ValueError(f'Unexpected or unfinished experiment: {record["case"]}')
        write_json(summary,dict(case=record['case'],status='backend_configuration_error',
            selected_post_caps_deg=None, semantic_subtask_index=record['semantic_subtask_index'],
            error=row['error'],raw_probe_path=str(probe.resolve()),raw_probe_sha256=sha(probe),
            interpretation='segmented live plan produces only first subtask; no full FK trajectory; excluded from search metrics'))
        excluded.append(record['case'])
    recovery=dict(finalizer_sha256=sha(__file__),original_manifest_sha256=sha(output/'manifest.json'),
        excluded=excluded,successful_search_cases=len(manifest['extra'])-len(excluded),
        task_failure_labels_assigned=False)
    write_json(output/'recovery.json',recovery)
    write_json(output/'completion_extra.json',dict(complete=True,attempted=len(manifest['extra']),**recovery))
    parallel([(str(output),r,manifest) for r in manifest['extra']],extra_reference,output,'reference',workers)
    print(analyze(output,manifest,include_extra=True),flush=True)
    write_json(output/'completion.json',dict(complete=True,attempted_cases=len(manifest['source_cases'])+len(manifest['extra']),
        validated_search_cases=len(manifest['source_cases'])+recovery['successful_search_cases'],
        unsupported_long_cases=excluded))


if __name__=='__main__':
    finalize()
