from copy import deepcopy

import pytest

pytest.importorskip('botorch')

from tasktol.data.annotation_io import write_json
from audit_search_improvements import audit_exact
from benchmark_joint_pre_post_t1_60 import best_row
from benchmark_stage_joint_search import digest, sha


def fixture(tmp_path):
    root = tmp_path/'audit'
    raw = tmp_path/'raw.json'
    write_json(raw, {'evaluation': 'frozen'})
    observation = dict(success=True, velocity_rad_s=.2, index=0,
        actual_pre_caps_deg=[0.]*6, actual_post_caps_deg=[30.]*6,
        raw_trial_path=str(raw), raw_trial_sha256=sha(raw))
    state = dict(observations=[deepcopy(observation) for _ in range(17)], rng=[1, 2, 3])
    source = tmp_path/'source'
    write_json(source/'manifest.json', {})
    reference = source/'search.json'
    write_json(reference, dict(state=state))
    case = dict(case='task/seed_0', t1_search_path=str(reference),
        t1_search_sha256=sha(reference), history=[observation])
    manifest = dict(source=str(source), source_manifest_sha256=sha(source/'manifest.json'),
        code_sha256={}, cases=[case], methods=['memoized'])
    directory = root/'cases'/case['case']
    checkpoint = directory/'memoized/search.json'
    write_json(checkpoint, dict(state=state, timings=[dict(cache=None) for _ in range(17)]))
    row = dict(checkpoint_sha256=sha(checkpoint), source_state_sha256=digest(state),
        current_state_sha256=digest(state), exact_coordinates=True, exact_final_state=True,
        best=best_row(state['observations']), initial_queries=1, extra_queries=16, queries=17)
    write_json(directory/'memoized/report.json', row)
    report = dict(case=case['case'], methods=dict(memoized=row))
    write_json(directory/'report.json', report)
    write_json(root/'manifest.json', manifest)
    write_json(root/'summary.json', dict(complete=True, errors=[], cases=[report]))
    write_json(root/'completion.json', dict(cases=1, manifest_sha256=sha(root/'manifest.json'),
        summary_sha256=sha(root/'summary.json')))
    return root, raw, reference, checkpoint


def test_exact_audit_checks_full_state_and_frozen_feedback(tmp_path):
    root, _, _, _ = fixture(tmp_path)
    result = audit_exact(root)
    assert result['cases'] == 1 and result['additional_queries'] == 16
    assert result['feedback_files_verified'] == 1
    assert result['exact_full_states'] and result['new_physical_evaluations'] == 0


@pytest.mark.parametrize('target', ['feedback', 'reference', 'checkpoint'])
def test_exact_audit_rejects_changed_evidence(tmp_path, target):
    root, raw, reference, checkpoint = fixture(tmp_path)
    write_json(dict(feedback=raw, reference=reference, checkpoint=checkpoint)[target], {'changed': True})
    with pytest.raises((ValueError, KeyError)):
        audit_exact(root)
