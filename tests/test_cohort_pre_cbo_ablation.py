from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_cohort_pre_cbo_ablation import (
    ARMS, LEGACY_SELF_COLLISION_CODE, audit_case, request_shutdown,
    resume_self_collision_manifest, run_arm, run_case,
)
from benchmark_paper_cbo import pack
from benchmark_stage_joint_search import read, sha
from benchmark_stage_tolerance_corners import initial_design
from benchmark_three_model_uncensored import FullTableThreeModelSearch
from prepare_spearmint_reference import DEFAULT_CACHE
from tests.test_post_then_pre_clearance import config, fake_raw


def backend(c, caps, **kwargs):
    raw = fake_raw(c, caps, **kwargs)
    if sum(caps)>30:
        raw['rollout']['robot_table_clearance']['distribution']['minimum_m']=-.001
        raw['reason']='robot_table_collision'
    raw['rollout']['counterfactual_result']=dict(domain_randomization=dict(seed=1),
        evaluation=dict(optimizer_feasible=True,trajectory_complete=True,
                        kinematic_feasible_without_table=True))
    from benchmark_post_then_pre_clearance import trial_file
    write_json(trial_file(c,caps),raw)
    return raw


def inputs(tmp_path):
    c=config(tmp_path/'pre','pregrasp')
    raw=backend(c,[0]*6)
    from benchmark_post_then_pre_clearance import trial_file
    case=dict(case=c['case_id'],task_id='test',seed=0,group='hard',config=c,
        source_label=dict(raw_trial_path=str(trial_file(c,[0]*6)),velocity_rad_s=raw['velocity_rad_s']))
    design=initial_design([30,30,0,0,0,0],[1,0,0])
    design['grid_point_count']=49
    manifest=dict(settings=dict(additional_budget=16,master_seed=12,burnin=2,mcmc_iters=2,
                               cache=str(DEFAULT_CACHE.resolve())),code_sha256={},source_post_labels_sha256='source')
    return case,design,manifest


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author source unavailable')
def test_four_live_arms_extra16_shared_initials_and_negative_clearance(tmp_path):
    case,design,manifest=inputs(tmp_path)
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=backend):
        results=[run_arm(case,design,manifest,arm) for arm in ARMS]
        audit=audit_case(case,design,manifest,results)
    assert audit['complete'] and audit['runs']==4
    for result in results:
        assert result['adaptive_queries']==16
        assert result['queries']==len(design['initial_caps_deg'])+16
        assert result['post_caps_deg']==case['config']['fixed_post_caps_deg']
        annotation = result['tolerance_annotation']
        assert annotation['search_post_caps_deg']==result['post_caps_deg']
        assert annotation['post_caps_deg']==result['post_caps_deg']
        assert annotation['actual_post_release_peaks_deg']==[v/2 for v in result['post_caps_deg']]
        assert annotation['pre_caps_deg']==result['pre_caps_deg']
        assert annotation['actual_pre_release_peaks_deg']==[v/2 for v in result['pre_caps_deg']]
        assert result['observed_table_only_failure_speeds']>0
        if result['arm'] in ('a','t0'):
            assert result['used_table_only_failure_speeds']==0
        else:
            assert result['used_table_only_failure_speeds']>0


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author source unavailable')
def test_t1_interrupted_resume_same_model_rng_and_queries(tmp_path):
    whole_case,design,manifest=inputs(tmp_path/'whole')
    resume_case,_,_=inputs(tmp_path/'resumed')
    with patch('benchmark_post_then_pre_clearance.run_trial',side_effect=backend):
        whole_result=run_arm(whole_case,design,manifest,'t1')
        original=FullTableThreeModelSearch.ask
        def interrupted(s):
            if len(s.state['observations'])==7: raise InterruptedError('test interruption')
            return original(s)
        with patch.object(FullTableThreeModelSearch,'ask',interrupted):
            with pytest.raises(InterruptedError):run_arm(resume_case,design,manifest,'t1')
        resumed_result=run_arm(resume_case,design,manifest,'t1')
    states=[read(r['search_path'])['state'] for r in (whole_result,resumed_result)]
    for state in states:
        for row in state['observations']:row.pop('raw_trial_path')
    assert states[0]==states[1]


def completed_gate(tmp_path):
    write_json(tmp_path/'manifest.json',dict(input='frozen'))
    write_json(tmp_path/'summary.json',dict(complete=True))
    write_json(tmp_path/'pre_labels.json',dict(complete=True))
    write_json(tmp_path/'audit.json',dict(complete=True,cases=300,runs=1200,
        summary_sha256=sha(tmp_path/'summary.json'),labels_sha256=sha(tmp_path/'pre_labels.json'),
        manifest_sha256=sha(tmp_path/'manifest.json')))
    write_json(tmp_path/'completion.json',dict(complete=True,cases=300,runs=1200,
        audit_sha256=sha(tmp_path/'audit.json')))


def test_shutdown_only_after_audited_completion_and_never_twice(tmp_path):
    completed_gate(tmp_path)
    with patch('benchmark_cohort_pre_cbo_ablation.os.sync'), \
         patch('benchmark_cohort_pre_cbo_ablation.subprocess.run',return_value=
               SimpleNamespace(returncode=0,stdout='',stderr='')) as command:
        request_shutdown(tmp_path)
        assert command.call_count==1
        assert command.call_args.args[0]==['/usr/sbin/shutdown','-h','+1']
        request_shutdown(tmp_path)
        assert command.call_count==1
    assert read(tmp_path/'shutdown.json')['status']=='scheduled'


def test_shutdown_refuses_incomplete_or_changed_outputs(tmp_path):
    completed_gate(tmp_path)
    write_json(tmp_path/'pre_labels.json',dict(complete=False))
    with patch('benchmark_cohort_pre_cbo_ablation.subprocess.run') as command:
        with pytest.raises(ValueError,match='Shutdown blocked'):request_shutdown(tmp_path)
        assert not command.called


def test_shutdown_marker_cancels_without_attempting_command(tmp_path):
    write_json(tmp_path/'NO_SHUTDOWN',dict(cancel=True))
    with patch('benchmark_cohort_pre_cbo_ablation.subprocess.run') as command:
        request_shutdown(tmp_path)
        assert not command.called
    assert read(tmp_path/'shutdown.json')['status']=='cancelled'


def test_versioned_resume_preserves_original_manifest_and_rejects_other_changes(tmp_path):
    original = dict(code_sha256=dict(LEGACY_SELF_COLLISION_CODE, unchanged='original'),
                    cases=[], settings=dict(additional_budget=16), backend_code_sha256='same')
    write_json(tmp_path/'manifest.json', original)
    checksum = sha(tmp_path/'manifest.json')
    current = deepcopy(original)
    for p in LEGACY_SELF_COLLISION_CODE:
        current['code_sha256'][p] = 'patched_'+p
    manifest = resume_self_collision_manifest(tmp_path, current)
    assert manifest['code_sha256'] == original['code_sha256']
    assert manifest['runtime_code_sha256'] == current['code_sha256']
    assert sha(tmp_path/'manifest.json') == checksum
    assert resume_self_collision_manifest(tmp_path, current) == manifest
    changed = deepcopy(current)
    changed['settings']['additional_budget'] = 32
    with pytest.raises(ValueError, match='cannot change'):
        resume_self_collision_manifest(tmp_path, changed)
    changed = deepcopy(current)
    changed['code_sha256']['unchanged'] = 'other change'
    with pytest.raises(ValueError, match='cannot change'):
        resume_self_collision_manifest(tmp_path, changed)
    changed = deepcopy(current)
    changed['code_sha256'][next(iter(LEGACY_SELF_COLLISION_CODE))] = 'changed_again'
    with pytest.raises(ValueError, match='Changed self-collision resume patch'):
        resume_self_collision_manifest(tmp_path, changed)


def test_completed_case_is_reaudited_without_running_or_rewriting(tmp_path):
    case, design, manifest = inputs(tmp_path)
    root = __import__('pathlib').Path(case['config']['root']).parent
    manifest['backend_code_sha256'] = 'backend'
    write_json(root/'pre/initial_design.json', design)
    audit = dict(complete=True, case=case['case'], runs=4)
    write_json(root/'case_audit.json', audit)
    for arm in ARMS:
        write_json(root/f'selection_{arm}.json', dict(arm=arm))
    before = {str(p):sha(p) for p in root.glob('*.json')}
    with patch('benchmark_cohort_pre_cbo_ablation.code_fingerprint', return_value='backend'), \
         patch('benchmark_cohort_pre_cbo_ablation.audit_case', return_value=audit) as check, \
         patch('benchmark_cohort_pre_cbo_ablation.probe_design') as probe, \
         patch('benchmark_cohort_pre_cbo_ablation.run_arm') as run:
        assert run_case((case, manifest)) == audit
    assert check.called and not probe.called and not run.called
    assert before == {str(p):sha(p) for p in root.glob('*.json')}


def self_collision_backend(c, caps, **kwargs):
    raw = backend(c, caps, **kwargs)
    if sum(caps) >= 40:
        raw.update(success=False, task_success=False, trajectory_complete=False,
                   reason='robot_self_collision', velocity_rad_s=None)
        raw['rollout']['executor_finished'] = False
        raw['rollout']['task_success'] = False
        raw['rollout']['counterfactual_result']['evaluation'].update(
            trajectory_complete=False, kinematic_feasible_without_table=False,
            motion_failure_reasons=['robot_self_collision'])
        from benchmark_post_then_pre_clearance import trial_file
        write_json(trial_file(c, caps), raw)
    return raw


@pytest.mark.skipif(not (DEFAULT_CACHE/'provenance.json').exists(),reason='Author source unavailable')
def test_four_arms_accept_self_collision_and_never_fit_its_prefix(tmp_path):
    case, design, manifest = inputs(tmp_path)
    with patch('benchmark_post_then_pre_clearance.run_trial', side_effect=self_collision_backend):
        results = [run_arm(case, design, manifest, arm) for arm in ARMS]
        assert audit_case(case, design, manifest, results)['complete']
    for result in results:
        state = read(result['search_path'])['state']
        failures = {o['index'] for o in state['observations'] if o['reason']=='robot_self_collision'}
        assert failures
        for o in state['observations']:
            if o['index'] in failures:
                assert o['solver_pass'] is False
                assert o['observed_velocity_rad_s'] is None
                assert o['minimum_clearance_m'] is None
        for diagnostic in state['diagnostics']:
            assert not failures.intersection(diagnostic['objective_indices'])
            if result['arm'] in ('t0','t1'):
                assert not failures.intersection(diagnostic['clearance_indices'])
                seen = {o['index'] for o in state['observations'][:diagnostic['after_queries']]}
                assert failures.intersection(seen).issubset(diagnostic['solver_indices'])
