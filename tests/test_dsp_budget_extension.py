from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip('botorch')

from tasktol.data.annotation_io import write_json
import benchmark_dsp_budget_extension as experiment
from benchmark_stage_joint_search import read, sha


def saved_state(count=48):
    rows = [dict(index=i, query_index=i, success=True, velocity_rad_s=.3-i*.001,
        actual_pre_caps_deg=[i/2]+[0.]*5, actual_post_caps_deg=[0.]*6)
        for i in range(count+1)]
    return dict(state=dict(configuration={'seed': 123}, initial_queries=1,
        normalization={'velocity_scale': .1}, observations=rows,
        diagnostics=[{'after_queries': i} for i in range(1, count+1)]),
        query_timings=[dict(fit_seconds=1., acquisition_seconds=2., feedback_seconds=3.)
            for _ in range(count)])


def test_seed_copies_complete_prefix_without_reclassifying_as_initial_or_rewriting(tmp_path, monkeypatch):
    old_path = tmp_path/'old.json'
    old = saved_state(16)
    write_json(old_path, old)
    old_hash = sha(old_path)
    case = dict(case='task/seed_1')
    manifest = dict(settings={'additional_budget': 48}, policy={}, code_sha256={},
        continuation_prefixes={case['case']: dict(search_path=str(old_path))})
    monkeypatch.setattr(experiment, 'verify', lambda m: None)
    output = tmp_path/'new'
    experiment.seed_checkpoint(case, manifest, output)
    checkpoint = output/'cases'/case['case']/'search.json'
    saved = read(checkpoint)
    assert saved['state'] == old['state'] and saved['query_timings'] == old['query_timings']
    assert saved['state']['initial_queries'] == 1
    # A resumed extension must not be reset back to 16 or overwrite the source.
    saved.update(saved_state(32))
    write_json(checkpoint, saved)
    resumed_hash = sha(checkpoint)
    experiment.seed_checkpoint(case, manifest, output)
    assert sha(checkpoint) == resumed_hash and sha(old_path) == old_hash


@pytest.mark.parametrize('part', ['observations', 'diagnostics', 'normalization', 'timings'])
def test_changed_prefix_rejected(part):
    old, new = saved_state(16), saved_state(48)
    if part == 'timings':
        new['query_timings'][0]['fit_seconds'] += 1.
    elif part == 'normalization':
        new['state'][part]['velocity_scale'] += 1.
    else:
        new['state'][part][0]['tampered'] = True
    with pytest.raises(ValueError, match='prefix'):
        experiment.assert_prefix(new, old)


def test_milestones_use_only_their_prefix_and_report_costs(monkeypatch):
    saved = saved_state()
    case = dict(history=saved['state']['observations'][:1],
        t1=dict(best={'velocity_rad_s': .27}))
    monkeypatch.setattr(experiment, 'peak_annotation', lambda row: {'velocity': row['velocity_rad_s']})
    rows = experiment.budget_rows(case, saved)
    assert [r['extra_budget'] for r in rows] == [16, 32, 48]
    assert [r['best']['index'] for r in rows] == [16, 32, 48]
    assert rows[0]['since16_timings']['total_seconds'] == 0.
    assert rows[1]['since16_timings']['total_seconds'] == 16*6.
    assert rows[2]['cumulative_timings']['total_seconds'] == 48*6.
    assert rows[0]['gain_vs_dsp16_pct'] == 0.
    assert all(a['best']['velocity_rad_s'] >= b['best']['velocity_rad_s'] for a,b in zip(rows, rows[1:]))
    summary = experiment.summarize([dict(comparison={'budgets': rows})])
    assert summary['48']['mean_model_seconds'] == 48*3.
    assert summary['16']['worse_by_more_than_0p1_pct'] == 1


def test_budget_worker_reuses_existing_formal_worker():
    source = Path('benchmark_dsp_budget_extension.py').read_text()
    assert 'report = literature.run_case(job)' in source
    assert '_setup_trial(' not in source and 'run_counterfactual_trial(' not in source
