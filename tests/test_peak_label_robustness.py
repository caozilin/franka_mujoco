from copy import deepcopy

import numpy as np
import pytest

from benchmark_peak_label_robustness import compare, local_requests, result_peaks, with_caps
from tasktol.counterfactual.runner import CounterfactualTrialSpec


def test_contraction_keeps_subtask_and_signed_caps_separate():
    spec = CounterfactualTrialSpec(sqp_loss_weights=(1.,0.,1.))
    caps = [[0,10.123456789,0,0,0,0], [0,0,0,0,3.125,0]]
    result = with_caps(spec,caps)
    assert result.sqp_subtask_stage_negative_limits_deg == (((0.,0.,0.),(0.,0.,3.125)),)
    assert result.sqp_subtask_stage_positive_limits_deg == (((10.123456789,0.,0.),(0.,0.,0.)),)
    assert result.sqp_loss_weights == (1.,0.,1.)
    assert with_caps(spec,np.zeros((2,6))).controller_mode == 'sqp_specific'
    with pytest.raises(ValueError):
        with_caps(spec,np.full((2,6),30.01))


def test_local_design_retains_dormant_allowed_directions_but_not_forbidden_ones():
    center = np.zeros((2,6)); center[0,0]=29
    allowed = np.zeros((2,6),bool); allowed[0,:2]=True
    requests = local_requests(center,allowed)
    assert requests == local_requests(center,allowed)
    assert any(r['caps'][0][1]==3 for r in requests)
    assert any(r['caps'][0][0]==30 for r in requests)
    for row in requests:
        caps = np.array(row['caps'])
        assert np.all(np.abs(caps-center)<=3)
        assert np.all(caps[~allowed]==0)
        assert np.all((caps>=0)&(caps<=30))


def test_metrics_equal_is_not_evidence_of_exact_trajectory_equality():
    original = dict(summary=dict(complete=True,qualified=True,velocity_rad_s=.2),
        trace=dict(q_with_final=[[0.,0.],[1.,1.]]),
        result=dict(evaluation=dict(optimizer_statuses=['ok'])))
    perturbed = deepcopy(original)
    perturbed['trace']['q_with_final'][1][0] += 1e-7
    stats = compare(original,perturbed)
    assert not stats['q_bitwise_equal'] and stats['q_within_1e_6_rad']
    assert stats['velocity_change_pct'] == 0
    perturbed['summary']['complete'] = False
    perturbed['summary']['velocity_rad_s'] = None
    assert compare(original,perturbed)['max_q_difference_rad'] is None


def test_release_envelope_uses_signed_peaks_and_only_clips_numerical_overflow():
    raw = dict(evaluation=dict(sqp_subtask_stage_release_extrema_deg=[
        {s:dict(negative=[1.,2.,3.],positive=[4.,5.,30.+1e-9])
         for s in ('pregrasp','postgrasp')}]))
    assert result_peaks(raw)[0].tolist() == [1.,4.,2.,5.,3.,30.]
    raw['evaluation']['sqp_subtask_stage_release_extrema_deg'][0]['pregrasp']['positive'][2]=31
    with pytest.raises(ValueError):
        result_peaks(raw)
