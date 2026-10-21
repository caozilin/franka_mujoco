from copy import deepcopy

import numpy as np
import pytest

from benchmark_joint_pre_post_t1_60 import (
    joint_initial_design, result_outcome, physical_row, validate_source_metadata,
)
from benchmark_paper_cbo import pack, unpack
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousPrePostT1Search
from tests.test_three_model_cbo import outcome


def test_four_face_initialization_is_exact_and_stably_deduplicated():
    pre = [30, 30, 30, 30, 30, 30]
    post = list(pre)
    design = joint_initial_design(pre, post)
    assert design == joint_initial_design(pre, post)
    assert design['raw_initial_count'] == 56
    assert design['unique_initial_count'] == 52
    assert design['initial_caps_deg'][0] == [0.] * 6 + post
    assert len({tuple(p) for p in design['initial_caps_deg']}) == 52
    for zero_or_full in ([0.] * 6, pre):
        assert zero_or_full + [0.] * 6 in design['initial_caps_deg']
        assert zero_or_full + post in design['initial_caps_deg']
    assert any(len(g) == 2 for g in design['initial_origins'])


def test_zero_dimensional_stage_and_forbidden_directions_are_preserved():
    design = joint_initial_design([30, 0, 0, 0, 0, 0], [0.] * 6)
    assert design['effective_dimensions'] == 1
    assert design['unique_initial_count'] == 2
    assert all(not any(p[1:]) for p in design['initial_caps_deg'])
    assert joint_initial_design([0.] * 6, [0.] * 6)['unique_initial_count'] == 1
    with pytest.raises(ValueError, match='0/30'):
        joint_initial_design([15.] * 6, [30.] * 6)


def backend_result(*, complete=True, admissible=True, clearance=.006, speed=.2):
    return dict(termination_reason='kinematic_success',
        trajectory_kinematics=dict(mean_joint_velocity_rad_s=speed),
        evaluation=dict(physics_steps=0, trajectory_complete=complete,
            kinematic_feasible_without_table=admissible,
            robot_table_clearance=dict(distribution=dict(minimum_m=clearance))))


def test_complete_clearance_failure_retains_speed_but_partial_does_not():
    row = result_outcome(backend_result(clearance=-.001))
    assert not row['success'] and row['solver_pass']
    assert row['observed_velocity_rad_s'] == .2
    assert row['velocity_rad_s'] is None
    assert row['minimum_clearance_m'] == -.001
    row = result_outcome(backend_result(complete=False, admissible=False))
    assert not row['solver_pass']
    assert row['observed_velocity_rad_s'] is None and row['minimum_clearance_m'] is None
    with pytest.raises(ValueError, match='finite'):
        result_outcome(backend_result(speed=float('nan')))
    raw = backend_result()
    raw['evaluation']['physics_steps'] = 1
    with pytest.raises(ValueError, match='physics'):
        result_outcome(raw)


def test_public_report_does_not_confuse_joint_model_coordinates_with_physical_pre():
    pre, post = [1.] * 6, [2.] * 6
    row = dict(pre_caps_deg=pre+post, actual_pre_caps_deg=pre, actual_post_caps_deg=post)
    assert physical_row(row)['pre_caps_deg'] == pre
    assert physical_row(row)['post_caps_deg'] == post
    assert len(row['pre_caps_deg']) == 12


def test_metadata_extension_does_not_relax_any_historical_scene_value():
    old = dict(seed=4, nominal=dict(candidate='a'), positions=[1., 2.])
    new = dict(seed=4, nominal=dict(candidate='a', reason='diagnostic'), positions=[1., 2.])
    validate_source_metadata(old, new)
    new['positions'][0] = 1.1
    with pytest.raises(ValueError, match='positions'):
        validate_source_metadata(old, new)
    with pytest.raises(ValueError, match='Missing'):
        validate_source_metadata(old, {})


@pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(), reason='Author unavailable')
def test_joint_t1_resume_has_identical_sampling_and_keeps_physical_boxes():
    design = joint_initial_design([30, 0, 0, 0, 0, 0], [0, 30, 0, 0, 0, 0])
    def make(state=None):
        return ContinuousPrePostT1Search(design['maximum_caps_deg'], 20261019,
            initial_caps=design['initial_caps_deg'], state=state, burnin=2,
            mcmc_iters=2, sobol_points=16, restarts=1, optimizer_maxiter=10)
    def feed(s, count):
        while len(s.state['observations']) < count:
            caps = s.ask()
            speed = .2 + ((caps[0]-10)**2 + (caps[7]-20)**2)/10000
            row = outcome(velocity=speed, minimum=.01)
            s.tell_outcome(caps, row)
            s.state['observations'][-1].update(actual_pre_caps_deg=caps[:6], actual_post_caps_deg=caps[6:])
        return s
    before = pack(np.random.get_state())
    n0 = design['unique_initial_count']
    whole = feed(make(), n0+2)
    partial = feed(make(), n0+1)
    resumed = feed(make(unpack(pack(deepcopy(partial.state)))), n0+2)
    assert pack(whole.state) == pack(resumed.state)
    assert pack(np.random.get_state()) == before
    for row in whole.state['observations']:
        assert row['pre_caps_deg'] == row['actual_pre_caps_deg'] + row['actual_post_caps_deg']
        assert len(row['pre_caps_deg']) == 12
    assert whole.x.shape[1] == 2
    with pytest.raises(ValueError, match='12'):
        ContinuousPrePostT1Search([30.] * 6, 1, initial_caps=[[0.] * 6, [30.] * 6])
