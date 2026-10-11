import hashlib
import math
from pathlib import Path

import pytest

from tasktol.simulation.nominal_plan_table import (
    ROTATION_SCORE_POLICY, nominal_selection_score, rank_nominal_observations,
    write_record, digest,
)
from tune_nominal_rotation_penalty import install, read_checked


@pytest.mark.parametrize('seed,good_j,good_angle,other_j,other_angle', [
    (43, 4.014677937292193, 126.47047940095228, 4.625987740721335, 125.75346119615669),
    (57, 3.4522788891545684, 139.2022079107324, 4.646858678298006, 133.82137452625824),
    (86, 4.1505200184606075, 128.42840957054255, 6.630810265489836, 115.11757005498926),
    (16, 4.767064827026539, 143.1432827553237, 6.724153646434154, 132.70764130618905),
    (10, 4.365718171888271, 101.8655986501789, 4.491034715401676, 99.91408432956214),
    (93, 4.799018363417241, 151.31792737561518, 4.861180885048175, 143.321255957783),
])
def test_all_six_tradeoffs_keep_at_least_half_margin(seed, good_j, good_angle, other_j, other_angle):
    good = dict(feasible=True, total_joint_travel_rad=good_j, total_rotation_deg=good_angle)
    other = dict(feasible=True, total_joint_travel_rad=other_j, total_rotation_deg=other_angle)
    raw_margin = math.log(other_j / good_j)
    assert rank_nominal_observations([other, good]) == 1
    assert nominal_selection_score(other) - nominal_selection_score(good) >= raw_margin * .5 - 1e-12
    stronger = dict(ROTATION_SCORE_POLICY, weight=ROTATION_SCORE_POLICY['weight'] * 1.5)
    assert rank_nominal_observations([other, good], stronger) == 1


def test_install_reuses_observations_preserves_old_table_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setenv('TASKTOL_NOMINAL_PLAN_TABLE_ROOT', str(tmp_path / 'new'))
    observations = [dict(candidate_id='a', feasible=True, total_joint_travel_rad=2.),
                    dict(candidate_id='b', feasible=True, total_joint_travel_rad=1.99),
                    dict(candidate_id='failed', feasible=False, total_joint_travel_rad=None)]
    candidates = [dict(candidate_id=o['candidate_id']) for o in observations]
    identity = dict(schema_version=4, scene='test', task='test', robot_uid='panda', episode_seed=63,
                    domain_randomization_enabled=True, candidate_definitions=candidates)
    source_path = tmp_path / 'old.json'
    write_record(source_path, dict(identity=identity, entry_key=digest(identity), candidates=candidates,
                                  observations=observations, selected_index=1, complete=True))
    before = source_path.read_bytes()
    augmented = [dict(o, grasp_rotation_deg=angle, placement_rotation_deg=0., total_rotation_deg=angle)
                 for o, angle in zip(observations, (10., 160., 0.))]
    records = [dict(seed=63, source_table_path=str(source_path),
                    source_table_sha256=hashlib.sha256(before).hexdigest(), observations=augmented)]
    result = install(records, ROTATION_SCORE_POLICY)
    path = Path(result[0]['path'])
    migrated = read_checked(path)
    assert migrated['selected_index'] == 0
    assert migrated['observations'][2]['selection_score'] is None
    assert migrated['identity']['rotation_score_policy'] == ROTATION_SCORE_POLICY
    assert source_path.read_bytes() == before
    installed = path.read_bytes()
    install(records, ROTATION_SCORE_POLICY)
    assert path.read_bytes() == installed
    changed = dict(ROTATION_SCORE_POLICY, weight=1.)
    with pytest.raises(ValueError, match='Fitted policy'): install(records, changed)
    migrated['selected_index'] = 1
    write_record(path, migrated)
    with pytest.raises(ValueError, match='destination differs'): install(records, ROTATION_SCORE_POLICY)
