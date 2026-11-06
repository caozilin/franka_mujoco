from copy import deepcopy

import pytest

from tasktol.data.annotation_io import write_json
from archive_cohort_pre_cbo_results import ARMS, analyze


def test_prefix_comparison_counts_only_qualified_points_and_initials(tmp_path):
    results = []
    for arm in ARMS:
        observations = [dict(success=True,velocity_rad_s=1.),
                        dict(success=False,velocity_rad_s=None,observed_velocity_rad_s=.01)]
        observations += [dict(success=True,velocity_rad_s=.9) for _ in range(8)]
        observations += [dict(success=True,velocity_rad_s=.8) for _ in range(8)]
        path = tmp_path/(arm+'.json')
        write_json(path,dict(state=dict(observations=observations)))
        results.append(dict(case='test/0',arm=arm,search_path=str(path),
            initial_queries=2,queries=18,velocity_rad_s=.8,domain_exhausted=False,
            model_seconds=1.,domain_size=100,group='hard'))
    value = analyze(dict(results=results))
    curve = value['arms']['t1']['curves']['all']
    assert curve['0']['matched_reference'] == 0
    assert curve['8']['mean_gap_pct'] == pytest.approx(12.5)
    assert curve['16']['matched_reference'] == 1
    assert value['arms']['t1']['tail_8_to_16']['mean_gain_pct'] == pytest.approx(100/9)
    assert value['pairs']['t1_vs_a']['8']['tied'] == 1
    bad = deepcopy(results)
    bad[0]['velocity_rad_s'] = .7
    with pytest.raises(ValueError,match='Selection differs'):
        analyze(dict(results=bad))
    with pytest.raises(ValueError,match='Missing paired arm'):
        analyze(dict(results=results[:-1]))
