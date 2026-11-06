import pytest

from merge_dsp_random_60 import combine


def test_merge_replaces_only_failed_case_not_by_best_performance():
    a, b = dict(case='a', complete=True, velocity=.2), dict(case='b', complete=True, velocity=.9)
    original = dict(cases=[a], errors=[dict(case='b')])
    assert combine(original, dict(cases=[b]), [dict(case='a'), dict(case='b')]) == [a, b]


def test_merge_never_silently_drops_failed_or_pending_cases():
    with pytest.raises(ValueError, match='Incomplete'):
        combine(dict(cases=[dict(case='a')], errors=[dict(case='b')]), dict(cases=[]),
            [dict(case='a'), dict(case='b')])
    with pytest.raises(ValueError, match='Incomplete'):
        combine(dict(cases=[dict(case='a')], errors=[]), dict(cases=[]),
            [dict(case='a'), dict(case='pending')])
