from benchmark_custom_velocity_post_pre import attach_observation, exported, physical_caps


def test_post_coordinates_never_masquerade_as_physical_pre_and_resume_is_preserved():
    config = dict(search_stage='postgrasp', fixed_pre_caps_deg=[0.]*6)
    caps = [12., 3., 0., 0., 0., 0.]
    pre, post = physical_caps(config, caps)
    row = dict(index=2, pre_caps_deg=caps, success=True, velocity_rad_s=.2)
    physical = dict(pre_caps_deg=pre, post_caps_deg=post, success=True, velocity_rad_s=.2)
    raw = dict(rollout=dict(standard_metrics=dict(velocity_rad_s=.2, sigma_min=.03),
                           release_statistics={}))
    attach_observation(row, physical, config, caps, raw)
    assert row['pre_caps_deg'] == caps  # Required by unchanged GP resume validation.
    assert row['actual_pre_caps_deg'] == [0.]*6
    assert exported(row)['pre_caps_deg'] == [0.]*6
    assert exported(row)['post_caps_deg'] == caps
    assert row['metrics']['sigma_min'] == .03


def test_pre_freezes_the_selected_post_and_sigma_is_not_a_selection_objective():
    from benchmark_post_then_pre_clearance import best_observation
    config = dict(search_stage='pregrasp', fixed_post_caps_deg=[7., 4., 0., 0., 0., 0.])
    pre, post = physical_caps(config, [1.]*6)
    assert pre == [1.]*6 and post == config['fixed_post_caps_deg']
    rows = [dict(index=0, success=True, velocity_rad_s=.2, metrics=dict(sigma_min=.01)),
            dict(index=1, success=True, velocity_rad_s=.21, metrics=dict(sigma_min=.2)),
            dict(index=2, success=False, velocity_rad_s=None, metrics=dict(sigma_min=.3))]
    assert best_observation(rows) is rows[0]
    assert exported(None) is None
