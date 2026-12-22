import pytest

from robust_tolerance_postprocess import verify_and_pull


def point(value):
    return [value] + [0.] * 11


def evidence(value, *, clearance=.01, travel=2., solver=True, release=.5):
    row = dict(actual_pre_caps_deg=point(value)[:6], actual_post_caps_deg=point(value)[6:],
               minimum_clearance_m=clearance, solver_pass=solver, qualified_joint_travel_rad=travel)
    raw = dict(trajectory_kinematics=dict(total_joint_travel_rad=travel), evaluation={
        "sqp_subtask_stage_release_extrema_deg":[{
            "pregrasp":{"negative":[release, 0., 0.], "positive":[0.]*3},
            "postgrasp":{"negative":[0.]*3, "positive":[0.]*3}}],
        "sqp_subtask_stage_release_sample_counts":[{"pregrasp":4, "postgrasp":4}],
    })
    return row, raw


def test_no_solution_only_returns_verified_zero_without_replaying():
    zero = evidence(0)[0]
    for maximum in (point(0), point(30)):
        result = verify_and_pull(maximum, {}, [zero], None, None)
        assert result["caps_deg"] == point(0) and result["accepted"] == zero
        assert result["stage2"] is result["stage3"] is None
    assert verify_and_pull(point(0), {}, [], None, None)["accepted"] is None


@pytest.mark.parametrize(("scores","winner"), [([.99,.96,.4],2), ([.93,.94,.9],2),
                                                ([.94,.93,.92],1)])
def test_failed_center_ranks_verified_history_and_stops(scores, winner):
    history = [evidence(i, travel=3-i/2)[0] for i in (1,2,3)]
    calls = []
    def replay(caps, stage):
        calls.append(stage)
        return evidence(caps[0], solver=False)
    result = verify_and_pull(point(30), {"caps_deg":point(4)}, history, replay, lambda _:scores)
    assert calls == ["stage2"]
    assert result["status"] == "historical_fallback"
    assert result["caps_deg"] == point(winner)


@pytest.mark.parametrize(("clearance","distance","status"), [
    (.009995,2.0015,"adopted"),
    (.009989,2.,"pull_failed_regression"),
    (.01,2.0021,"pull_failed_regression"),
    (.004,2.,"pull_failed_safety"),
])
def test_single_combined_replay_for_paper_clearance_and_relative_travel(clearance, distance, status):
    calls = []
    def replay(caps, stage):
        calls.append((stage, caps))
        return (evidence(1) if stage == "stage2" else
                evidence(30, clearance=clearance, travel=distance))
    result = verify_and_pull(point(30), {"caps_deg":point(1)}, [], replay, None)
    assert calls == [("stage2",point(1)), ("stage3",point(30))]
    assert result["status"] == status
    assert result["caps_deg"] == point(30 if status=="adopted" else 1)


def test_no_slack_stops_after_one_center():
    result = verify_and_pull(point(30), {"caps_deg":point(1)}, [],
                             lambda caps, stage:evidence(caps[0], release=.991), None)
    assert result["status"] == "no_slack_axes" and result["stage3"] is None
