from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import robust_tolerance_postprocess as robust
import label_franka_robust_postprocess as runner
from sparse_tolerance_selection import Center, SparseSelection, ZERO, project


def point(*values):
    return tuple(float(v) for v in values) + (0.,) * (12-len(values))


def center(x, travel=10., clearance=.01, solver=True):
    row = dict(actual_pre_caps_deg=list(x[:6]), actual_post_caps_deg=list(x[6:]),
               minimum_clearance_m=clearance if solver else None, solver_pass=solver,
               trajectory_complete=solver, other_pass=True if solver else None)
    return Center(row, travel if solver else None)


class Posterior:
    def __init__(self, reliability=lambda x: .99, candidates=None):
        self.reliability = reliability
        self.candidates = candidates or {}

    def condition(self, trial):
        pytest.fail("Center observations must not change the frozen posterior")

    def score(self, x):
        return self.reliability(x)

    def order_scores(self, points, floor, limit):
        return [(0., 10.) for x in points]

    def propose(self, free, reference, upper, history, visited, score, log):
        x = self.candidates.get(free, project(reference, upper, free))
        return x if x not in visited and score(x) >= .95 else None


def search(ref, upper, trials, gp=None):
    calls = []

    def measure(x, stage):
        assert x not in calls
        calls.append(x)
        return trials[x]

    history = [center(ZERO).row, trials[upper].row]
    run = SparseSelection(gp or Posterior(), upper, history, ref, measure)
    return run.run(), calls


def test_full_open_at_budget_needs_no_additional_probes():
    u = point(30, 30)
    result, calls = search(center(point(0, 30)), u, {u: center(u, 10.01, .0099)})
    assert result["caps_deg"] == list(u)
    assert result["axes"] == [] and result["travel_excess_rad"] == 0.
    assert result["stage3"]["updates"] == 0 and calls == [u]


def test_joint_refinement_then_reverse_deletion_and_dedup():
    u, ref = point(30, 30), center(point(0, 4))
    x, y = point(2, 30), point(30, 5)
    gp = Posterior(candidates={(0,): x, (1,): y})
    result, calls = search(ref, u, {u: center(u, 14), x: center(x, 12), y: center(y)}, gp)
    assert result["stage3"]["order"] == [0, 1]
    assert result["caps_deg"] == list(y) and result["axes"] == [1]
    assert calls == [u, x, y]
    assert result["stage3"]["updates"] == 0
    assert [t["eligible"] for t in result["stage3"]["trace"]] == [True, False, False, True]
    assert result["stage3"]["visits"][-1]["free"] == ()


@pytest.mark.parametrize("clearance", [.009899, .004])
def test_absolute_and_relative_clearance_are_mandatory(clearance):
    u, r = point(30), point(2)
    ref = center(r, clearance=.005 if clearance < .005 else .01)
    result, _ = search(ref, u, {u: center(u, 9, clearance)})
    assert result["caps_deg"] == list(r)


def test_over_budget_center_keeps_reference_without_strict_replay():
    ref, u = center(point(2)), point(30)
    result, calls = search(ref, u, {u: center(u, 10.010001)}, Posterior(lambda x: .95))
    assert calls == [u] and result["status"] == "selected"
    assert result["caps_deg"] == list(ref.point) and result["reliability"] == .95
    assert result["travel_excess_rad"] == 0.
    assert result["stage3"]["travel_limit_rad"] == pytest.approx(10.01)
    assert not result["stage3"]["centers"][-1]["eligible"]


def test_failed_centers_and_known_misses_keep_the_verified_reference():
    ref, u = center(point(2, 3)), point(30, 30)
    x, y = point(2, 30), point(30, 3)
    trials = {u: center(u, 9.), x: center(x, solver=False)}
    gp = Posterior(lambda p: .949 if p in (u, y) else .95)
    result, calls = search(ref, u, trials, gp)
    assert calls == [u, x]
    assert result["caps_deg"] == list(ref.point)
    assert [v["decision"] for v in result["stage3"]["visits"]] == [
        "known_miss", "check", "reuse", "known_miss", "no_proposal"]


def test_zero_reference_is_a_regular_solution_and_bad_reference_is_rejected():
    u = point(30)
    result, calls = search(center(ZERO), u, {u: center(u, 11.)})
    assert calls == [u] and result["caps_deg"] == list(ZERO)
    assert result["status"] == "selected"
    with pytest.raises(ValueError, match="reliable reference"):
        search(center(ZERO), u, {u: center(u)}, Posterior(lambda x: .94))


@pytest.mark.parametrize("safe,solver,expected", [
    (.949, True, "zero_no_95"), (.95, False, "reference_failed"), (.95, True, "selected"),
])
def test_freeze_before_reference_and_fallback_only_at_entry(monkeypatch, safe, solver, expected):
    u, r = point(30), point(2)
    row = center(ZERO).row
    cp = dict(configuration={"maximum": list(u)}, observations=[row]*17, initial_queries=1)
    raw = dict(counterfactual_cache_version=robust.COUNTERFACTUAL_CACHE_VERSION,
               trajectory_kinematics={"total_joint_travel_rad": 10.})
    gp = Posterior(lambda x: safe if x == r else .94)
    fit = Mock(return_value=(gp, 42))
    monkeypatch.setattr(robust, "fit_posterior", fit)
    monkeypatch.setattr(robust, "select", lambda *_: dict(caps_deg=list(r), reliability=safe))
    replay = Mock(side_effect=lambda x, stage: (center(x, solver=solver).row, raw))
    result = robust.postprocess(cp, lambda _: raw, replay)
    fit.assert_called_once()
    assert result["method"] == "ccgp5_frozen_sparse_v1" and result["status"] == expected
    assert result["caps_deg"] == list(r if expected == "selected" else ZERO)
    assert (result["stage3"] is None) == (expected != "selected")
    assert [v["stage"] for v in result["replays"]] == {
        "zero_no_95": [], "reference_failed": ["stage2"], "selected": ["stage2", "full"]}[expected]


def test_no_open_directions_and_versioned_reuse():
    row = center(ZERO).row
    cp = dict(configuration={"maximum": list(ZERO)}, observations=[row], initial_queries=1)
    raw = dict(counterfactual_cache_version=robust.COUNTERFACTUAL_CACHE_VERSION,
               trajectory_kinematics={"total_joint_travel_rad": 10.})
    replay = Mock(return_value=(row, raw))
    result = robust.postprocess(cp, lambda _: raw, replay)
    assert result["status"] == "no_open_axes" and result["caps_deg"] == list(ZERO)
    replay.assert_not_called()
    robust.postprocess(cp, lambda _: dict(raw, counterfactual_cache_version=-1), replay)
    replay.assert_called_once_with(list(ZERO), "strict")


def test_wrong_budget_and_bad_evidence_rejected():
    with pytest.raises(ValueError, match="exactly 16"):
        robust.postprocess(dict(configuration={"maximum": point(30)}, observations=[],
                                initial_queries=0), None, None)
    with pytest.raises(ValueError, match="finite"):
        center(ZERO, np.nan)
    with pytest.raises(ValueError, match="differs"):
        search(center(point(1)), point(30), {point(30): center(point(29))})


def test_raw_trial_must_match_coordinates_and_kinematic_mode(tmp_path):
    path = tmp_path / "trial.json"
    row = dict(center(ZERO).row, raw_trial_path=str(path))
    raw = dict(spec=dict(execution_mode="kinematic"), evaluation=dict(physics_steps=0))

    def read(x=ZERO):
        runner.write(path, dict(point=list(x), row=row, result=raw))
        row["raw_trial_sha256"] = runner.sha(path)
        return runner.verified_trial(row)

    assert read() == raw
    with pytest.raises(ValueError, match="coordinates"):
        read(point(1))
    for mode, steps in [("physics", 0), ("kinematic", 1)]:
        raw["spec"]["execution_mode"] = mode
        raw["evaluation"]["physics_steps"] = steps
        with pytest.raises(ValueError, match="kinematic"):
            read()
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        runner.verified_trial(row)


def test_failed_strict_baseline_cannot_supply_a_label():
    failed = center(ZERO, solver=False).row
    cp = dict(configuration={"maximum": list(ZERO)}, observations=[failed], initial_queries=1)
    raw = dict(counterfactual_cache_version=robust.COUNTERFACTUAL_CACHE_VERSION)
    replay = Mock()
    result = robust.postprocess(cp, lambda row: raw, replay)
    assert result["status"] == "no_open_axes_unverified"
    assert result["caps_deg"] is result["accepted"] is None
    replay.assert_not_called()


def test_diagnostic_conditioning_preserves_gp_parameters_and_censors_incomplete_travel():
    history = []
    for i, x in enumerate([ZERO, point(30), point(5), point(10)]):
        c = center(x, 10.-i*.5, .01-i*.001)
        history.append(dict(c.row, success=True, observed_joint_travel_rad=c.travel,
                            qualified_joint_travel_rad=c.travel, index=i, query_index=i))
    cp = dict(configuration=dict(maximum=list(point(30)), seed=42, fit_maxiter=100, sobol_points=32,
                                 restarts=2, optimizer_maxiter=20), initial_queries=4, diagnostics=[])
    model, _ = robust.fit_posterior(cp, history)
    models = model.search.models

    def parameters():
        return {f"{name}.{key}": value.clone() for name, model in models.items()
                for key, value in model.state_dict().items()
                if "covar_module" in key or "mean_module" in key}

    pars, norm = parameters(), deepcopy(model.norm)
    assert pars
    a = model.condition(center(point(4), clearance=.003))
    b = model.condition(center(point(6), solver=False))
    assert (a["regression_samples"], b["regression_samples"], b["classifier_samples"]) == (5, 5, 6)
    assert model.norm == norm
    assert all(torch.equal(v, parameters()[k]) for k, v in pars.items())
    assert models["solver"].model.train_targets[-2:].tolist() == [1., 0.]
    assert 0 <= model.score(point(10)) <= 1


def test_three_start_joint_solve_reserves_reference_and_retunes_both_axes():
    class Quadratic(robust.ProjectedPosterior):
        def __init__(self):
            self.active = [0, 1, 2]
            self.maximum = torch.full((3,), 30., dtype=torch.double)
            self.norm = {"velocity_scale": 1., "velocity_offset": 0.}

        def travel(self, points):
            error = points - points.new_tensor([.2, .4, 1.])
            return error.square().sum(dim=1), None

        def log_failure(self, points):
            return points.sum(dim=1)*0. - 4.

    gp = Quadratic()
    u, r = point(30, 30, 30), point(24, 21, 10)
    history = {point(3, 6), point(3.3, 6), point(9, 15)}
    log = {}
    x = gp.propose((0, 1), r, u, history, {r, u}, gp.score, log)
    assert log["starts"] == [(.3, .5), (.11, .2), (.8, .7)]
    assert len(log["routes"]) == robust.SUBSPACE_MAX_STARTS == 3
    assert x == pytest.approx(point(6, 12, 30))


def test_restricted_posterior_keeps_all_noise_dimensions():
    model = Mock(active=[0, 2, 5, 8])
    restricted = robust.RestrictedPosterior(model, [2, 8])
    z = torch.tensor([[.3, .4]], dtype=torch.double, requires_grad=True)
    restricted.log_failure(z)
    full = model.log_failure.call_args.args[0]
    assert full.tolist() == [[1., .3, 1., .4]]
    full.sum().backward()
    assert z.grad.tolist() == [[1., 1.]]


def test_whiteboard_ignores_absolute_and_relative_clearance_but_checks_kinematics():
    upper, ref = point(30), center(point(2), clearance=.01)
    for trial, expected in ((center(upper, 9., -.006), upper), (center(upper, solver=False), ref.point)):
        gp = Posterior()
        result = SparseSelection(gp, upper, [trial.row], ref, lambda *_: trial,
                                 require_clearance=False).run()
        assert result["stage3"]["clearance_floor_mm"] is None
        assert result["caps_deg"] == list(expected)


def test_record_only_baseline_and_legacy_defaults():
    row = center(ZERO, clearance=-.003).row
    raw = dict(counterfactual_cache_version=robust.COUNTERFACTUAL_CACHE_VERSION,
               trajectory_kinematics={"total_joint_travel_rad": 10.})
    for config in ({}, {"constraint_metric": "clearance_margin_m"}, {"constraint_metric": None}):
        cp = dict(configuration=dict(maximum=list(ZERO), **config), observations=[row], initial_queries=1)
        result = robust.postprocess(cp, lambda _: raw, None)
        if config.get("constraint_metric", "minimum_clearance_m") is None:
            assert result["accepted"] == row and result["clearance_policy"] == "record_only"
        else:
            assert result["accepted"] is None


def test_whiteboard_posterior_and_ordering_ignore_clearance():
    cp = dict(configuration=dict(maximum=list(point(30)), seed=42, fit_maxiter=100, sobol_points=32,
                                 constraint_metric=None, restarts=2, optimizer_maxiter=20),
              initial_queries=4, diagnostics=[])
    outputs = []
    for sign in (-1, 1):
        history = []
        for i, x in enumerate([ZERO, point(30), point(5), point(10)]):
            c = center(x, 10.-i*.5, sign*.01*(i+1))
            history.append(dict(c.row, success=True, observed_joint_travel_rad=c.travel,
                                qualified_joint_travel_rad=c.travel, index=i, query_index=i))
        model, _ = robust.fit_posterior(cp, history)
        assert model.search.models["clearance"] is None
        before = model.score(point(10))
        model.condition(center(point(4), clearance=sign*.012))
        assert model.search.models["clearance"] is None
        outputs.append((before, model.score(point(10)), model.order_scores([ZERO, point(7)], None, 10.)))
    assert outputs[0] == outputs[1]


def test_adaptive_postprocess_uses_episode_floor_for_baseline_and_center():
    row = center(ZERO, clearance=.00245).row
    raw = dict(counterfactual_cache_version=robust.COUNTERFACTUAL_CACHE_VERSION,
               trajectory_kinematics={"total_joint_travel_rad": 10.})
    cp = dict(configuration=dict(maximum=list(ZERO)), observations=[row], initial_queries=1)
    baseline = robust.postprocess(cp, lambda _: raw, None, clearance_minimum_m=.00235)
    assert baseline["accepted"] == row and baseline["clearance_minimum_m"] == .00235
    assert robust.postprocess(cp, lambda _: raw, None)["accepted"] is None
    ref = center(point(5), clearance=.00245)
    u = point(30)
    for clearance, chosen in ((.0024, u), (.0023, ref.point)):
        trial = center(u, 9., clearance)
        result = SparseSelection(Posterior(), u, [trial.row], ref, lambda *_: trial,
                                 clearance_minimum_m=.00235).run()
        assert result["stage3"]["clearance_floor_mm"] == pytest.approx(2.35)
        assert result["caps_deg"] == list(chosen)
    with pytest.raises(ValueError, match="finite minimum"):
        robust.postprocess(cp, lambda _: raw, None, clearance_minimum_m=float("nan"))


def test_adaptive_gp_threshold_matches_reference_and_posterior_update():
    cp = dict(configuration=dict(maximum=list(point(30)), seed=42, fit_maxiter=100, sobol_points=32,
                                 restarts=2, optimizer_maxiter=20), initial_queries=4, diagnostics=[])
    history = []
    for i, x in enumerate([ZERO, point(30), point(5), point(10)]):
        c = center(x, 10.-i*.5, .0025)
        history.append(dict(c.row, success=True, observed_joint_travel_rad=c.travel,
                            qualified_joint_travel_rad=c.travel, index=i, query_index=i))
    gp, _ = robust.fit_posterior(cp, history, clearance_minimum_m=.0024)
    assert gp.search.clearance_m == .0024
    assert gp.clearance_cutoff == pytest.approx(-.1)
    gp.condition(center(point(8), 9., .0025))
    assert gp.clearance_cutoff == pytest.approx(-.1)
    assert gp.score(point(8)) >= .95


def test_adaptive_floor_is_shared_by_frozen_fit_reference_and_sparse_selection(monkeypatch):
    upper, ref = point(30), point(7)
    row = center(ZERO, clearance=.0054).row
    cp = dict(configuration={"maximum": list(upper)}, observations=[row]*17, initial_queries=1)
    raw = dict(counterfactual_cache_version=robust.COUNTERFACTUAL_CACHE_VERSION,
               trajectory_kinematics={"total_joint_travel_rad": 10.})
    fit = Mock(return_value=(Posterior(), 42))
    monkeypatch.setattr(robust, "fit_posterior", fit)
    monkeypatch.setattr(robust, "select", lambda *_: dict(caps_deg=list(ref), reliability=.99))

    def replay(x, stage):
        return center(x, clearance=.00498 if stage == "stage2" else .00491).row, raw

    result = robust.postprocess(cp, lambda _: raw, replay, clearance_minimum_m=.0049)
    fit.assert_called_once()
    assert fit.call_args.kwargs["clearance_minimum_m"] == .0049
    assert result["status"] == "selected" and result["caps_deg"] == list(upper)
    assert result["stage3"]["clearance_floor_mm"] == pytest.approx(4.9)
    assert result["stage3"]["updates"] == 0
