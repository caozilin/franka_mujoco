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
    def __init__(self, reliability=lambda x, version: .99, candidates=None):
        self.version = 0
        self.reliability = reliability
        self.candidates = candidates or {}

    def condition(self, trial):
        self.version += 1
        return dict(solver=trial.row["solver_pass"])

    def score(self, x):
        return self.reliability(x, self.version)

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
    assert result["stage3"]["updates"] == 1 and calls == [u]


def test_joint_refinement_then_reverse_deletion_and_dedup():
    u, ref = point(30, 30), center(point(0, 4))
    x, y = point(2, 30), point(30, 5)
    gp = Posterior(candidates={(0,): x, (1,): y})
    result, calls = search(ref, u, {u: center(u, 14), x: center(x, 12), y: center(y)}, gp)
    assert result["stage3"]["order"] == [0, 1]
    assert result["caps_deg"] == list(y) and result["axes"] == [1]
    assert calls == [u, x, y]
    assert result["stage3"]["updates"] == 3
    assert result["stage3"]["visits"][-1]["free"] == ()


@pytest.mark.parametrize("clearance", [.009899, .004])
def test_absolute_and_relative_clearance_are_mandatory(clearance):
    u, r = point(30), point(2)
    ref = center(r, clearance=.005 if clearance < .005 else .01)
    result, _ = search(ref, u, {u: center(u, 9, clearance)})
    assert result["caps_deg"] == list(r)


def test_new_observation_can_disqualify_reference_without_moving_goal():
    ref, u = center(point(2)), point(30)
    x = point(4)
    gp = Posterior(lambda p, v: .949 if p == ref.point and v else .95, {(0,): x})
    trials = {u: center(u, 11.), x: center(x, 10.2), ZERO: center(ZERO, 14.)}
    result, calls = search(ref, u, trials, gp)
    assert calls == [u, x, ZERO]
    assert result["status"] == "minimum_excess"
    assert result["caps_deg"] == list(x) and result["reliability"] == .95
    assert result["travel_excess_rad"] == pytest.approx(.19)
    assert result["stage3"]["travel_limit_rad"] == pytest.approx(10.01)


def test_no_reliable_center_does_not_publish_even_verified_zero():
    ref, u = center(point(2)), point(30)
    gp = Posterior(lambda p, v: .2 if v else .99)
    result, _ = search(ref, u, {u: center(u), ZERO: center(ZERO)}, gp)
    assert result["status"] == "no_verified_label"
    assert result["caps_deg"] is result["accepted"] is None


def test_strict_can_beat_slow_candidate_but_must_be_eligible():
    ref, u = center(point(2)), point(30)
    gp = Posterior(lambda p, v: .949 if p == ref.point and v else .97)
    result, _ = search(ref, u, {u: center(u, 16), ZERO: center(ZERO, 11)}, gp)
    assert result["status"] == "zero_fallback" and result["axes"] == [0]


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


def test_fixed_gp_parameters_and_censored_feedback():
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


def test_restricted_posterior_keeps_all_noise_dimensions():
    model = Mock(active=[0, 2, 5, 8])
    restricted = robust.RestrictedPosterior(model, [2, 8])
    z = torch.tensor([[.3, .4]], dtype=torch.double, requires_grad=True)
    restricted.log_failure(z)
    full = model.log_failure.call_args.args[0]
    assert full.tolist() == [[1., .3, 1., .4]]
    full.sum().backward()
    assert z.grad.tolist() == [[1., 1.]]
