from itertools import product
import json

import numpy as np
import pytest

from benchmark_paper_cbo import SpearmintGridSearch, pack, unpack
from benchmark_paper_cbo_clearance_only import (
    ClearanceOnlySearch, clearance_only, objective_rows, rank_rhat, score,
)
from prepare_spearmint_reference import DEFAULT_CACHE
from diagnose_paper_cbo_clearance_only import candidate_summary, comparison_decisions


def row(success=False, *, clearance=False, other=True, complete=True, minimum=.003, velocity=.3):
    return dict(success=success, velocity_rad_s=velocity if success else None,
                trajectory_complete=complete, clearance_pass=clearance, other_pass=other,
                observed_velocity_rad_s=velocity if complete else None,
                minimum_clearance_m=minimum if complete else None,
                completion_provenance="explicit_executor_state")


def test_strict_clearance_only_selection():
    soft = row()
    good = row(True, clearance=True, minimum=.006)
    rejected = [row(other=False), row(other=None), row(complete=False), row(minimum=0), row(minimum=-.001)]
    assert clearance_only(soft)
    assert all(not clearance_only(r) for r in rejected + [good])
    assert objective_rows([soft, good] + rejected, False) == [good]
    assert objective_rows([soft, good] + rejected, True) == [soft, good]


def feed_known(search, index, outcome):
    search.pending = (index, {"acquisition": None, "probability_feasible": None})
    search.tell_outcome(index, outcome)


def test_common_initial_anchor_excludes_unsafe_and_future_observations():
    caps = [[i] for i in range(8)]
    a = ClearanceOnlySearch(caps, 1, retain=False)
    b = ClearanceOnlySearch(caps, 1, retain=True)
    outcomes = [row(True,clearance=True,minimum=.006,velocity=.2),
                row(velocity=100), row(True,clearance=True,minimum=.006,velocity=.4),
                row(velocity=200)]
    for search in (a,b):
        with pytest.raises(RuntimeError,match="completed initial design"):
            search.objective_standardization(np.array([0.2]))
        for i,o in enumerate(outcomes):
            feed_known(search,i,o)
        meta = search.state["objective_normalization"]
        assert meta["offset_rad_s"] == pytest.approx(.3)
        assert meta["scale_rad_s"] == pytest.approx(.1)
        assert meta["feasible_anchor_indices"] == [0,2]
    assert a.state["objective_normalization"] == b.state["objective_normalization"]
    anchor = dict(a.state["objective_normalization"])
    feed_known(a,4,row(True,clearance=True,minimum=.006,velocity=500))
    feed_known(b,5,row(velocity=1000))
    for s in (a,b):
        assert s.state["objective_normalization"] == anchor
        assert s.objective_standardization(np.array([-1e9,1e9])) == (.30000000000000004,.1)


@pytest.mark.parametrize("good_count", [0,1,4])
def test_degenerate_initial_anchor_is_locked_to_declared_fallback(good_count):
    s = ClearanceOnlySearch([[i] for i in range(6)],1)
    for i in range(4):
        good = i<good_count
        feed_known(s,i,row(good,clearance=good,minimum=.006 if good else .003,velocity=.3))
    anchor = dict(s.state["objective_normalization"])
    assert anchor["offset_rad_s"] == (.3 if good_count else 0.)
    assert anchor["scale_rad_s"] == 1.
    assert anchor["scale_source"] == "fixed_1_rad_s_fallback"
    feed_known(s,4,row(True,clearance=True,minimum=.006,velocity=10))
    assert s.state["objective_normalization"] == anchor


def test_checkpoint_rejects_policy_change_missing_anchor_and_tampering():
    caps = [[i] for i in range(6)]
    s = ClearanceOnlySearch(caps,1)
    for i in range(4):
        feed_known(s,i,row(True,clearance=True,minimum=.006,velocity=.1+i*.1))
    saved = pack(s.state)
    with pytest.raises(ValueError,match="legacy_dynamic"):
        ClearanceOnlySearch(caps,1,objective_normalization="legacy_dynamic",state=unpack(saved))
    with pytest.raises(ValueError,match="configuration"):
        ClearanceOnlySearch(caps,1,initial_points=3,state=unpack(saved))
    corrupted = unpack(saved)
    corrupted["objective_normalization"]["scale_rad_s"] *= 2
    with pytest.raises(ValueError,match="anchor"):
        ClearanceOnlySearch(caps,1,state=corrupted)
    old = unpack(saved)
    del old["objective_normalization"]
    with pytest.raises(ValueError,match="Legacy checkpoint"):
        ClearanceOnlySearch(caps,1,state=old)


def test_explicit_physical_scale_and_changed_resume_parameters():
    caps = [[0],[1]]
    kwargs = dict(objective_normalization="fixed",objective_offset_rad_s=.25,objective_scale_rad_s=.05)
    s = ClearanceOnlySearch(caps,1,**kwargs)
    assert s.objective_standardization(np.array([100])) == (.25,.05)
    changed = {**kwargs,"objective_scale_rad_s":.1}
    with pytest.raises(ValueError,match="configuration"):
        ClearanceOnlySearch(caps,1,state=unpack(pack(s.state)),**changed)
    for scale in (0,-1,float("nan"),float("inf")):
        with pytest.raises(ValueError,match="positive scale"):
            ClearanceOnlySearch(caps,1,**{**kwargs,"objective_scale_rad_s":scale})
    with pytest.raises(ValueError,match="require the fixed"):
        ClearanceOnlySearch(caps,1,objective_scale_rad_s=.2)


@pytest.mark.parametrize("variant", ["m1","m2","m3"])
def test_rich_ablation_can_share_the_same_fixed_velocity_anchor(variant):
    from benchmark_paper_cbo_ablation import ObservationAblationSearch
    caps = [[i] for i in range(6)]
    s = ObservationAblationSearch(caps,1,variant=variant,objective_normalization="initial_feasible")
    for i in range(4):
        s.pending = (i,{"acquisition":None,"probability_feasible":None})
        outcome = row(i%2==0,clearance=i%2==0,minimum=.006 if i%2==0 else .003,velocity=.2+i*.1)
        s.tell_outcome(i,outcome["success"],outcome["velocity_rad_s"],outcome)
    assert s.objective_standardization(np.array([100,200])) == pytest.approx((.3,.1))


def test_rhat_and_censored_score():
    rng = np.random.RandomState(123)
    assert rank_rhat(rng.normal(size=(4, 1000))) < 1.01
    bad = rng.normal(size=(4, 1000)) + np.arange(4)[:, None] * 4
    assert rank_rhat(bad) > 1.5
    assert rank_rhat(np.ones((3, 10))) is None
    assert score([row(True, clearance=True, minimum=.006)], .2)["first_1pct_or_17"] == 17


def test_posthoc_candidate_ranking_and_predeclared_gate():
    rows = [dict(success=True, velocity_rad_s=.2, pre_caps_deg=[0]),
            dict(success=False, pre_caps_deg=[5])]
    d = dict(candidate_indices=[0,1], predicted_velocity_rad_s=[.21,.19],
             predicted_velocity_sd_rad_s=[.01,.02], probability_feasible=[.2,.8],
             ei_rad_s=[.01,.02], cei=[.002,.016])
    s = candidate_summary(d,rows,.2)
    assert s["selected_index"] == 1 and s["near_optimal"][0]["cei_rank"] == 2
    assert s["feasible_holdout_rmse"] == pytest.approx(.01)
    result = dict(summaries={a:dict(first_1pct_or_17=10 if a in ("a","c") else 7,
                                  first_exact_or_17=10 if a in ("a","c") else 7,
                                  near16=1.) for a in ("a","b","c","d")},
                  cases=[dict(runs={a:[dict(first_1pct_or_17=10 if a in ("a","c") else 7)
                                      for _ in range(3)] for a in ("a","b","c","d")}) for _ in range(3)])
    decisions = comparison_decisions(result)
    assert all(d["exploratory_gate_passed"] and d["improved_pairs"]==9 for d in decisions)
    json.dumps(decisions)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source absent")
@pytest.mark.parametrize("retain,reburn", [(False,False), (True,False), (False,True), (True,True)])
def test_deterministic_full_and_resumed_state(retain, reburn):
    caps = [list(x) for x in product((0,5,10), repeat=2)]
    def advance(s, n):
        for _ in range(n):
            i = s.ask()
            good = i % 3 != 0
            s.tell_outcome(i, row(good, clearance=good, minimum=.006 if good else .003,
                                 velocity=.1+i*.01))
    kwargs = dict(retain=retain, reburn=reburn, burnin=2, mcmc_iters=2)
    full = ClearanceOnlySearch(caps, 123, **kwargs)
    rng = pack(np.random.get_state())
    advance(full, 8)
    assert pack(np.random.get_state()) == rng
    half = ClearanceOnlySearch(caps, 123, **kwargs)
    advance(half, 6)
    resumed = ClearanceOnlySearch(caps, 123, state=unpack(json.loads(json.dumps(pack(half.state)))), **kwargs)
    advance(resumed, 2)
    assert pack(full.state) == pack(resumed.state)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source absent")
def test_frozen_labels_classifier_unaffected_by_extra_objective_draws():
    caps = [list(x) for x in product((0,5,10), repeat=2)]
    a = ClearanceOnlySearch(caps, 3, retain=False, burnin=2, mcmc_iters=2)
    b = ClearanceOnlySearch(caps, 3, retain=True, burnin=2, mcmc_iters=2)
    for s in (a,b):
        for i in (0,1,2,3):
            s.pending = (i, {"acquisition": None, "probability_feasible": None})
            s.tell_outcome(i, row(i==1, clearance=i==1, minimum=.006 if i==1 else .003, velocity=.1+i*.01))
    for _ in range(2):
        a._acquisition([4,5,6,7,8])
        b._acquisition([4,5,6,7,8])
        assert a.state["diagnostics"][-1]["probability_feasible"] == b.state["diagnostics"][-1]["probability_feasible"]
    assert len(b.state["diagnostics"][-1]["objective_indices"]) == 4
    assert len(a.state["diagnostics"][-1]["objective_indices"]) == 1


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source absent")
@pytest.mark.parametrize("unsafe_speeds", [(.4,.5),(.01,.02)])
def test_shared_scale_used_for_gp_training_incumbent_ei_and_predictions(monkeypatch, unsafe_speeds):
    import benchmark_paper_cbo_clearance_only as module
    caps = [list(x) for x in product((0,5,10),repeat=2)]
    s = ClearanceOnlySearch(caps,3,retain=True,burnin=2,mcmc_iters=2)
    for i in range(4):
        velocity = .2+i*.1 if i<2 else unsafe_speeds[i-2]
        feed_known(s,i,row(i<2,clearance=i<2,minimum=.006 if i<2 else .003,velocity=velocity))
    captured = {}
    actual_fit = s.fit_model
    def capture(name,model,indices,values):
        if name=="objective":
            captured["objective_values"] = values.copy()
        actual_fit(name,model,indices,values)
    monkeypatch.setattr(s,"fit_model",capture)
    actual_ei = module.feasible_target_ei
    targets = []
    def capture_ei(model,pred,target,compute_ei):
        targets.append(target)
        return actual_ei(model,pred,target,compute_ei)
    monkeypatch.setattr(module,"feasible_target_ei",capture_ei)
    s.ask()
    np.testing.assert_allclose(captured["objective_values"],[-1,1]+[(v-.25)/.05 for v in unsafe_speeds])
    np.testing.assert_allclose(targets,-1)
    d = s.state["diagnostics"][-1]
    assert d["standardization_mean"] == pytest.approx(.25)
    assert d["standardization_scale"] == pytest.approx(.05)


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source absent")
def test_legacy_baseline_preserves_original_recorded_trace():
    from pathlib import Path
    p = Path("analysis_results/paper_cbo_20261008/adjust_cylindrical_bottle/seed_036/cbo_002.json")
    if not p.exists():
        pytest.skip("Historical oracle not present")
    from benchmark_paper_cbo import stable_seed
    from benchmark_paper_cbo_clearance_only import SOURCE, read_json
    case = "adjust_cylindrical_bottle/seed_036"
    rows = sorted(read_json(SOURCE/"reference"/case/"grid_points.json")["points"],key=lambda r:tuple(r["pre_caps_deg"]))
    s = SpearmintGridSearch([r["pre_caps_deg"] for r in rows],stable_seed(20261008,case,2),
                           objective_normalization="legacy_dynamic")
    for _ in range(8):
        i = s.ask()
        s.tell(i,rows[i]["success"],rows[i]["velocity_rad_s"])
    assert s.state["observations"] == unpack(read_json(p)["state"])["observations"][:8]


@pytest.mark.skipif(not (DEFAULT_CACHE / "provenance.json").exists(), reason="Author source absent")
@pytest.mark.parametrize("case", ["geometry_plate_ball/layout_01", "adjust_cylindrical_bottle/seed_036",
                                  "cylinder_to_narrow_box/seed_002"])
def test_real_cached_cases_have_paired_constant_anchors(case):
    from benchmark_paper_cbo_clearance_only import SOURCE, read_json
    from benchmark_paper_cbo import stable_seed
    path = SOURCE/"reference"/case/"grid_points.json"
    if not path.exists():
        pytest.skip("Full trajectory oracle absent")
    rows = sorted(read_json(path)["points"],key=lambda r:tuple(r["pre_caps_deg"]))
    anchors = []
    for retain in (False,True):
        s = ClearanceOnlySearch([r["pre_caps_deg"] for r in rows],stable_seed(20261008,case,2),retain=retain)
        for _ in range(8):
            i = s.ask()
            s.tell_outcome(i,rows[i])
        anchor = s.state["objective_normalization"]
        anchors.append(anchor)
        for d in s.state["diagnostics"]:
            assert d["standardization_mean"] == anchor["offset_rad_s"]
            assert d["standardization_scale"] == anchor["scale_rad_s"]
    assert anchors[0] == anchors[1]
