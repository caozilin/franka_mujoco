from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_joint_stage_compare import (
    joint_domain, paired_observe, run_one, search_block, summarize, validate_raw,
)
from benchmark_paper_cbo import pack
from benchmark_stage_joint_search import read, sha
from benchmark_stage_tolerance_corners import initial_design
from prepare_spearmint_reference import DEFAULT_CACHE


def designs():
    result = {}
    for stage in ("pregrasp", "postgrasp"):
        d = initial_design([10,0,0,0,0,0], [1,0,0])
        d["grid_point_count"] = 3
        result[stage] = d
    return result


def case(root):
    return dict(case="test/seed_000", root=str(root), designs=designs(),
                base=dict(case_id="test/seed_000", pre_mask=[1,0,0], post_mask=[1,0,0]))


def raw(pre, post):
    return dict(runtime_error=False, pre_caps_deg=pre, post_caps_deg=post,
        success=True, velocity_rad_s=.3, rollout=dict(execution_mode="kinematic", physics_steps=0,
        counterfactual_result=dict(spec=dict(sqp_loss_weights=[1.,0.,0.],
        sqp_subtask_stage_negative_limits_deg=[[pre[::2],post[::2]]],
        sqp_subtask_stage_positive_limits_deg=[[pre[1::2],post[1::2]]]))))


def test_joint_geometry_is_12_coordinates_not_trajectory_enumeration():
    domain, initial = joint_domain(designs())
    assert len(domain)==9 and all(len(p)==12 for p in domain)
    assert domain == sorted(domain)
    assert initial[0]==[0]*12 and initial[1]==[10,0,0,0,0,0]*2
    assert len(initial)==4 and all(p in domain for p in initial)
    with pytest.raises(ValueError, match="memory guard"):
        joint_domain(designs(), maximum_candidates=8)


def test_cache_keys_full_pair_and_checks_execution_base_and_raw_hash(tmp_path):
    c = case(tmp_path)
    calls = []
    def evaluate(config, pre):
        post = config["fixed_post_caps_deg"]
        calls.append((pre,post))
        path = Path(config["root"])/"raw.json"
        write_json(path, raw(pre,post))
        return dict(pre_caps_deg=pre, post_caps_deg=post, success=True, velocity_rad_s=.3,
                    raw_trial_path=str(path), raw_trial_sha256=sha(path))
    pre, post = [5,0,0,0,0,0], [10,0,0,0,0,0]
    with patch("benchmark_joint_stage_compare.observe", side_effect=evaluate):
        first = paired_observe(c, pre, post)
        assert paired_observe(c, pre, post)==first
        paired_observe(c, pre, [0]*6)
        assert len(calls)==2
        changed = deepcopy(c); changed["base"]["clearance_m"] = .004
        with pytest.raises(ValueError, match="execution base"):
            paired_observe(changed, pre, post)
        write_json(Path(first["raw_trial_path"]), dict(corrupted=True))
        with pytest.raises(ValueError, match="raw trajectory"):
            paired_observe(c, pre, post)


def test_validation_rejects_wrong_pair_and_failed_objective():
    a,b = [5,0,0,0,0,0], [10,0,0,0,0,0]
    validate_raw(raw(a,b),a,b)
    with pytest.raises(ValueError):
        validate_raw(raw(a,b),b,a)
    bad = raw(a,b); bad["success"] = False
    with pytest.raises(ValueError, match="failed objectives"):
        validate_raw(bad,a,b)


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(), reason="Author source missing")
def test_joint_search_interrupt_resume_and_failed_speeds_excluded(tmp_path):
    c = case(tmp_path/"resumed")
    domain, initial = joint_domain(c["designs"])
    settings = dict(joint_budget=8, sequential_stage_budget=4, master_seed=31,
                    cache=str(DEFAULT_CACHE.resolve()), burnin=2, mcmc_iters=2)
    calls = 0
    def observe(case, pre, post):
        nonlocal calls
        calls += 1
        if calls==6:
            raise RuntimeError("interrupt")
        path = tmp_path/("raw_"+"_".join(str(v) for v in pre+post)+".json")
        write_json(path, dict(pre=pre,post=post))
        ok = sum(pre+post)<=15
        return dict(pre_caps_deg=pre, post_caps_deg=post, success=ok,
            velocity_rad_s=.2+sum((v-5)**2 for v in pre+post)/1000 if ok else None,
            observed_velocity_rad_s=.001 if not ok else None,
            raw_trial_path=str(path), raw_trial_sha256=sha(path))
    with patch("benchmark_joint_stage_compare.paired_observe", side_effect=observe):
        with pytest.raises(RuntimeError, match="interrupt"):
            search_block(c, domain, initial, settings, {}, "joint", 0)
        first = search_block(c, domain, initial, settings, {}, "joint", 0)
        c["root"] = str(tmp_path/"fresh")
        second = search_block(c, domain, initial, settings, {}, "joint", 0)
    saved = read(first["search_path"])["state"]
    assert saved == read(second["search_path"])["state"]
    obs = saved["observations"]
    assert len(obs)==8 and any(not o["success"] for o in obs)
    assert all(o["velocity_rad_s"] is None for o in obs if not o["success"])
    assert all(o["search_caps_deg"]==domain[o["index"]] for o in obs)
    assert all(len(o["pre_caps_deg"])==len(o["post_caps_deg"])==6 for o in obs)


@pytest.mark.parametrize("arm", ["joint", "post_pre", "pre_post"])
def test_pipeline_budget_domain_exhaustion_and_conditioning(tmp_path, arm):
    c = case(tmp_path)
    calls=[]
    def block(case, domain, initial, settings, code, arm, repeat, stage, pre, post):
        calls.append((stage,pre,post))
        a,b = ([5]*6,[10]*6) if stage is None else (([5]*6,post) if stage=="pregrasp" else (pre,[10]*6))
        best = dict(pre_caps_deg=a, post_caps_deg=b, success=True, velocity_rad_s=.3)
        if len(calls)>1:
            path=tmp_path/"second.json"
            write_json(path, dict(state=pack(dict(observations=[dict(success=True,velocity_rad_s=.3)]))))
        else:
            path=tmp_path/"first.json"
        return dict(best=best, queries=min(len(domain),64 if stage is None else 32), search_path=str(path))
    with patch("benchmark_joint_stage_compare.search_block", side_effect=block):
        result=run_one((c,dict(joint_budget=64,maximum_candidates=200000),{},arm,0))
    assert result["success"] and result["query_ceiling"]==64
    assert result["queries"]==(9 if arm=="joint" else 6)
    if arm=="post_pre":
        assert calls[1][2]==[10]*6
    elif arm=="pre_post":
        assert calls[1][1]==[5]*6


def test_summary_does_not_claim_optimum_and_labels_double_flow_comparator(tmp_path):
    rows=[dict(case="test",repeat=0,arm=a,success=True,final_velocity_rad_s=v,queries=64)
          for a,v in (("joint",.2),("post_pre",.21),("pre_post",.2001))]
    m=dict(cases=[dict(case="test",root=str(tmp_path))],settings=dict(replicates=1,comparison_relative_threshold=.001))
    result=summarize(tmp_path,m,rows)
    assert result["complete"] and result["logical_queries"]==192
    assert result["comparisons"]["post_pre"]["joint_better"]==1
    assert result["comparisons"]["best_sequential"]["within_threshold"]==1
    assert "optimal_hit_rate" not in result


def test_secondary_analysis_uses_saved_prefix_not_full_joint_result(tmp_path):
    from analyze_joint_stage_compare import analyze
    trace=tmp_path/"trace.json"
    write_json(trace,dict(state=dict(observations=[
        dict(index=0,success=True,velocity_rad_s=.5),
        dict(index=1,success=True,velocity_rad_s=.4),
        dict(index=2,success=True,velocity_rad_s=.1)])))
    rows=[dict(case="test",repeat=0,arm=a,success=True,final_velocity_rad_s=v,
               queries=q,blocks=[dict(search_path=str(trace),compute_seconds=1)])
          for a,v,q in (("joint",.1,3),("post_pre",.3,2),("pre_post",.3,2))]
    write_json(tmp_path/"summary.json",dict(complete=True,results=rows,comparison_relative_threshold=.001))
    write_json(tmp_path/"verification.json",dict(complete=True))
    result=analyze(tmp_path)
    assert result["equal_actual_query_counts"]["post_pre"]["joint_worse"]==1
    assert all(p["joint_prefix_velocity_rad_s"]==.4 for p in result["equal_actual_query_pairs"])
    assert result["global_optimum_hit_rate"] is None
