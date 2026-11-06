from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import pack
from benchmark_stage_joint_search import read, sha
from benchmark_stage_order_small import (
    ORDERS, make_config, ordinary_search, run_case, run_pipeline, summarize,
)
from benchmark_stage_tolerance_corners import initial_design, stage_config
from prepare_spearmint_reference import DEFAULT_CACHE


def test_reverse_order_is_explicit_opt_in_and_preserves_old_guard(tmp_path):
    base = dict(pre_mask=[1,1,0], post_mask=[0,0,1])
    with pytest.raises(ValueError):
        stage_config(base, "postgrasp", tmp_path, fixed_pre=[5]*6)
    config = make_config(base, "postgrasp", tmp_path, pre=[5,10,0,0,0,0])
    assert config["fixed_pre_caps_deg"] == [5,10,0,0,0,0]
    assert config["stage_mask"] == [0,0,1]
    with pytest.raises(ValueError):
        make_config(base, "postgrasp", tmp_path, pre=[31]*6)


@pytest.mark.parametrize("order", list(ORDERS))
def test_pipeline_freezes_first_choice_and_replays_entire_pair(tmp_path, order):
    case = dict(case="test/seed_000", root=str(tmp_path), base=dict(
        case_id="test/seed_000", pre_mask=[1,0,0], post_mask=[1,0,0]))
    chosen = [5,0,0,0,0,0]
    calls = []
    def search(config, design, settings, code, repeat):
        stage = config["search_stage"]
        calls.append(config)
        pre, post = config["fixed_pre_caps_deg"], config["fixed_post_caps_deg"]
        def point(active, index, velocity):
            return dict(index=index, pre_caps_deg=active if stage=="pregrasp" else pre,
                post_caps_deg=active if stage=="postgrasp" else post,
                success=True, velocity_rad_s=velocity, reason="kinematic_success")
        return dict(observations=[point([0]*6, 0, .5 if len(calls)==1 else .4),
                                  point(chosen, 1, .4 if len(calls)==1 else .3)])
    with patch("benchmark_stage_order_small.ordinary_search", side_effect=search):
        result = run_pipeline(case, {s:dict(grid_point_count=2) for s in ORDERS[order]}, dict(budget=16), {}, order, 0)
    assert [c["search_stage"] for c in calls] == list(ORDERS[order])
    assert calls[0]["fixed_pre_caps_deg"] == calls[0]["fixed_post_caps_deg"] == [0]*6
    frozen = "fixed_post_caps_deg" if order=="post_pre" else "fixed_pre_caps_deg"
    assert calls[1][frozen] == chosen
    assert result["final_pre_caps_deg"] == result["final_post_caps_deg"] == chosen
    assert result["success"] and result["final_velocity_rad_s"] == .3


def test_first_block_failure_is_not_intrinsic_infeasibility(tmp_path):
    case = dict(case="test/seed_000", root=str(tmp_path), base=dict(
        case_id="test/seed_000", pre_mask=[1,0,0], post_mask=[1,0,0]))
    state = dict(observations=[dict(index=0, success=False, reason="robot_table_clearance", velocity_rad_s=None)])
    with patch("benchmark_stage_order_small.ordinary_search", return_value=state) as search:
        result = run_pipeline(case, {s:dict(grid_point_count=2) for s in ORDERS["pre_post"]}, dict(budget=16), {}, "pre_post", 0)
    assert search.call_count == 1 and not result["success"]
    assert result["status"] == "no_feasible_first_block_with_other_zero"


def test_unobserved_probe_stage_cannot_be_interpreted_as_zero_dimensional(tmp_path):
    case = dict(case="test/seed_000", root=str(tmp_path), base=dict(
        case_id="test/seed_000", pre_mask=[1,0,0], post_mask=[1,0,0]))
    with patch("benchmark_stage_order_small.probe_design", return_value=dict(baseline_stage_samples=0)), \
         patch("benchmark_stage_order_small.ordinary_search") as search:
        with pytest.raises(ValueError, match="zero-sample"):
            run_case((case, {}, {}))
    search.assert_not_called()


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(), reason="Author source missing")
def test_ordinary_search_resume_and_failed_objectives_excluded(tmp_path):
    config = make_config(dict(case_id="test/seed_000", pre_mask=[1,1,0], post_mask=[1,1,0]),
                         "postgrasp", tmp_path/"first", pre=[5,0,0,0,0,0])
    design = initial_design([10,10,10,0,0,0], [1,1,0]); design["grid_point_count"] = 27
    settings = dict(master_seed=31, budget=11, cache=str(DEFAULT_CACHE.resolve()), burnin=2, mcmc_iters=2)
    counter = 0
    def observe(c, caps):
        nonlocal counter
        counter += 1
        if counter == 4:
            raise RuntimeError("interrupt")
        path = tmp_path/("raw_" + "_".join(f"{v:g}" for v in caps) + ".json")
        write_json(path, dict(caps=caps))
        ok = sum(caps) <= 20
        return dict(pre_caps_deg=c["fixed_pre_caps_deg"], post_caps_deg=caps,
            success=ok, reason="kinematic_success" if ok else "robot_table_clearance",
            velocity_rad_s=.2+sum((v-5)**2 for v in caps)/1000 if ok else None,
            observed_velocity_rad_s=.001 if not ok else None,
            raw_trial_path=str(path), raw_trial_sha256=sha(path))
    with patch("benchmark_stage_order_small.observe", side_effect=observe):
        with pytest.raises(RuntimeError):
            ordinary_search(config, design, settings, {}, 0)
        assert len(read(Path(config["root"])/"search.json")["state"]["observations"]) == 3
        resumed = ordinary_search(config, design, settings, {}, 0)
        other = deepcopy(config); other["root"] = str(tmp_path/"fresh")
        fresh = ordinary_search(other, design, settings, {}, 0)
    assert pack(resumed) == pack(fresh)
    failed = [o for o in resumed["observations"] if not o["success"]]
    assert failed and all(o["velocity_rad_s"] is None for o in failed)
    assert len(resumed["observations"]) == 11
    assert all(o["pre_caps_deg"] == [5,0,0,0,0,0] for o in resumed["observations"])


def test_success_is_compared_before_speed_and_threshold_is_explicit(tmp_path):
    rows = [dict(case="test", order=o, repeat=0, success=True,
                 final_velocity_rad_s=v, queries=32) for o,v in (("post_pre",.2),("pre_post",.2001))]
    result = summarize(tmp_path, dict(cases=[{}], settings=dict(replicates=1, comparison_relative_threshold=.001)),
                       [dict(case="test", results=rows)])
    assert result["within_threshold"] == 1 and result["paired_successes"] == 1
    rows[1].update(success=False, final_velocity_rad_s=None)
    result = summarize(tmp_path, dict(cases=[{}], settings=dict(replicates=1, comparison_relative_threshold=.001)),
                       [dict(case="test", results=rows)])
    assert result["paired_successes"] == 0 and result["success_counts"] == dict(post_pre=1, pre_post=0)
