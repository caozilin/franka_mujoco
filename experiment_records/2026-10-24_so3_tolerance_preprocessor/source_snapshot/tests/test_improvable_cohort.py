from pathlib import Path
from unittest.mock import patch

import pytest

from benchmark_improvable_cohort import full30_better_than_zero, make_stage
from benchmark_post_then_pre_clearance import search_stage
from benchmark_stage_tolerance_corners import initial_design
from prepare_spearmint_reference import DEFAULT_CACHE
from tests.test_post_then_pre_clearance import config, fake_raw


def pair(full=.2, zero=.3, full_success=True, zero_success=True):
    return dict(full30=dict(success=full_success, velocity_rad_s=full if full_success else None),
                nominal=dict(success=zero_success, velocity_rad_s=zero if zero_success else None))


def test_successful_improvable_candidates_are_disjoint_from_difficult_group():
    assert full30_better_than_zero(pair())
    assert not full30_better_than_zero(pair(.3, .2))
    assert not full30_better_than_zero(pair(.2, .2))
    assert not full30_better_than_zero(pair(.2-5e-13, .2))
    assert not full30_better_than_zero(pair(full_success=False))
    assert not full30_better_than_zero(pair(zero_success=False))


def test_stage_configuration_uses_pre0_then_selected_post(tmp_path):
    base=dict(pre_mask=[1,1,0], post_mask=[1,0,0], config_sha256="old",
              fixed_pre_caps_deg=[30]*6, fixed_post_caps_deg=[30]*6)
    post=make_stage(base,"postgrasp",tmp_path/"post")
    assert post["fixed_pre_caps_deg"]==[0]*6
    assert post["fixed_post_caps_deg"]==[0]*6
    assert post["kinematic_continue_after_table_contact"]
    selected=[5,10,0,0,0,0]
    pre=make_stage(base,"pregrasp",tmp_path/"pre",fixed_post=selected)
    assert pre["fixed_post_caps_deg"]==selected
    assert pre["stage_mask"]==[1,1,0]
    assert post==make_stage(base,"postgrasp",tmp_path/"post")


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(), reason="Author source unavailable")
@pytest.mark.parametrize("stage,arm", [("postgrasp","post"),("pregrasp","a")])
def test_witness_stop_completes_initial_design_and_resume_keeps_order(tmp_path,stage,arm):
    design=initial_design([10,10,0,0,0,0],[1,0,0])
    design["grid_point_count"]=9
    settings=dict(budget=8,master_seed=12,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    c=config(tmp_path,stage)
    with patch("benchmark_post_then_pre_clearance.run_trial",side_effect=fake_raw):
        state=search_stage(c,design,settings,{},arm=arm,stop_velocity_below=.3)
        assert len(state["observations"])==len(design["initial_caps_deg"])
        resumed=search_stage(c,design,settings,{},arm=arm,stop_velocity_below=.3)
        assert [o["index"] for o in resumed["observations"]]==[o["index"] for o in state["observations"]]
        with pytest.raises(ValueError,match="Changed search checkpoint"):
            search_stage(c,design,settings,{},arm=arm,stop_velocity_below=.31)


@pytest.mark.parametrize("threshold", [float("nan"),0,-1])
def test_invalid_witness_threshold_is_rejected(tmp_path,threshold):
    design=initial_design([10,10,0,0,0,0],[1,0,0]); design["grid_point_count"]=9
    with pytest.raises(ValueError,match="finite positive"):
        search_stage(config(tmp_path,"postgrasp"),design,dict(budget=8,master_seed=12),{},
            stop_velocity_below=threshold)
