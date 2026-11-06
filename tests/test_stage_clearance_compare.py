from itertools import product
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import SpearmintGridSearch, unpack
from benchmark_paper_cbo_clearance_only import clearance_only
from benchmark_stage_clearance_compare import compare, rich_row, run_one
from benchmark_stage_joint_search import read, sha
from prepare_spearmint_reference import DEFAULT_CACHE
from tasktol.tolerance.grid import box_corner_initial_caps


def raw_point(*,success,complete,minimum,reason,velocity=.3,optimizer_rejected=0):
    frames=10 if complete else 3
    point=dict(pre_caps_deg=[0]*6,post_caps_deg=[5,0,0,0,0,0],success=success,
        velocity_rad_s=velocity if success else None,reason=reason,trajectory_complete=complete)
    raw=dict(point,runtime_error=False,constraint_only_clearance_recording=True,
        annotation_clearance_pass=minimum>=.005 if minimum is not None else None,
        rollout=dict(execution_mode="kinematic",physics_steps=0,
            optimizer_rejected_frames=optimizer_rejected,frames=frames,executor_finished=complete,
            task_success=complete,trajectory_metric_domains={"optimized_10hz":{"samples":frames}},
            standard_metrics={"velocity_rad_s":velocity},
            robot_table_clearance={"distribution":{"minimum_m":minimum}}))
    return point,raw


def test_clearance_only_velocity_is_preserved_but_partial_contact_is_not():
    point,raw=raw_point(success=False,complete=True,minimum=.003,reason="robot_table_clearance",velocity=.2)
    row=rich_row(point,raw)
    assert clearance_only(row)
    assert row["velocity_rad_s"] is None
    assert row["observed_velocity_rad_s"]==.2
    point,raw=raw_point(success=False,complete=False,minimum=0,reason="robot_table_collision")
    row=rich_row(point,raw)
    assert row["observed_velocity_rad_s"] is None
    assert row["minimum_clearance_m"] is None
    assert not clearance_only(row)


def test_rich_row_rejects_wrong_bounds_or_backend():
    point,raw=raw_point(success=True,complete=True,minimum=.008,reason="kinematic_success")
    raw["post_caps_deg"]=[0]*6
    with pytest.raises(ValueError):rich_row(point,raw)
    raw["post_caps_deg"]=point["post_caps_deg"]
    raw["rollout"]["physics_steps"]=100
    with pytest.raises(ValueError):rich_row(point,raw)


def oracle(tmp_path,*,extra=True):
    caps=[list(p)+[0]*4 for p in product((0,5,10),repeat=2)]
    initials=[list(p) for p in box_corner_initial_caps([10,10,0,0,0,0])]
    design=dict(levels_deg=[[0,5,10],[0,5,10]]+[[0]]*4,grid_point_count=9,initial_caps_deg=initials)
    points=[]
    for c in caps:
        success=not extra or sum(c)<=15
        velocity=1+((c[0]-5)**2+c[1]**2)/100 if success else .1
        points.append(dict(pre_caps_deg=[0]*6,post_caps_deg=c,success=success,
            velocity_rad_s=velocity if success else None,observed_velocity_rad_s=velocity,
            trajectory_complete=True,clearance_pass=success,other_pass=True,
            minimum_clearance_m=.008 if success else .003,completion_provenance="explicit_executor_state",
            reason="kinematic_success" if success else "robot_table_clearance"))
    path=tmp_path/"oracle.json"
    write_json(path,dict(case="test/seed_000",grid_config={"design":design},points=points))
    case=dict(case="test/seed_000",reference=str(path),reference_sha256=sha(path),initial_caps_deg=initials)
    return case


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(),reason="Author implementation unavailable")
def test_paired_no_extra_traces_and_improved_resume_are_exact(tmp_path):
    settings=dict(master_seed=20261009,budget=8,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    no_extra=oracle(tmp_path,extra=False)
    output=tmp_path/"no-extra"
    for arm in ("a","b"):
        run_one((str(output),no_extra,arm,0,settings,{}))
    a=unpack(read(output/"search/test/seed_000/a_000.json")["state"])
    b=unpack(read(output/"search/test/seed_000/b_000.json")["state"])
    assert a["observations"]==b["observations"]
    assert a["objective_normalization"]==b["objective_normalization"]
    extra=oracle(tmp_path,extra=True)
    full=tmp_path/"full"
    partial=tmp_path/"partial"
    run_one((str(full),extra,"b",0,settings,{}))
    original_ask=SpearmintGridSearch.ask
    def pause(search):
        if len(search.state["observations"])==5:raise InterruptedError("test interruption")
        return original_ask(search)
    with patch.object(SpearmintGridSearch,"ask",pause):
        with pytest.raises(InterruptedError):run_one((str(partial),extra,"b",0,settings,{}))
    run_one((str(partial),extra,"b",0,settings,{}))
    fa=read(full/"search/test/seed_000/b_000.json")
    pa=read(partial/"search/test/seed_000/b_000.json")
    assert fa["state"]==pa["state"]
    state=unpack(fa["state"])
    assert any(d["added_clearance_indices"] for d in state["diagnostics"])
    assert all(not any(o["pre_caps_deg"]) for o in state["observations"])


def test_paired_query_comparison_counts_degradation():
    def r(q,gap=0):return dict(first_exact_or_17=q,first_1pct_or_17=q,scores={"16":{"relative_gap":gap}})
    result=compare([r(6),r(8),r(4)],[r(5),r(17,.03),r(4)])
    assert (result["first_exact_or_17"]["improved"],result["first_exact_or_17"]["degraded"],result["first_exact_or_17"]["tied"])==(1,1,1)
    assert result["worse_final_gap"]==1
