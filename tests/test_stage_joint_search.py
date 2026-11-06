from itertools import product
from unittest.mock import patch

import pytest

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import SpearmintGridSearch, pack, unpack
from benchmark_stage_joint_search import candidates, bo_one, read, read_oracle
from prepare_spearmint_reference import DEFAULT_CACHE
from tasktol.tolerance.grid import box_corner_initial_caps


def oracle(tmp_path):
    caps=[list(p)+[0]*4 for p in product((0,5,10),repeat=2)]
    design=dict(levels_deg=[[0,5,10],[0,5,10]]+[[0]]*4,grid_point_count=9,
                initial_caps_deg=[list(p) for p in box_corner_initial_caps([10,10,0,0,0,0])])
    rows=[dict(post_caps_deg=c,pre_caps_deg=[0]*6,success=sum(c)<=15,
               velocity_rad_s=1+((c[0]-5)**2+c[1]**2)/100 if sum(c)<=15 else None,
               reason="kinematic_success" if sum(c)<=15 else "robot_table_collision") for c in caps]
    path=tmp_path/"reference.json"
    write_json(path,dict(case="test/seed_000",grid_config=dict(design=design),points=rows))
    return path,design,rows


def test_cartesian_grid_includes_all_points_and_validates_bounds(tmp_path):
    _,design,_=oracle(tmp_path)
    assert len(candidates(design))==9
    design["levels_deg"][0]=[0,35]
    with pytest.raises(ValueError):
        candidates(design)


def test_incomplete_or_failed_objective_oracle_is_rejected(tmp_path):
    path,_,_=oracle(tmp_path)
    data=read(path)
    data["points"].pop()
    write_json(path,data)
    with pytest.raises(ValueError):
        read_oracle(path)
    path,_,_=oracle(tmp_path)
    data=read(path)
    data["points"][-1]["velocity_rad_s"]=0.1
    write_json(path,data)
    with pytest.raises(ValueError):
        read_oracle(path)


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(),reason="Author source unavailable")
def test_post_bo_metadata_and_interrupted_resume_are_exact(tmp_path):
    path,design,rows=oracle(tmp_path)
    settings=dict(master_seed=20261009,budget=8,burnin=2,mcmc_iters=2,cache=str(DEFAULT_CACHE.resolve()))
    full=tmp_path/"full"
    partial=tmp_path/"partial"
    bo_one((str(full),str(path),0,settings))
    real_ask=SpearmintGridSearch.ask
    def interrupted_ask(search):
        if len(search.state["observations"])==5:
            raise InterruptedError("simulated interruption after saved tell")
        return real_ask(search)
    with patch.object(SpearmintGridSearch,"ask",interrupted_ask):
        with pytest.raises(InterruptedError):
            bo_one((str(partial),str(path),0,settings))
    bo_one((str(partial),str(path),0,settings))
    a=read(full/"search/test/seed_000/cbo_000.json")
    b=read(partial/"search/test/seed_000/cbo_000.json")
    assert a["state"]==b["state"]
    observations=unpack(a["state"])["observations"]
    assert [o["post_caps_deg"] for o in observations[:4]]==design["initial_caps_deg"]
    assert len({o["index"] for o in observations})==8
    for o in observations:
        assert o["pre_caps_deg"]==[0]*6
        assert o["post_caps_deg"]==rows[o["index"]]["post_caps_deg"]
        assert o["velocity_rad_s"]==rows[o["index"]]["velocity_rad_s"]
    assert pack(unpack(a["state"]))==a["state"]
    changed=dict(settings,budget=9)
    with pytest.raises(ValueError):
        bo_one((str(full),str(path),0,changed))
