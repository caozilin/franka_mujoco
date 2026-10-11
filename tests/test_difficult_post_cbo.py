from unittest.mock import patch

import pytest

from benchmark_difficult_post_cbo import query_counts
from benchmark_post_then_pre_clearance import search_stage
from benchmark_stage_tolerance_corners import initial_design
from benchmark_paper_cbo import SpearmintGridSearch, pack
from prepare_spearmint_reference import DEFAULT_CACHE
from tests.test_post_then_pre_clearance import config, fake_raw


@pytest.mark.parametrize("peaks,domain,expected", [
    ([0]*6, 1, 1), ([10,10,0,0,0,0], 9, 9), ([30,30,0,0,0,0], 49, 20),
])
def test_extra_budget_excludes_deduplicated_initials(peaks, domain, expected):
    design = initial_design(peaks, [1,0,0])
    design["grid_point_count"] = domain
    counts = query_counts(design, 16)
    assert counts["expected_queries"] == expected
    assert counts["total_query_cap"] == len(design["initial_caps_deg"])+16
    assert counts["expected_queries"]-counts["initial_queries"] <= 16


@pytest.mark.skipif(not (DEFAULT_CACHE/"provenance.json").exists(), reason="Author source unavailable")
def test_ordinary_post_extra_budget_and_exact_resume(tmp_path):
    design = initial_design([30,30,0,0,0,0], [1,0,0])
    design["grid_point_count"] = 49
    counts = query_counts(design, 3)
    settings = dict(budget=counts["total_query_cap"], master_seed=20261010,
                    burnin=2, mcmc_iters=2, cache=str(DEFAULT_CACHE.resolve()))
    full = config(tmp_path/"full", "postgrasp")
    partial = config(tmp_path/"partial", "postgrasp")
    with patch("benchmark_post_then_pre_clearance.run_trial", side_effect=fake_raw), \
         patch("benchmark_post_then_pre_clearance.ClearanceOnlySearch", side_effect=AssertionError("not ordinary")):
        uninterrupted = search_stage(full, design, settings, {})
        original_ask = SpearmintGridSearch.ask
        def stop(search):
            if len(search.state["observations"]) == 5:
                raise InterruptedError("checkpoint test")
            return original_ask(search)
        with patch.object(SpearmintGridSearch, "ask", stop):
            with pytest.raises(InterruptedError):
                search_stage(partial, design, settings, {})
        resumed = search_stage(partial, design, settings, {})
    for state in (uninterrupted, resumed):
        for o in state["observations"]:
            o.pop("raw_trial_path")
        assert len(state["observations"]) == counts["initial_queries"]+3
        assert [o["post_caps_deg"] for o in state["observations"][:counts["initial_queries"]]] == design["initial_caps_deg"]
        assert all(o["pre_caps_deg"] == [0]*6 for o in state["observations"])
        assert all(o["velocity_rad_s"] is None for o in state["observations"] if not o["success"])
    assert pack(uninterrupted) == pack(resumed)
