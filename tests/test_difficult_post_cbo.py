from unittest.mock import patch

import pytest

from benchmark_difficult_post_cbo import query_counts, validate_cohort, summarize
from tasktol.data.annotation_io import write_json
from benchmark_stage_joint_search import read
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


def test_eight_additional_queries_and_grid_exhaustion():
    for peaks, expected in (([30,30,0,0,0,0], 12), ([10,10,0,0,0,0], 9), ([0]*6, 1)):
        design = initial_design(peaks, [1,0,0])
        design["grid_point_count"] = (int(peaks[0]/5)+1)*(int(peaks[1]/5)+1)
        counts = query_counts(design, 8)
        assert counts["expected_queries"] == expected
        assert counts["expected_queries"]-counts["initial_queries"] <= 8


def frozen_cohort():
    hard, soft = "full30_failed_or_velocity_worse", "full30_success_better_than_zero_but_not_optimal"
    return dict(complete=True, robot="panda", domain_randomization_enabled=True,
        execution_mode="kinematic", clearance_m=.005,
        tasks=[dict(task_id=f"task_{i}") for i in range(10)],
        cases=[dict(task_id=f"task_{i}", seed=j, group=hard if j<25 else soft)
               for i in range(10) for j in range(30)])


def test_frozen_300_cohort_rejects_duplicate_and_wrong_groups():
    cohort = frozen_cohort()
    validate_cohort(cohort)
    cohort["cases"][-1]["seed"] = 28
    with pytest.raises(ValueError, match="Duplicate"):
        validate_cohort(cohort)
    cohort = frozen_cohort()
    cohort["cases"][-1]["group"] = "full30_failed_or_velocity_worse"
    with pytest.raises(ValueError, match="25 difficult"):
        validate_cohort(cohort)
    cohort = frozen_cohort()
    cohort["domain_randomization_enabled"] = False
    with pytest.raises(ValueError, match="300-case"):
        validate_cohort(cohort)


def test_summary_uses_actual_task_count_and_exports_best_trial(tmp_path):
    cases = []
    for seed in range(30):
        root = tmp_path/"cases"/f"task/seed_{seed:05d}"/"post"
        cases.append(dict(case=f"task/seed_{seed:05d}", config=dict(root=str(root),
            case=dict(task_id="task",seed=seed)), group="hard" if seed<25 else "soft",
            source_pair_path="pair.json",source_pair_sha256="pair_hash"))
        raw = dict(index=0, success=True, velocity_rad_s=.2,
                   pre_caps_deg=[0]*6, post_caps_deg=[20,0,0,0,0,0],
                   trajectory_complete=True,
                   rollout=dict(release_statistics={
                       'pregrasp':dict(samples=5,peak_directional_deg=[0]*6),
                       'postgrasp':dict(samples=5,peak_directional_deg=[10,0,0,0,0,0])}))
        write_json(root/'trial.json',raw)
        from benchmark_stage_joint_search import sha
        raw.update(raw_trial_path=str(root/'trial.json'),raw_trial_sha256=sha(root/'trial.json'))
        write_json(root/"search/post_000.json",dict(state=dict(observations=[raw])))
        write_json(root.parent/"post_selection.json",dict(case=cases[-1]["case"], status="selected",
            selected_post_caps_deg=[0]*6,selected_post_velocity_rad_s=.2,
            post_queries=1,initial_queries=1,adaptive_queries=0))
    manifest = dict(cases=cases,settings=dict(additional_budget=8))
    write_json(tmp_path/"manifest.json",manifest)
    result=summarize(tmp_path,manifest)
    assert result["complete"] and result["tasks"][0]["total"]==30
    labels=read(tmp_path/"post_labels.json")
    assert labels["additional_budget"]==8 and len(labels["cases"])==30
    assert labels["cases"][-1]["raw_trial_path"].endswith('/post/trial.json')
    assert labels["cases"][-1]["pre_caps_deg"]==[0]*6
    assert labels['cases'][-1]['post_caps_deg']==[20,0,0,0,0,0]
    assert labels['cases'][-1]['actual_post_release_peaks_deg']==[10,0,0,0,0,0]
    assert labels['cases'][-1]['search_post_caps_deg']==[20,0,0,0,0,0]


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
