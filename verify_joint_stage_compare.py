"""Audit executed PRE/POST bounds, ordinary-CBO labels, checkpoints and budgets."""
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_joint_stage_compare import ARMS, OUTPUT, joint_domain, summarize, validate_raw
from benchmark_paper_cbo import SpearmintGridSearch, pack, stable_seed, unpack
from benchmark_post_then_pre_clearance import best_observation
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_order_small import ORDERS, ZERO


def verify(output=OUTPUT):
    manifest=read(output/"manifest.json")
    assert read(output/"completion.json")["complete"]
    for path, checksum in {**manifest["code_sha256"], **manifest["inputs"]}.items():
        assert sha(path)==checksum
    settings=manifest["settings"]
    results=[]
    counts=dict(runs=0, blocks=0, logical_queries=0, failed_objectives_excluded=0,
                second_stage_incumbents_reproduced=0, historical_prefixes_reproduced=0,
                repeated_pair_outcomes_checked=0)
    outcomes={}
    historical={c["case"]:c for c in read(Path(manifest["source"])/"manifest.json")["cases"]}
    for case in manifest["cases"]:
        root=Path(case["root"])
        for arm in ARMS:
            for repeat in range(settings["replicates"]):
                result=read(root/arm/f"repeat_{repeat:03d}"/"result.json")
                incoming=None
                for number, block in enumerate(result["blocks"]):
                    stage=None if arm=="joint" else ORDERS[arm][number]
                    domain, initial=(joint_domain(case["designs"], settings["maximum_candidates"]) if stage is None else
                                     (candidates(case["designs"][stage]),case["designs"][stage]["initial_caps_deg"]))
                    saved=read(block["search_path"])
                    identity=saved["identity"]
                    assert digest(identity)==saved["identity_sha256"]
                    assert identity["settings"]==settings and identity["code"]==manifest["code_sha256"]
                    assert identity["case"]==case["case"] and identity["arm"]==arm and identity["repeat"]==repeat
                    assert identity["stage"]==stage and identity["initial"]==initial
                    assert identity["domain_sha256"]==digest(domain)
                    assert identity["base_sha256"]==digest(case["base"])
                    assert identity["seed"]==stable_seed(settings["master_seed"],case["case"],stage or "joint",repeat)
                    state=unpack(saved["state"])
                    model=SpearmintGridSearch(domain,identity["seed"],state=state,cache=Path(settings["cache"]),
                        initial_caps=initial,objective_normalization="initial_feasible",
                        burnin=settings["burnin"],mcmc_iters=settings["mcmc_iters"])
                    assert pack(model.state)==saved["state"]
                    obs=state["observations"]
                    budget=settings["joint_budget"] if stage is None else settings["sequential_stage_budget"]
                    assert len(obs)==block["queries"]==min(budget,len(domain))
                    assert len(set(o["index"] for o in obs))==len(obs)
                    assert [o["search_caps_deg"] for o in obs[:len(initial)]]==initial
                    if stage is not None:
                        old_path=Path(historical[case["case"]]["root"])/arm/f"repeat_{repeat:03d}"/stage/"search.json"
                        old_config=read(old_path.parent/"base_config.json")
                        if (identity["pre"]==old_config["fixed_pre_caps_deg"] and
                            identity["post"]==old_config["fixed_post_caps_deg"]):
                            old_obs=read(old_path)["state"]["observations"]
                            active="pre_caps_deg" if stage=="pregrasp" else "post_caps_deg"
                            assert [o["search_caps_deg"] for o in obs[:len(old_obs)]]==[o[active] for o in old_obs]
                            counts["historical_prefixes_reproduced"]+=1
                    if number==0:
                        assert identity["pre"]==identity["post"]==ZERO
                    else:
                        assert identity["pre"]==incoming["pre_caps_deg"]
                        assert identity["post"]==incoming["post_caps_deg"]
                        assert obs[0]["success"] and abs(obs[0]["velocity_rad_s"]-incoming["velocity_rad_s"])<=1e-9
                        counts["second_stage_incumbents_reproduced"]+=1
                    for o in obs:
                        assert o["search_caps_deg"]==domain[o["index"]]
                        expected=(o["search_caps_deg"][:6],o["search_caps_deg"][6:]) if stage is None else (
                            (o["search_caps_deg"],identity["post"]) if stage=="pregrasp" else
                            (identity["pre"],o["search_caps_deg"]))
                        assert (o["pre_caps_deg"],o["post_caps_deg"])==expected
                        assert sha(o["raw_trial_path"])==o["raw_trial_sha256"]
                        raw=read(o["raw_trial_path"])
                        validate_raw(raw,*expected)
                        for key in ("success","velocity_rad_s","reason","trajectory_complete"):
                            assert o[key]==raw[key]
                        pair=(case["case"],tuple(o["pre_caps_deg"]),tuple(o["post_caps_deg"]))
                        if pair in outcomes:
                            prior=outcomes[pair]
                            assert prior["success"]==o["success"] and prior["reason"]==o["reason"]
                            for key in ("velocity_rad_s","minimum_clearance_m"):
                                assert (prior[key] is None and o[key] is None) or abs(prior[key]-o[key])<=1e-9
                            counts["repeated_pair_outcomes_checked"]+=1
                        outcomes[pair]=o
                        if o["success"]:
                            assert o["trajectory_complete"] and o["minimum_clearance_m"]>=.005
                        else:
                            assert o["velocity_rad_s"] is None
                            counts["failed_objectives_excluded"]+=1
                        counts["logical_queries"]+=1
                    incoming=best_observation(obs)
                    assert block["best"]==incoming
                    counts["blocks"]+=1
                assert result["success"]==(incoming is not None and len(result["blocks"])==(1 if arm=="joint" else 2))
                assert result["queries"]==sum(b["queries"] for b in result["blocks"])<=settings["joint_budget"]
                if result["success"]:
                    assert result["final_velocity_rad_s"]==incoming["velocity_rad_s"]
                    assert result["final_pre_caps_deg"]==incoming["pre_caps_deg"]
                    assert result["final_post_caps_deg"]==incoming["post_caps_deg"]
                results.append(result)
                counts["runs"]+=1
    previous=read(output/"summary.json")
    assert summarize(output,manifest,results)==previous
    assert previous["logical_queries"]==counts["logical_queries"]
    payload=dict(complete=True,**counts,manifest_sha256=sha(output/"manifest.json"),
                 verification_code_sha256=sha(__file__),separate_exhaustive_truth_collected=False,
                 distinct_queried_pairs=len(outcomes))
    write_json(output/"verification.json",payload)
    return payload


if __name__=="__main__":
    print(verify())
