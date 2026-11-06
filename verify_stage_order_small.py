"""Independent checks of order pairing, actual FK bounds, budgets and data integrity."""
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import SpearmintGridSearch, pack, stable_seed, unpack
from benchmark_stage_joint_search import candidates, digest, read, sha
from benchmark_stage_order_small import ORDERS, OUTPUT, ZERO


def verify(output=OUTPUT):
    manifest = read(output/"manifest.json")
    assert read(output/"completion.json")["complete"]
    for path, checksum in manifest["code_sha256"].items():
        assert sha(path) == checksum
    settings = manifest["settings"]
    counts = dict(pipelines=0, stage_searches=0, logical_queries=0, failed_objectives_excluded=0,
                  second_stage_incumbents_reproduced=0, repeated_pair_checks=0)
    for case in manifest["cases"]:
        root = Path(case["root"])
        designs = read(root/"common_domains.json")
        repeats = {}
        for repeat in range(settings["replicates"]):
            for order, stages in ORDERS.items():
                result = read(root/order/f"repeat_{repeat:03d}"/"result.json")
                assert [s["stage"] for s in result["stages"]] == list(stages[:len(result["stages"])])
                assert result["queries"] <= 2*settings["budget"]
                counts["pipelines"] += 1
                incoming = None
                for i, record in enumerate(result["stages"]):
                    stage = record["stage"]
                    config = read(root/order/f"repeat_{repeat:03d}"/stage/"base_config.json")
                    assert digest({k:v for k,v in config.items() if k!="config_sha256"}) == config["config_sha256"]
                    saved = read(record["search_path"])
                    identity = saved["identity"]
                    assert digest(identity) == saved["identity_sha256"]
                    assert identity["config_sha256"] == config["config_sha256"]
                    assert identity["design_sha256"] == digest(designs[stage])
                    assert identity["seed"] == stable_seed(settings["master_seed"], case["case"], stage, repeat)
                    state = unpack(saved["state"])
                    obs = state["observations"]
                    domain = candidates(designs[stage])
                    assert len(obs) == record["queries"] == min(settings["budget"], len(domain))
                    assert len({o["index"] for o in obs}) == len(obs)
                    active_key = "pre_caps_deg" if stage=="pregrasp" else "post_caps_deg"
                    initial = designs[stage]["initial_caps_deg"]
                    assert [o[active_key] for o in obs[:len(initial)]] == initial
                    if i==0:
                        assert config["fixed_pre_caps_deg"] == config["fixed_post_caps_deg"] == ZERO
                    else:
                        frozen = "fixed_post_caps_deg" if stage=="pregrasp" else "fixed_pre_caps_deg"
                        bound = "post_caps_deg" if stage=="pregrasp" else "pre_caps_deg"
                        assert config[frozen] == incoming[bound]
                        zero = obs[0]
                        assert zero[active_key] == ZERO and zero["success"]
                        assert abs(zero["velocity_rad_s"]-incoming["velocity_rad_s"]) <= 1e-9
                        counts["second_stage_incumbents_reproduced"] += 1
                    # Constructor validates frozen initial normalization and initial design on resume.
                    model = SpearmintGridSearch(domain, identity["seed"], state=state,
                        cache=Path(settings["cache"]), initial_caps=initial,
                        objective_normalization="initial_feasible", burnin=settings["burnin"],
                        mcmc_iters=settings["mcmc_iters"])
                    assert pack(model.state) == saved["state"]
                    for o in obs:
                        assert o[active_key] == domain[o["index"]]
                        assert sha(o["raw_trial_path"]) == o["raw_trial_sha256"]
                        raw = read(o["raw_trial_path"])
                        for key in ("pre_caps_deg", "post_caps_deg", "success", "velocity_rad_s", "trajectory_complete", "reason"):
                            assert raw[key] == o[key]
                        expected_pre = o[active_key] if stage=="pregrasp" else config["fixed_pre_caps_deg"]
                        expected_post = o[active_key] if stage=="postgrasp" else config["fixed_post_caps_deg"]
                        assert (raw["pre_caps_deg"], raw["post_caps_deg"]) == (expected_pre, expected_post)
                        assert raw["rollout"]["physics_steps"] == 0 and raw["rollout"]["execution_mode"] == "kinematic"
                        spec = raw["rollout"]["counterfactual_result"]["spec"]
                        assert spec["sqp_subtask_stage_negative_limits_deg"] == [[expected_pre[::2], expected_post[::2]]]
                        assert spec["sqp_subtask_stage_positive_limits_deg"] == [[expected_pre[1::2], expected_post[1::2]]]
                        assert spec["sqp_loss_weights"] == [1.0, 0.0, 0.0]
                        if o["success"]:
                            assert o["trajectory_complete"] and o["minimum_clearance_m"] >= .005
                            assert o["velocity_rad_s"] is not None
                        else:
                            assert o["velocity_rad_s"] is None
                            counts["failed_objectives_excluded"] += 1
                        pair = (tuple(raw["pre_caps_deg"]), tuple(raw["post_caps_deg"]))
                        if pair in repeats:
                            old = repeats[pair]
                            assert old["success"] == o["success"]
                            if o["success"]:
                                assert abs(old["velocity_rad_s"]-o["velocity_rad_s"]) <= 1e-9
                            counts["repeated_pair_checks"] += 1
                        repeats[pair] = o
                        counts["logical_queries"] += 1
                    counts["stage_searches"] += 1
                    eligible = [o for o in obs if o["success"]]
                    incoming = min(eligible, key=lambda o:(o["velocity_rad_s"], o["index"]), default=None)
                    assert incoming == record["best"]
                assert result["success"] == (len(result["stages"])==2 and incoming is not None)
                if result["success"]:
                    assert result["final_pre_caps_deg"] == incoming["pre_caps_deg"]
                    assert result["final_post_caps_deg"] == incoming["post_caps_deg"]
                    assert result["final_velocity_rad_s"] == incoming["velocity_rad_s"]
    assert counts["logical_queries"] == read(output/"summary.json")["logical_queries"]
    payload = dict(complete=True, **counts, verification_code_sha256=sha(__file__),
                   manifest_sha256=sha(output/"manifest.json"), oracle_loaded=False)
    write_json(output/"verification.json", payload)
    return payload


if __name__ == "__main__":
    print(verify())
