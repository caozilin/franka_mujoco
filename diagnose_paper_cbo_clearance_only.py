"""Post-hoc frozen-data diagnostics; never supplies holdout truth to search."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import load_author, pack, stable_seed, unpack
import benchmark_paper_cbo_clearance_only as experiment


def diagnostic_fit(job):
    # JSON IO accepts NumPy scalar counts; no change to model/observations/RNG.
    experiment.write_json = lambda path, value: write_json(path, pack(value))
    return experiment.classifier_diagnostic(job)


def candidate_summary(diagnostic, rows, optimum):
    indices = diagnostic["candidate_indices"]
    feasible = [j for j, i in enumerate(indices) if rows[i]["success"]]
    errors = [diagnostic["predicted_velocity_rad_s"][j]-rows[indices[j]]["velocity_rad_s"] for j in feasible]
    near = [j for j in feasible if rows[indices[j]]["velocity_rad_s"] <= optimum*1.01+1e-12]
    chosen = int(np.argmax(diagnostic["cei"]))
    cei = np.array(diagnostic["cei"])
    ei = np.array(diagnostic["ei_rad_s"])
    return dict(feasible_holdout_rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                mean_predictive_sd=float(np.mean(diagnostic["predicted_velocity_sd_rad_s"])),
                selected_index=indices[chosen], selected_caps=rows[indices[chosen]]["pre_caps_deg"],
                selected_success=rows[indices[chosen]]["success"],
                selected_probability=diagnostic["probability_feasible"][chosen],
                selected_ei_rad_s=diagnostic["ei_rad_s"][chosen],
                near_optimal=[dict(index=indices[j], caps=rows[indices[j]]["pre_caps_deg"],
                                  p_feasible=diagnostic["probability_feasible"][j],
                                  predicted_velocity=diagnostic["predicted_velocity_rad_s"][j],
                                  predictive_sd=diagnostic["predicted_velocity_sd_rad_s"][j],
                                  ei_rad_s=diagnostic["ei_rad_s"][j], cei=diagnostic["cei"][j],
                                  ei_rank=1+int(np.sum(ei > ei[j])),
                                  cei_rank=1+int(np.sum(cei > cei[j]))) for j in near])


def fixed_kernel_probe(root, source, degradation):
    case, repeat = degradation["case"], degradation["repeat"]
    base, added = degradation["comparison"].split("-")[::-1]
    baseline = unpack(experiment.read_json(root/"search"/case/f"{base}_{repeat:03d}.json")["state"])
    changed = unpack(experiment.read_json(root/"search"/case/f"{added}_{repeat:03d}.json")["state"])
    prefix_n = degradation["divergence_query"] - 1
    rows = sorted(experiment.read_json(source/"reference"/case/"grid_points.json")["points"],
                  key=lambda o: tuple(o["pre_caps_deg"]))
    caps = [r["pre_caps_deg"] for r in rows]
    strong = experiment.ARMS[base][1]
    search = experiment.ClearanceOnlySearch(caps, stable_seed(20261008, case, repeat), retain=False,
                                            objective_normalization="legacy_dynamic",
                                            reburn=strong, burnin=200 if strong else 100,
                                            mcmc_iters=100 if strong else 10)
    # Replay the already known COMMON prefix; no new candidate outcomes.
    for o in baseline["observations"][:prefix_n]:
        index = search.ask()
        if index != o["index"]:
            raise AssertionError("Diagnostic prefix reproduction failed")
        search.tell_outcome(index, rows[index])
    candidates = [i for i in range(len(rows)) if i not in {o["index"] for o in search.state["observations"]}]
    prefit_hypers = deepcopy(search.state["objective_hypers"])
    prefit_rng = deepcopy(search.state["model_rng"]["objective"])
    fitted_models = {}
    actual_fit = search.fit_model
    def capture_model(name, model, indices, values):
        actual_fit(name,model,indices,values)
        fitted_models[name] = model
    search.fit_model = capture_model
    search._acquisition(candidates)
    original = next(d for d in baseline["diagnostics"] if d["after_queries"] == prefix_n)
    if search.state["diagnostics"][-1] != original:
        raise AssertionError("Diagnostic fitted state differs from original baseline")
    GP, _, average, compute_ei = load_author(search.cache)
    selected = experiment.objective_rows(search.state["observations"], False)
    values = np.array([o["observed_velocity_rad_s"] for o in selected])
    mean, scale = float(values.mean()), float(values.std())
    scale = scale if scale > 1e-12 else 1.
    target = (min(values)-mean)/scale
    results, variances = {}, []
    common_norm_refit = {}
    for name, retain in ((base, False), (added, True)):
        selected = experiment.objective_rows(search.state["observations"], retain)
        model = GP(search.x.shape[1], likelihood="noiseless", **search.options)
        model.fit(search.x[[o["index"] for o in selected]],
                  (np.array([o["observed_velocity_rad_s"] for o in selected])-mean)/scale,
                  hypers=deepcopy(search.state["objective_hypers"]), fit_hypers=False)
        mu, variance = model.predict(search.x[candidates])
        variances.append(variance*scale**2)
        ei = experiment.feasible_target_ei(model, search.x[candidates], target, compute_ei)*scale
        probabilities = np.array(original["probability_feasible"])
        cei = ei*probabilities
        optimum = min(r["velocity_rad_s"] for r in rows if r["success"])
        results[name] = candidate_summary(dict(candidate_indices=candidates,
            predicted_velocity_rad_s=(mu*scale+mean).tolist(),
            predicted_velocity_sd_rad_s=(np.sqrt(np.maximum(variance,0))*scale).tolist(),
            probability_feasible=probabilities.tolist(), ei_rad_s=ei.tolist(), cei=cei.tolist()), rows, optimum)
        # Refit hyperparameters with the SAME normalization, prior warm state,
        # objective RNG and fitted classifier. This removes the normalization
        # change from the original intervention while keeping author CEI.
        refit = GP(search.x.shape[1], likelihood="noiseless", **search.options)
        outside = np.random.get_state()
        np.random.set_state(prefit_rng)
        try:
            refit.fit(search.x[[o["index"] for o in selected]],
                      (np.array([o["observed_velocity_rad_s"] for o in selected])-mean)/scale,
                      hypers=deepcopy(prefit_hypers), reburn=strong)
        finally:
            np.random.set_state(outside)
        pred = search.x[candidates]
        ei = refit.function_over_hypers(lambda: experiment.feasible_target_ei(refit,pred,target,compute_ei))*scale
        cei = average([refit,fitted_models["constraint"]], lambda:
                      experiment.feasible_target_ei(refit,pred,target,compute_ei)*
                      fitted_models["constraint"].pi(pred,compute_grad=False))
        mu,second = refit.function_over_hypers(lambda:
                (refit.predict(pred)[0],refit.predict(pred)[1]+refit.predict(pred)[0]**2))
        common_norm_refit[name] = candidate_summary(dict(candidate_indices=candidates,
            predicted_velocity_rad_s=(mu*scale+mean).tolist(),
            predicted_velocity_sd_rad_s=(np.sqrt(np.maximum(second-mu**2,0))*scale).tolist(),
            probability_feasible=probabilities.tolist(),ei_rad_s=ei.tolist(),cei=cei.tolist()),rows,optimum)
        if not retain and not np.array_equal(cei, np.array(original["cei"])):
            raise AssertionError("Common normalization refit control differs from original A/C")
    observed = []
    for st in (baseline, changed):
        diag = next(d for d in st["diagnostics"] if d["after_queries"] == prefix_n)
        observed.append(candidate_summary(diag, rows, optimum))
    return dict(case=case, repeat=repeat, comparison=degradation["comparison"], frozen_queries=prefix_n,
                added_observations=[{k:o[k] for k in ("pre_caps_deg", "observed_velocity_rad_s", "minimum_clearance_m")}
                    for o in experiment.objective_rows(search.state["observations"], True) if not o["success"]],
                original_refit_predictions={base:observed[0], added:observed[1]},
                common_normalization_refit_predictions=common_norm_refit,
                common_normalization_fixed_last_hyper_predictions=results,
                maximum_variance_increase=float(np.max(variances[1]-variances[0])),
                variance_monotone=bool(np.all(variances[1] <= variances[0]+1e-12)))


def comparison_decisions(result):
    decisions = []
    for before, after in (("a","b"),("c","d")):
        a,b = result["summaries"][before],result["summaries"][after]
        improved = worse = equal = 0
        improved_cases = 0
        for case in result["cases"]:
            pairs = list(zip(case["runs"][before],case["runs"][after]))
            improved_cases += np.mean([y["first_1pct_or_17"] for x,y in pairs]) < np.mean([x["first_1pct_or_17"] for x,y in pairs])
            for x,y in pairs:
                delta = y["first_1pct_or_17"]-x["first_1pct_or_17"]
                improved += delta<0
                worse += delta>0
                equal += delta==0
        ratio = b["first_1pct_or_17"]/a["first_1pct_or_17"]
        passed = ratio <= .8 and b["near16"] >= a["near16"] and improved_cases >= 2
        decisions.append(dict(comparison=f"{after}-{before}", first_query_ratio=ratio,
                             first_exact_query_ratio=b["first_exact_or_17"]/a["first_exact_or_17"],
                             near16_difference=b["near16"]-a["near16"],
                             improved_pairs=improved, degraded_pairs=worse, equal_pairs=equal,
                             improved_cases=int(improved_cases), exploratory_gate_passed=bool(passed)))
    return decisions


def render_causal(result, probes, decisions):
    lines = ["", "## 采用判据结果", "", "| 比较 | 首次≤1%查询变化 | 16次命中变化 | 改善/退化/持平 | 改善实例 | 通过门槛 |",
             "|---|---:|---:|---|---:|---|"]
    for d in decisions:
        lines.append(f"| {d['comparison']} | {100*(d['first_query_ratio']-1):+.1f}% | "
                     f"{100*d['near16_difference']:+.1f}pp | {d['improved_pairs']}/{d['degraded_pairs']}/{d['equal_pairs']} | "
                     f"{d['improved_cases']}/3 | {d['exploratory_gate_passed']} |")
    lines += ["", "## 退化原因：固定共同观测的干预", "",
              "冻结首分叉以前的相同数据。原重拟合比较使用实验已保存预测；固定核比较固定对照最后一个超参数状态、固定对照的归一化、固定相同分类概率，仅改变目标训练数据。",
              "它检查固定核方差公式及选点影响，是事后诊断，不是新增搜索算法。RMSE为尚未查询的真实合格点上的速度误差。"]
    for p in probes:
        lines += ["", f"### {p['case']} / repeat{p['repeat']} / {p['comparison']}", "",
                  f"共同观测{p['frozen_queries']}点；新增净空失败数据：`{json.dumps(p['added_observations'],ensure_ascii=False)}`。",
                  f"固定核新增数据后，最大方差增量={p['maximum_variance_increase']:.4g}，方差不增加检查={p['variance_monotone']}。",
                  "", "| 模式 | 组 | 下一点(6维) | 真成功 | 合格留出速度RMSE | 平均速度预测sd | 近最优点预测细节 |",
                  "|---|---|---|---|---:|---:|---|"]
        for mode in ("original_refit_predictions", "common_normalization_refit_predictions",
                     "common_normalization_fixed_last_hyper_predictions"):
            for arm,v in p[mode].items():
                lines.append(f"| {mode} | {arm} | {v['selected_caps']} | {v['selected_success']} | "
                             f"{v['feasible_holdout_rmse']} | {v['mean_predictive_sd']:.6g} | "
                             f"`{json.dumps(v['near_optimal'],ensure_ascii=False)}` |")
    lines += ["", "## 审计", "",
              "仅净空失败筛选、真实观测一致、初始点配对、首分叉分类预测完全相同、查询无重复均通过。",
              "本次单点推断诊断曾遇到NumPy整数JSON序列化错误；搜索检查点不受影响。后处理仅将NumPy标量转换为Python标量，重新保存6次固定标签诊断，模型和搜索序列未改。"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-labels-only", action="store_true")
    parser.add_argument("--skip-fixed-labels", action="store_true")
    parser.add_argument("--resume-search", action="store_true")
    args = parser.parse_args()
    # This diagnostic examines the immutable PRE-FIX experiment, not the new default.
    root, source = Path("analysis_results/paper_cbo_clearance_only_20261009"), experiment.SOURCE
    if args.resume_search:
        manifest = experiment.read_json(root/"manifest.json")
        if manifest["code_sha256"] != experiment.sha(experiment.__file__):
            raise ValueError("Search source changed")
        search_jobs = [(str(root), str(source), case, arm, repeat, 16, manifest["code_sha256"])
                       for arm in experiment.ARMS for case in experiment.CASES for repeat in range(3)]
        with ProcessPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(experiment.run_one, j) for j in search_jobs]
            for n,future in enumerate(as_completed(futures),1):
                progress = dict(completed=n,total=36,result=future.result())
                write_json(root/"progress.json", progress)
                print(json.dumps(progress),flush=True)
    jobs = [(str(root),str(source),strong,seed) for strong in (False,True) for seed in (321,654,987)]
    if not args.skip_fixed_labels:
        with ProcessPoolExecutor(max_workers=6) as pool:
            for result in pool.map(diagnostic_fit, jobs):
                print(json.dumps(pack(result)), flush=True)
    if args.fixed_labels_only:
        return
    result = experiment.analyze(root, source)
    probes = [fixed_kernel_probe(root, source, d) for d in result["degraded"]]
    decisions = comparison_decisions(result)
    write_json(root/"causal_diagnostics.json", dict(probes=probes, decisions=decisions,
                                                  diagnostic_runner_sha256=experiment.sha(__file__)))
    report = experiment.render(result) + render_causal(result, probes, decisions)
    (root/"report_zh.md").write_text(report)
    Path("experiment_records/2026-10-09_clearance_only/report_zh.md").write_text(report)
    write_json(root/"completion.json", dict(complete=True, searches=36, cached_queries=576,
                                           fixed_data_fits=6, new_simulations=0,
                                           causal_probes=len(probes)))
    print(json.dumps(pack(dict(summaries=result["summaries"],decisions=decisions))), flush=True)


if __name__ == "__main__":
    main()
