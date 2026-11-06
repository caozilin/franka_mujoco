"""Audit paired CBO ablations and apply the preregistered adoption gates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from analyze_paper_cbo import score_run
from benchmark_paper_cbo import stable_seed, unpack
from benchmark_paper_cbo_ablation import DEFAULT_OUTPUT, VARIANTS, read_json, sha


def paired_interval(values, name):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return {"mean": float(values.mean()) if len(values) else None, "ci_adjusted": None}
    rng = np.random.RandomState(stable_seed("ablation_bootstrap", name, 20261008))
    means = values[rng.randint(len(values), size=(20000, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci_adjusted": np.quantile(means, [0.05/6, 1-0.05/6]).tolist(),
            "confidence": 1-0.05/3, "resampling_unit": "case, all 10 repeats averaged within case"}


def evaluate_adoption(delta16, delta32, feasible32, task_deltas, cost_ratio):
    """Fixed engineering gates, not a guarantee about arbitrary domains."""
    ci = delta16["ci_adjusted"]
    gain = delta16["mean"]
    evidence = ci is not None and ci[0] > 0 and gain >= 0.03-1e-12
    quality = delta32 >= -0.01-1e-12 and feasible32 >= -0.01-1e-12 and \
        all(v >= -0.05-1e-12 for v in task_deltas.values())
    cost = cost_ratio <= 2.0
    if gain <= 0 or not quality:
        decision = "不建议默认添加"
    elif not evidence:
        decision = "证据不足，不默认添加"
    elif not cost:
        decision = "质量收益明确，保留可选"
    else:
        decision = "值得默认添加"
    return {"decision": decision, "primary_evidence_pass": evidence,
            "quality_guardrails_pass": quality, "model_cost_guardrail_pass": cost}


def run_mean(case, variant, budget, key):
    return float(np.mean([r["scores"][str(budget)][key] for r in case["runs"][variant]]))


def summary(cases, variant):
    result = {"cases": len(cases), "budgets": {}}
    for budget in (8, 16, 32):
        result["budgets"][str(budget)] = {k: float(np.mean([run_mean(c, variant, budget, k) for c in cases]))
            if cases else None for k in ("found_feasible", "within_1pct", "within_5pct", "exact")}
    if cases:
        runs = [r for c in cases for r in c["runs"][variant]]
        result.update(compute_p95_seconds=float(np.quantile([r["compute_seconds"] for r in runs], 0.95)),
                      compute_median_seconds=float(np.median([r["compute_seconds"] for r in runs])),
                      first_feasible_censored_mean=float(np.mean([r["first_feasible_or_33"] for r in runs])),
                      first_1pct_censored_mean=float(np.mean([r["first_1pct_or_33"] for r in runs])))
    return result


def analyze(root):
    root = Path(root)
    reference = read_json(root / "reference_manifest.json")
    variants = [v for v in VARIANTS if (root / f"completion_{v}.json").exists()]
    if not variants or variants != list(VARIANTS[:len(variants)]):
        raise ValueError("Analyze completed consecutive stages starting at M0")
    settings = {}
    for v in variants:
        completion = read_json(root / f"completion_{v}.json")
        manifest = read_json(root / f"manifest_{v}.json")
        if not completion["complete"] or completion["cases"] != len(reference["data"]) or \
                completion["replicates"] != 10 or completion["budget"] != 32:
            raise ValueError("Formal analysis requires complete 212-case, 10-repeat, 32-query paired stages")
        settings[v] = manifest["settings"]
    common = lambda s: {k:v for k,v in s.items() if k != "ablation_code_sha256"}
    if any(common(s) != common(settings["m0"]) for s in settings.values()):
        raise ValueError("Stages did not use identical model/RNG settings")
    cases, hashes = [], {}
    baseline_equal = True
    for filename in reference["data"]:
        path = Path(filename)
        rows = sorted(read_json(path)["points"], key=lambda r: tuple(r["pre_caps_deg"]))
        case = f"{path.parent.parent.name}/{path.parent.name}"
        optimum = min((r["velocity_rad_s"] for r in rows if r["success"]), default=None)
        item = {"case": case, "task": path.parent.parent.name,
                "cohort": "custom" if path.parent.name.startswith("layout_") else "random_seed",
                "domain_size": len(rows), "optimum": optimum, "runs": defaultdict(list)}
        initial = {}
        for variant in variants:
            oracle = root / "reference_clearance" / path.parent.parent.name / path.parent.name / "grid_points.json" \
                if variant != "m0" else path
            expected = sorted(read_json(oracle)["points"], key=lambda r: tuple(r["pre_caps_deg"]))
            for replicate in range(10):
                checkpoint = root / "search" / case / f"{variant}_{replicate:03d}.json"
                record = read_json(checkpoint)
                if record["config"]["data_sha256"] != sha(oracle):
                    raise ValueError("Changed oracle during replay")
                actual = hashlib.sha256(json.dumps(record["config"], sort_keys=True).encode()).hexdigest()
                if record["config_sha256"] != actual:
                    raise ValueError("Changed checkpoint configuration")
                obs = unpack(record["state"])["observations"]
                if len(obs) != min(32, len(rows)) or len({o["index"] for o in obs}) != len(obs):
                    raise ValueError("Incomplete/repeated observations")
                for o in obs:
                    e = expected[o["index"]]
                    if any(o[k] != e[k] for k in ("success", "velocity_rad_s", "pre_caps_deg")):
                        raise ValueError("Observed outcome differs from oracle")
                    if variant != "m0" and any(o[k] != e[k] for k in ("trajectory_complete",
                        "observed_velocity_rad_s", "clearance_pass", "other_pass", "minimum_clearance_m")):
                        raise ValueError("Rich observation differs from oracle")
                initial[variant, replicate] = [o["index"] for o in obs[:4]]
                if variant == "m0":
                    old = read_json(Path(reference["baseline"]) / case / f"cbo_{replicate:03d}.json")
                    if obs != unpack(old["state"])["observations"]:
                        baseline_equal = False
                hashes[str(checkpoint.relative_to(root))] = sha(checkpoint)
                item["runs"][variant].append({"replicate": replicate, "compute_seconds": record["compute_seconds"],
                    "scores": {str(b): score_run(obs, optimum, b, len(rows)) for b in (8, 16, 32)},
                    "first_feasible_or_33": next((i+1 for i,o in enumerate(obs) if o["success"]), 33),
                    "first_1pct_or_33": next((i+1 for i,o in enumerate(obs) if optimum is not None and
                        o["success"] and o["velocity_rad_s"] <= optimum*1.01+1e-12), 33)})
        if any(initial[v,r] != initial["m0",r] for v in variants for r in range(10)):
            raise ValueError("Initial points are not paired")
        cases.append(item)
    if not baseline_equal:
        raise ValueError("M0 does not reproduce the original experiment point for point")
    primary = [c for c in cases if c["cohort"] == "random_seed" and c["domain_size"] > 16 and c["optimum"] is not None]
    if len(primary) != 44:
        raise ValueError("Changed preregistered primary population")
    groups = {"primary": primary,
              "large_domain": [c for c in primary if c["domain_size"] > 32],
              "custom_nonexhaustive": [c for c in cases if c["cohort"] == "custom" and
                                        c["domain_size"] > 16 and c["optimum"] is not None],
              "all_feasible": [c for c in cases if c["optimum"] is not None]}
    for task in sorted({c["task"] for c in primary}):
        groups[f"primary/{task}"] = [c for c in primary if c["task"] == task]
    summaries = {name: {v: summary(group, v) for v in variants} for name, group in groups.items()}
    comparisons = []
    for previous, current in zip(variants, variants[1:]):
        deltas = [run_mean(c,current,16,"within_1pct")-run_mean(c,previous,16,"within_1pct") for c in primary]
        delta16 = paired_interval(deltas, f"{current}-{previous}")
        delta32 = float(np.mean([run_mean(c,current,32,"within_1pct")-run_mean(c,previous,32,"within_1pct") for c in primary]))
        feasible32 = float(np.mean([run_mean(c,current,32,"found_feasible")-run_mean(c,previous,32,"found_feasible") for c in primary]))
        task_deltas = {task: float(np.mean([run_mean(c,current,32,"within_1pct")-run_mean(c,previous,32,"within_1pct")
            for c in primary if c["task"] == task])) for task in sorted({c["task"] for c in primary})}
        before, after = summaries["primary"][previous], summaries["primary"][current]
        ratio = after["compute_p95_seconds"] / max(before["compute_p95_seconds"],1e-12)
        comparisons.append({"previous": previous, "current": current, "delta16": delta16,
            "delta32_1pct": delta32, "delta32_feasible": feasible32, "delta32_by_task": task_deltas,
            "compute_p95_ratio": ratio, "improved_cases": sum(v>1e-12 for v in deltas),
            "equal_cases": sum(abs(v)<=1e-12 for v in deltas), "degraded_cases": sum(v < -1e-12 for v in deltas),
            **evaluate_adoption(delta16, delta32, feasible32, task_deltas, ratio)})
    reproducibility = {v:read_json(root/"reproducibility"/v/"audit.json") for v in variants[1:]
                       if (root/"reproducibility"/v/"audit.json").exists()}
    if any(not a["passed"] for a in reproducibility.values()):
        raise ValueError("A stage reproducibility audit failed")
    result = {"completed_variants": variants, "cases": cases, "summaries": summaries,
              "comparisons": comparisons, "checkpoint_hashes": hashes,
              "audit": {"original_m0_trace_equal": baseline_equal, "initial_designs_paired": True,
                        "observations_match_oracle": True, "no_repeated_queries": True,
                        "reproducibility_verified_variants":list(reproducibility)},
              "no_feasible_domain_cases": [c["case"] for c in cases if c["optimum"] is None]}
    if (root/"recorder_cost.json").exists():
        result["recorder_cost"]=read_json(root/"recorder_cost.json")
    if (root/"clearance_status.json").exists():
        result["clearance_collection"]=read_json(root/"clearance_status.json")
    write_json(root/"analysis.json",result)
    write_json(root / f"analysis_through_{variants[-1]}.json", result)
    return result


def render(result):
    lines = ["# CBO 观测信息增量消融", "", "## 固定主集合：44个非穷举可行实例", "",
             "| 方法 | 8次≤1% | 16次≤1% | 32次≤1% | 32次找到可行解 | 模型累计耗时P95(s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for variant, s in result["summaries"]["primary"].items():
        b = s["budgets"]
        lines.append(f"| {variant.upper()} | {b['8']['within_1pct']*100:.2f}% | {b['16']['within_1pct']*100:.2f}% | "
                     f"{b['32']['within_1pct']*100:.2f}% | {b['32']['found_feasible']*100:.2f}% | {s['compute_p95_seconds']:.3f} |")
    lines += ["", "## 逐阶段采纳判据", "", "| 比较 | 16次提升(pp) | 调整置信区间(pp) | 改善/持平/退化实例 | 成本P95倍率 | 判定 |",
              "|---|---:|---|---|---:|---|"]
    for c in result["comparisons"]:
        lo,hi = c["delta16"]["ci_adjusted"]
        lines.append(f"| {c['current'].upper()}−{c['previous'].upper()} | {c['delta16']['mean']*100:+.2f} | "
                     f"[{lo*100:+.2f}, {hi*100:+.2f}] | {c['improved_cases']}/{c['equal_cases']}/{c['degraded_cases']} | "
                     f"{c['compute_p95_ratio']:.2f} | {c['decision']} |")
    lines += ["", "置信区间：按实例配对bootstrap，10重复先在实例内平均；三比较Bonferroni调整，双侧98.333%。",
              "主门槛：16次≥3pp且区间下界>0；32次整体退化≤1pp、各任务退化≤5pp；模型P95≤2倍。",
              "", "## 分层结果", "", "| 集合 | 方法 | 实例数 | 16次≤1% | 32次≤1% | 首次1%解截断查询均值 |",
              "|---|---|---:|---:|---:|---:|"]
    for group, variants in result["summaries"].items():
        if group == "primary":
            continue
        for variant, s in variants.items():
            if not s["cases"]:
                continue
            lines.append(f"| {group} | {variant.upper()} | {s['cases']} | {s['budgets']['16']['within_1pct']*100:.2f}% | "
                         f"{s['budgets']['32']['within_1pct']*100:.2f}% | {s['first_1pct_censored_mean']:.2f} |")
    lines += ["", "未在32次内命中，查询数评分记33；不是声称第33次可以命中。",
              f"无可行域共{len(result['no_feasible_domain_cases'])}例，单列不进入近最优分母。",
              "", "## 审计", "", f"`{json.dumps(result['audit'],ensure_ascii=False)}`", "",
              "只有完成阶段进入本表；未完成M3不能作采纳结论。"]
    if "clearance_collection" in result:
        lines += ["", "## 完整轨迹补采", "", f"`{json.dumps(result['clearance_collection'],ensure_ascii=False)}`",
                  "", "旧5mm违规点物理插值被截断，其速度不复用。补采使用接触判失败，5mm作为最终标注约束。",
                  "原成功点速度保持一致；未完成求解或指标覆盖不完整的轨迹继续排除目标GP。"]
    if "recorder_cost" in result:
        cost=result["recorder_cost"]
        lines += ["", "## 净空记录成本", "",
                  f"4任务各1实例、每例3次开关配对，记录开/关耗时倍率中位数{cost['median_pair_ratio']:.2f}，"
                  f"P95={cost['p95_pair_ratio']:.2f}。这是单次replay成本，不包含模型推断。",
                  "此小型成本测量为辅助结果，不替换预先固定的模型P95采纳门槛。"]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    result = analyze(args.output)
    report = render(result)
    (args.output / "report_tables_zh.md").write_text(report)
    document=Path("experiment_records/2026-10-08_paper_cbo_ablation/report_zh.md")
    document.parent.mkdir(parents=True,exist_ok=True)
    document.write_text(report+"\n数据与断点：`"+str(args.output.resolve())+"`。协议见同目录 `protocol_zh.md`。\n")
    print(report)


if __name__ == "__main__":
    main()
