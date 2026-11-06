"""Score completed paper-CBO replays against exhaustive finite-grid optima."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import unpack, stable_seed


def score_run(observations, optimum, budget, domain_size):
    prefix = observations[:min(budget, domain_size)]
    if len(prefix) < min(budget, domain_size):
        raise ValueError("Incomplete search trace")
    successful = [o["velocity_rad_s"] for o in prefix if o["success"]]
    best = min(successful) if successful else None
    gap = (best - optimum) / max(abs(optimum), 1e-12) if best is not None and optimum is not None else None
    return {"queries": len(prefix), "found_feasible": best is not None, "best_speed": best,
            "relative_gap": gap, "within_1pct": gap is not None and gap <= 0.01 + 1e-12,
            "within_5pct": gap is not None and gap <= 0.05 + 1e-12,
            "exact": best is not None and optimum is not None and abs(best - optimum) <= 1e-9}


def paired_bootstrap(case_deltas, seed):
    values = np.array(case_deltas, dtype=float)
    if not len(values):
        return None
    if len(values) == 1:
        return {"mean": float(values[0]), "ci95": None,
                "resampling_unit": "single case; cross-case interval not estimable"}
    rng = np.random.RandomState(seed)
    means = values[rng.randint(len(values), size=(5000, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "resampling_unit": "case, with all search replicates averaged within case"}


def analyze(root: Path):
    manifest = json.loads((root / "manifest.json").read_text())
    completion = json.loads((root / "completion.json").read_text())
    if not completion["complete"]:
        raise ValueError("Experiment is incomplete")
    if any(completion[k] != manifest[k] for k in ("budget", "replicates")):
        raise ValueError("Completion record belongs to a different requested budget or replicate count")
    cases, trace_hashes = [], {}
    for filename in manifest["data"]:
        path = Path(filename)
        points = json.loads(path.read_text())["points"]
        ordered_points = sorted(points, key=lambda p: tuple(p["pre_caps_deg"]))
        case_id = f"{path.parent.parent.name}/{path.parent.name}"
        feasible = [p for p in points if p["success"]]
        optimum = min((p["velocity_rad_s"] for p in feasible), default=None)
        item = {"case": case_id, "task": path.parent.parent.name,
                "cohort": "custom" if path.parent.name.startswith("layout_") else "random_seed",
                "domain_size": len(points), "feasible_count": len(feasible), "optimum": optimum,
                "effective_dimensions": int(np.count_nonzero(np.ptp([p["pre_caps_deg"] for p in points], axis=0))),
                "runs": []}
        initial_designs = {}
        for method in ("cbo", "uniform"):
            for replicate in range(manifest["replicates"]):
                cp = root / case_id / f"{method}_{replicate:03d}.json"
                record = json.loads(cp.read_text())
                actual_config_hash = hashlib.sha256(json.dumps(record["config"], sort_keys=True).encode()).hexdigest()
                if actual_config_hash != record["config_sha256"]:
                    raise ValueError(f"Changed saved configuration: {cp}")
                if record["config"]["data_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError(f"Changed oracle: {path}")
                obs = unpack(record["state"])["observations"]
                initial_designs[method, replicate] = [o["index"] for o in obs[:4]]
                if len(obs) != min(manifest["budget"], len(points)) or len({o["index"] for o in obs}) != len(obs):
                    raise ValueError(f"Incomplete or repeated queries: {cp}")
                for observed in obs:
                    actual = ordered_points[observed["index"]]
                    if any(observed[k] != actual[k] for k in ("pre_caps_deg", "success", "velocity_rad_s")):
                        raise ValueError(f"Trace observation differs from oracle: {cp}")
                trace_hashes[str(cp.relative_to(root))] = hashlib.sha256(
                    json.dumps(obs, sort_keys=True).encode()).hexdigest()
                budgets = [b for b in (4, 8, 16, 32, 64) if b <= manifest["budget"]]
                item["runs"].append({"method": method, "replicate": replicate,
                    "compute_seconds": record["compute_seconds"],
                    "scores": {str(b): score_run(obs, optimum, b, len(points)) for b in budgets},
                    "first_within_1pct": next((i + 1 for i, o in enumerate(obs) if optimum is not None and
                        o["success"] and o["velocity_rad_s"] <= optimum * 1.01 + 1e-12), None)})
        if any(initial_designs["cbo", r] != initial_designs["uniform", r] for r in range(manifest["replicates"])):
            raise ValueError(f"Paired methods have different initial points: {case_id}")
        cases.append(item)
    groups = {"all": cases, "random_seed": [c for c in cases if c["cohort"] == "random_seed"],
              "custom": [c for c in cases if c["cohort"] == "custom"]}
    for task in sorted({c["task"] for c in cases}):
        for cohort in ("random_seed", "custom"):
            chosen = [c for c in cases if c["task"] == task and c["cohort"] == cohort]
            if chosen:
                groups[f"{cohort}/{task}"] = chosen
    summaries = {}
    for label, group in groups.items():
        if not group:
            continue
        summary = {"cases": len(group), "feasible_cases": sum(c["optimum"] is not None for c in group), "budgets": {}}
        for b in budgets:
            # Report both the full cohort and domains larger than the query budget.
            for scope in ("all", "nonexhaustive"):
                selected = [c for c in group if c["optimum"] is not None and
                            (scope == "all" or c["domain_size"] > b)]
                metrics = {"feasible_cases": len(selected)}
                for method in ("cbo", "uniform"):
                    scores = [r["scores"][str(b)] for c in selected for r in c["runs"] if r["method"] == method]
                    gaps = [s["relative_gap"] for s in scores if s["relative_gap"] is not None]
                    metrics[method] = {k: float(np.mean([s[k] for s in scores])) if scores else None
                                       for k in ("found_feasible", "within_1pct", "within_5pct", "exact", "queries")}
                    metrics[method]["median_gap_conditional_on_found"] = float(np.median(gaps)) if gaps else None
                deltas = [np.mean([r["scores"][str(b)]["within_1pct"] for r in c["runs"] if r["method"] == "cbo"]) -
                          np.mean([r["scores"][str(b)]["within_1pct"] for r in c["runs"] if r["method"] == "uniform"])
                          for c in selected]
                metrics["paired_1pct_gain"] = paired_bootstrap(deltas, stable_seed(label, b, scope))
                summary["budgets"][f"{b}/{scope}"] = metrics
        summaries[label] = summary
    result = {"summaries": summaries, "cases": cases, "trace_hashes": trace_hashes,
              "search_replicates": manifest["replicates"], "query_budget": manifest["budget"],
              "total_domain_points": sum(c["domain_size"] for c in cases),
              "objective": "Mean joint-L2 velocity of successful closed-loop trajectories; minimize",
              "audit": {"complete_traces_verified": len(trace_hashes), "observations_match_oracle": True,
                        "no_repeated_queries": True, "paired_initial_designs_equal": True,
                        "configuration_and_data_hashes_verified": True},
              "no_feasible_domain_cases": [c["case"] for c in cases if c["optimum"] is None]}
    write_json(root / "analysis.json", result)
    return result


def report(root: Path, result: dict) -> str:
    """Render numerical tables; interpretation is kept in the reviewed report."""
    def pct(value):
        return "—" if value is None else f"{100 * value:.1f}%"
    lines = ["# 约束 EI 与均匀采样：实验结果", "",
        f"完成 {len(result['cases'])} 个实例，每例每种方法 {result['search_replicates']} 次固定种子搜索。"
        f"预算上限 {result['query_budget']} 点；参考网格共 {result['total_domain_points']} 个组合。", "",
        "最优解及 1%/5% 误差阈值均相对于各自有限网格内的成功轨迹速度最小值。"
        "表内概率对实例及其搜索重复等权平均；失败没有速度值。", "",
        "## 主组与自定义布局", "",
        "| 集合 | 预算 | 口径 | 有可行解实例数 | CBO 找到成功 | 均匀找到成功 | CBO ≤1% | 均匀 ≤1% | CBO ≤5% | 均匀 ≤5% |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in ("random_seed", "custom"):
        for key, item in result["summaries"].get(group, {}).get("budgets", {}).items():
            b, scope = key.split("/")
            a, u = item["cbo"], item["uniform"]
            lines.append(f"| {group} | {b} | {scope} | {item['feasible_cases']} | " + " | ".join(
                pct(v) for v in (a["found_feasible"], u["found_feasible"], a["within_1pct"],
                                u["within_1pct"], a["within_5pct"], u["within_5pct"])) + " |")
    lines += ["", "`all` 为该集合全部有可行点的实例；`nonexhaustive` 仅保留网格点数大于预算的实例。", "",
              "## 非穷举子集：逐任务比较", "",
              "| 集合 / 任务 | 预算 | 实例数 | CBO ≤1% | 均匀 ≤1% | CBO 提升（百分点） | 实例配对 bootstrap 95% CI |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for group, summary in result["summaries"].items():
        if "/" not in group:
            continue
        for b in (8, 16, 32):
            item = summary["budgets"].get(f"{b}/nonexhaustive")
            if not item or not item["feasible_cases"]:
                continue
            delta = item["paired_1pct_gain"]
            ci = (f"[{delta['ci95'][0]*100:+.1f}, {delta['ci95'][1]*100:+.1f}]"
                  if delta["ci95"] is not None else "单实例，不估计跨实例区间")
            lines.append(f"| {group} | {b} | {item['feasible_cases']} | {pct(item['cbo']['within_1pct'])} | "
                         f"{pct(item['uniform']['within_1pct'])} | {delta['mean']*100:+.1f} | "
                         f"{ci} |")
    lines += ["", "## 12 个自定义布局逐例", "",
              "| 任务 / 布局 | 维度 | 成功 / 网格 | 网格最优速度 rad/s | CBO 8次≤1% | 均匀8次≤1% | CBO 16次≤1% | 均匀16次≤1% | CBO 32次≤1% | 均匀32次≤1% |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in result["cases"]:
        if c["cohort"] != "custom":
            continue
        scores = []
        for b in (8, 16, 32):
            for method in ("cbo", "uniform"):
                scores.append(pct(float(np.mean([r["scores"][str(b)]["within_1pct"] for r in c["runs"]
                    if r["method"] == method]))) if c["optimum"] is not None else "无可行点")
        opt = f"{c['optimum']:.6f}" if c["optimum"] is not None else "—"
        lines.append(f"| {c['case']} | {c['effective_dimensions']} | {c['feasible_count']} / {c['domain_size']} | "
                     f"{opt} | " + " | ".join(scores) + " |")
    lines += ["", "## 计算和查询成本", "",
              "以下是已记录的单条搜索耗时，含模型推断、选点和内存回放，不含 JSON 写盘。"
              "各条搜索在 10 路并行负载下计时，求和不是整场实验的墙钟时长。", "",
              "| 方法 | 搜索条数 | 耗时中位数 s | 耗时 P95 s | 平均查询点数 |",
              "|---|---:|---:|---:|---:|"]
    for method in ("cbo", "uniform"):
        runs = [r for c in result["cases"] for r in c["runs"] if r["method"] == method]
        times = [r["compute_seconds"] for r in runs]
        queries = [r["scores"][str(result["query_budget"])]["queries"] for r in runs]
        lines.append(f"| {method} | {len(runs)} | {np.median(times):.3f} | {np.quantile(times,.95):.3f} | {np.mean(queries):.2f} |")
    lines += ["", "每例首先测量全开 30° 的共同成本为额外 1 次仿真，不计入上述网格内查询预算。"
              "完整网格只用作离线评分基准，在线搜索不读取未采样点结果。", "",
              "## 无成功点的网格", "",
              f"共 {len(result['no_feasible_domain_cases'])} 例。这些实例仍按预算搜索，但不纳入最优速度概率的分母。"
              "有限预算搜索未找到可行解本身不构成不可达证明；这里的无可行点由完整枚举确认。", ""]
    lines.extend(f"- {c}" for c in result["no_feasible_domain_cases"])
    lines += ["", "## 文件", "",
        f"- 完整结果：`{root}/analysis.json`（逐实例、逐重复、全部预算前缀、采样记录哈希）。",
        f"- 搜索轨迹及恢复状态：`{root}/任务/实例/cbo_XXX.json` 和 `uniform_XXX.json`。",
        f"- 配置和完成记录：`{root}/manifest.json`、`completion.json`。",
        "- 真实网格复现核验：`analysis_results/paper_cbo_reproducibility_20261008/audit.json`。",
        "- 方法、版本和实验范围：`experiment_records/2026-10-08_paper_cbo/protocol_zh.md`。", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    result = analyze(args.root)
    (args.root / "report_tables_zh.md").write_text(report(args.root, result))
    print(json.dumps(result["summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
