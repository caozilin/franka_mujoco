"""Describe complete grids and replay held-out-seed prior-guided sampling.

No additional rollouts are run here. Every test seed is excluded from its
prior's training data. Failed points never carry a speed observation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_seed_pre_grid_prior import DEFAULT_OUTPUT, TASK_IDS, TASK_NAMES

BUDGETS = (4, 8, 16, 32, 64, 128)


def normalized_caps(points: list[dict], maximum) -> np.ndarray:
    upper = np.asarray(maximum, dtype=float)
    return np.divide(np.asarray([p["pre_caps_deg"] for p in points], dtype=float), upper,
                     out=np.zeros((len(points), 6)), where=upper > 0)


def load_cases(root: Path) -> list[dict]:
    summary = json.loads((root / "summary.json").read_text())
    if not summary["complete"]:
        raise ValueError("Analysis requires all selected seeds and all grid points to finish")
    result = []
    for row in summary["results"]:
        case_root = root / row["task_id"] / f"seed_{row['seed']:03d}"
        points = json.loads((case_root / "grid_points.json").read_text())["points"]
        for p in points:
            if p["runtime_error"] or (not p["success"] and p["velocity_rad_s"] is not None):
                raise ValueError("Incomplete or invalid failed-point metric")
        result.append({**row, "points": points,
                       "x": normalized_caps(points, row["aligned_maximum_deg"]),
                       "active": np.asarray(row["aligned_maximum_deg"]) > 0})
    return result


def prior_scores(test: dict, training: list[dict], bandwidth: float = 0.18) -> tuple[np.ndarray, np.ndarray, int]:
    """Equal seed weight, equal weight within each seed's 5%-optimal band.

    Condition first on the nearest release-support mask. Fit a joint Gaussian
    kernel mixture and the product of its one-dimensional marginal mixtures.
    Candidate outcomes are never inspected by this scoring routine.
    """
    donors = [r for r in training if r["near_optimal_keys"]["0.05"]]
    if not donors:
        return np.ones(len(test["x"])), np.ones(len(test["x"])), 0
    distances = [np.count_nonzero(r["active"] != test["active"]) for r in donors]
    nearest = min(distances)
    donors = [r for r, d in zip(donors, distances) if d == nearest]
    active = test["active"]
    joint = np.zeros(len(test["x"]))
    marginals = np.zeros((len(test["x"]), int(active.sum())))
    for donor in donors:
        keys = set(donor["near_optimal_keys"]["0.05"])
        templates = donor["x"][[p["point_key"] in keys for p in donor["points"]]][:, active]
        difference = (test["x"][:, None, active] - templates[None, :, :]) / bandwidth
        kernels = np.exp(-0.5 * np.square(difference))
        joint += kernels.prod(axis=2).mean(axis=1)
        marginals += kernels.mean(axis=1)
    joint /= len(donors)
    marginals /= len(donors)
    independent = marginals.prod(axis=1)
    return joint, independent, len(donors)


def mixed_weights(score: np.ndarray, uniform_fraction: float = 0.2) -> np.ndarray:
    p = score / score.sum() if score.sum() > 0 else np.ones(len(score)) / len(score)
    return (1 - uniform_fraction) * p + uniform_fraction / len(score)


def sampled_order(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Exponential race is a weighted permutation without replacement.
    return np.argsort(-np.log(np.maximum(rng.random(len(weights)), 1e-300)) / weights)


def replay(cases: list[dict], repeats: int = 50) -> dict:
    records = []
    for task_index, task_id in enumerate(TASK_IDS):
        task_cases = [r for r in cases if r["task_id"] == task_id]
        for test in task_cases:
            training = [r for r in task_cases if r["seed"] != test["seed"]]
            joint, independent, donor_count = prior_scores(test, training)
            weights = {"uniform": np.ones(len(joint)) / len(joint),
                       "joint_mixture": mixed_weights(joint),
                       "independent_mixture": mixed_weights(independent)}
            successful = np.array([p["success"] for p in test["points"]])
            speed = np.array([p["velocity_rad_s"] if p["success"] else np.inf for p in test["points"]])
            optimal = test["best"]["velocity_rad_s"] if test["best"] else None
            for method, weight in weights.items():
                outcomes = {b: [] for b in BUDGETS}
                for iteration in range(repeats):
                    rng = np.random.default_rng(20261007 + task_index * 100000 + test["seed"] * 100 + iteration)
                    order = sampled_order(weight, rng)
                    for budget in BUDGETS:
                        chosen = order[:min(budget, len(order))]
                        found = bool(successful[chosen].any())
                        regret = float(speed[chosen].min() / optimal - 1) if found and optimal else None
                        outcomes[budget].append({"found_success": found,
                            "hit_1pct": regret is not None and regret <= 0.01 + 1e-12,
                            "hit_5pct": regret is not None and regret <= 0.05 + 1e-12,
                            "relative_regret": regret})
                for budget, trials in outcomes.items():
                    finite = [r["relative_regret"] for r in trials if r["relative_regret"] is not None]
                    records.append({"task_id": task_id, "seed": test["seed"], "method": method,
                        "budget": budget, "actual_budget": min(budget, len(speed)), "repeats": repeats,
                        "grid_size": len(speed), "domain_feasible": optimal is not None,
                        "donor_seed_count": donor_count,
                        "success_probability": sum(r["found_success"] for r in trials) / repeats,
                        "hit_1pct_probability": sum(r["hit_1pct"] for r in trials) / repeats,
                        "hit_5pct_probability": sum(r["hit_5pct"] for r in trials) / repeats,
                        "conditional_mean_relative_regret": float(np.mean(finite)) if finite else None})
    aggregates = []
    for task_id in (*TASK_IDS, "all"):
        for method in ("uniform", "joint_mixture", "independent_mixture"):
            for budget in BUDGETS:
                for scope in ("all_feasible", "grid_larger_than_budget"):
                    selected = [r for r in records if (task_id == "all" or r["task_id"] == task_id)
                                and r["method"] == method and r["budget"] == budget and r["domain_feasible"]
                                and (scope == "all_feasible" or r["grid_size"] > budget)]
                    aggregates.append({"task_id": task_id, "method": method, "budget": budget, "scope": scope,
                        "seed_count": len(selected), **{field: float(np.mean([r[field] for r in selected])) if selected else None
                        for field in ("success_probability", "hit_1pct_probability", "hit_5pct_probability")}})
    return {"definition": "leave-one-seed-out, same task, nearest support mask, 5%-near-optimal kernel templates; 20% uniform mixture",
            "bandwidth": 0.18, "uniform_fraction": 0.2, "random_repeats": repeats,
            "denominator": "feasible domains only; zero-success domains separately reported",
            "per_seed": records, "aggregates": aggregates}


def describe_task(cases: list[dict], task_id: str) -> dict:
    selected = [r for r in cases if r["task_id"] == task_id]
    feasible = [r for r in selected if r["best"]]
    boundary = Counter()
    normalized_best = []
    for r in feasible:
        caps = r["best"]["pre_caps_deg"]
        for i, upper in enumerate(r["aligned_maximum_deg"]):
            if upper:
                value = caps[i] / upper
                normalized_best.append(value)
                boundary["zero" if value == 0 else "upper" if value == 1 else "interior"] += 1
    near_fractions = {epsilon: [len(r["near_optimal_keys"][epsilon]) / r["grid_point_count"] for r in feasible]
                      for epsilon in ("0.01", "0.05", "0.1")}
    rescued = [r["seed"] for r in feasible if not r["full30_success"]]
    improvements = [r["best_improvement_vs_nominal"] for r in feasible if r["best_improvement_vs_nominal"] is not None]
    zero_success = [r["seed"] for r in selected if not r["best"]]
    return {"task_id": task_id, "selected_seeds": len(selected), "grid_points": sum(r["grid_point_count"] for r in selected),
            "successful_points": sum(r["grid_success_count"] for r in selected), "feasible_seed_count": len(feasible),
            "zero_success_seeds": zero_success, "full30_success_count": sum(r["full30_success"] for r in selected),
            "strict_5mm_success_count": sum(r["nominal"]["success"] for r in selected), "rescued_full30_failure_seeds": rescued,
            "dimension_histogram": dict(Counter(r["effective_dimensions"] for r in selected)),
            "best_active_coordinate_categories": dict(boundary),
            "best_normalized_active_quantiles": np.quantile(normalized_best, [0, .25, .5, .75, 1]).tolist() if normalized_best else [],
            "near_optimal_grid_fraction_quantiles": {e: np.quantile(v, [0, .25, .5, .75, 1]).tolist() if v else []
                                                       for e, v in near_fractions.items()},
            "best_improvement_vs_strict_5mm_quantiles": np.quantile(improvements, [0, .25, .5, .75, 1]).tolist() if improvements else [],
            "failure_reasons": dict(sum((Counter(r["failure_reasons"]) for r in selected), Counter())),
            "best_by_seed": [{k: r[k] for k in ("seed", "aligned_maximum_deg", "effective_dimensions",
                "grid_point_count", "grid_success_count", "full30_success", "nominal", "best", "best_improvement_vs_nominal")}
                for r in selected]}


def render_report(root: Path, descriptive: dict, validation: dict) -> str:
    manifest = json.loads((root / "manifest.json").read_text())
    lines = ["# 四任务历史困难 seed：5° PRE 全量搜索与先验验证", "",
        "## 方法与范围", "",
        "每任务 50 个 seed，优先保留历史速度退化，再补入历史全开失败，最后固定随机补齐。"
        "这份统计描述历史困难实例队列。Panda、实时名义系、H=1、仅速度损失、EMA=0、"
        "Ipopt 20 次迭代。标注要求机器人与桌面至少 5mm；求解拒绝即失败。", "",
        "先运行 PRE/POST 允许轴 30°，即使失败也保存 PRE 六方向峰值。峰值向下取整到 5°，"
        "联合枚举每方向 0 到该上限的全部组合，POST 固定允许轴 30°。"
        "全局最优指这个 PRE 候选域内的成功点速度最小值。名义参考为 PRE/POST 都为 0，"
        "同样应用 5mm 标注条件。历史筛选数据仅要求接触失败，规则差异单独保留。", "",
        "## 全搜索结果", "",
        "| 任务 | 网格点 | 有成功组合 seed | 30°成功 seed | 裁剪救回 seed | 名义5mm成功 seed |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in descriptive["tasks"]:
        lines.append(f"| {descriptive['task_names'][row['task_id']]} | {row['grid_points']} | "
            f"{row['feasible_seed_count']}/50 | {row['full30_success_count']}/50 | "
            f"{len(row['rescued_full30_failure_seeds'])} | {row['strict_5mm_success_count']}/50 |")
    lines += ["", "## 最优位置与近最优区域先验", "",
        "各有效坐标按自身搜索上限归一化。每个 seed 等权；每个 seed 内的 5% 近最优点等权。"
        "以下边界分布为确定性最优点的描述，实际拟合使用整个 5% 近最优区域。", "",
        "| 任务 | 最优有效坐标 0/内部/上限 | 有效维度分布 | 5%近最优网格比例（最小/中位/最大） |",
        "|---|---|---|---|"]
    for row in descriptive["tasks"]:
        boundary = row["best_active_coordinate_categories"]
        quantiles = row["near_optimal_grid_fraction_quantiles"]["0.05"]
        fraction = "/".join(f"{quantiles[i]:.1%}" for i in (0, 2, 4)) if quantiles else "无成功组合"
        lines.append(f"| {descriptive['task_names'][row['task_id']]} | "
            f"{boundary.get('zero', 0)}/{boundary.get('interior', 0)}/{boundary.get('upper', 0)} | "
            f"{row['dimension_histogram']} | {fraction} |")
    lines += ["", "## 按 seed 留出验证", "",
        "每次留出一个 seed，仅使用同任务其余 seed 拟合，优先匹配有效方向集合。"
        "联合核模板保留方向之间的耦合；独立模型使用同一批模板的各维边缘乘积。"
        "两者混入 20% 均匀概率，带宽预设为归一化尺度 0.18，不使用测试结果调参。"
        "每 seed/方法 50 次随机无放回采样，预算 4/8/16/32/64/128。", "",
        "下表仅含有成功组合、且网格大于预算的 seed，避免穷举小网格造成虚高。"
        "数值为找到速度不超过全搜索最优 1.05 倍的概率，逐 seed 等权平均。", "",
        "| 预算 | seed数 | 均匀采样 | 联合先验 | 独立先验 | 联合相对均匀变化 |",
        "|---:|---:|---:|---:|---:|---:|"]
    for budget in BUDGETS:
        rows = {r["method"]: r for r in validation["aggregates"] if r["task_id"] == "all"
                and r["budget"] == budget and r["scope"] == "grid_larger_than_budget"}
        if not rows["uniform"]["seed_count"]:
            continue
        u, j, i = (rows[m]["hit_5pct_probability"] for m in ("uniform", "joint_mixture", "independent_mixture"))
        lines.append(f"| {budget} | {rows['uniform']['seed_count']} | {u:.1%} | {j:.1%} | {i:.1%} | {(j-u)*100:+.1f} pp |")
    lines += ["", "## 先验结论与使用方式", "",
        "候选先验按任务和有效方向条件化，使用联合近最优模板；先记录可行性，再评价成功轨迹速度。"
        "保留均匀探索分量，在固定预算下输出 best-so-far。无成功组合的 PRE 域单独报告，"
        "不能将其失败轨迹的指标当作最优速度，POST 固定 30° 与名义参考是不同条件。", ""]
    comparisons = {}
    for budget in (4, 8, 16, 32):
        rows = {r["method"]: r for r in validation["aggregates"] if r["task_id"] == "all"
                and r["budget"] == budget and r["scope"] == "grid_larger_than_budget"}
        if rows["uniform"]["seed_count"]:
            comparisons[budget] = rows["joint_mixture"]["hit_5pct_probability"] - rows["uniform"]["hit_5pct_probability"]
    if comparisons:
        better = [b for b, delta in comparisons.items() if delta > 0]
        lines.append(f"联合先验在预算 {better} 下的近最优命中率高于均匀采样。"
                     if better else "这组留出数据未显示联合核先验的近最优命中优势，当前预算搜索优先采用均匀探索。")
        lines.append("以下逐任务比较用于确定先验适用范围；平均命中率为这组 seed 的经验结果。")
        lines.append("")
    for task in descriptive["tasks"]:
        comparisons = []
        for budget in (4, 8, 16, 32):
            rows = {r["method"]: r for r in validation["aggregates"] if r["task_id"] == task["task_id"]
                    and r["budget"] == budget and r["scope"] == "grid_larger_than_budget"}
            if rows["uniform"]["seed_count"]:
                delta = 100 * (rows["joint_mixture"]["hit_5pct_probability"] - rows["uniform"]["hit_5pct_probability"])
                comparisons.append(f"预算{budget}：{delta:+.1f} pp（{rows['uniform']['seed_count']} seeds）")
        lines.append(f"- {descriptive['task_names'][task['task_id']]}：" + ("；".join(comparisons) if comparisons else
            "在这些预算下网格已穷尽，当前数据主要支持直接枚举。"))
        if task["zero_success_seeds"]:
            lines.append(f"  - 固定 POST30 域无成功组合：{task['zero_success_seeds']}。")
    lines += ["", "这组留出实验衡量同任务历史困难实例之间的迁移；推广到全部 100 seed 的分布，"
        "应增加均匀抽样的独立测试集。复杂度由评估预算 B 控制，全量网格提供离线验证标签。", "",
        "## 数据与复现", "", f"数据根目录：`{root.resolve()}`。", "",
        "- `manifest.json`：精确 seed 列表、筛选理由、历史指标、配置和执行代码指纹。",
        "- `任务/seed_XXX/trials/*.json`：每点结果、失败原因、PRE/POST释放统计、完整后端摘要。",
        "- `任务/seed_XXX/runtime/`：正式后端原始输出，重试不覆盖旧数据。",
        "- `任务/seed_XXX/grid_points.json` 和 `summary.json`：网格、最优点、近最优点。",
        "- `prior_descriptive.json`：逐任务及逐 seed 描述统计。",
        "- `prior_leave_one_seed_out.json`：完整固定预算对照结果。", "",
        "```bash", "env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\",
        "  UV_CACHE_DIR=/tmp/franka_custom_grid_uv_cache uv run --no-sync python \\",
        "  benchmark_seed_pre_grid_prior.py --workers 10 --budget-seconds 86400 --analyze-on-complete", "```", "",
        "## 选定 seed", ""]
    for task_id in TASK_IDS:
        rows = manifest["cohort"][task_id]
        lines.append(f"- {descriptive['task_names'][task_id]}：{[r['seed'] for r in rows]}；"
                     f"筛选分类 {dict(Counter(r['selection_category'] for r in rows))}。")
    return "\n".join(lines) + "\n"


def analyze(root: Path, repeats: int = 50) -> None:
    cases = load_cases(root)
    descriptive = {"cohort_scope": "50 seeds/task enriched for historical failures and speed degradation",
        "task_names": dict(zip(TASK_IDS, TASK_NAMES)), "tasks": [describe_task(cases, t) for t in TASK_IDS]}
    write_json(root / "prior_descriptive.json", descriptive)
    validation = replay(cases, repeats)
    write_json(root / "prior_leave_one_seed_out.json", validation)
    (root / "report_zh.md").write_text(render_report(root, descriptive, validation))
    print(json.dumps({"tasks": [{k: r[k] for k in ("task_id", "grid_points", "feasible_seed_count",
        "zero_success_seeds", "rescued_full30_failure_seeds", "best_active_coordinate_categories")}
        for r in descriptive["tasks"]], "pooled_validation": [r for r in validation["aggregates"]
        if r["task_id"] == "all"]}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    analyze(args.input, args.repeats)


if __name__ == "__main__":
    main()
