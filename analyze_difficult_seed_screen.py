"""Audit raw FK pairs independently and export screening results, including seeds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from scipy.stats import beta

from tasktol.data.annotation_io import write_json
from benchmark_difficult_seed_screen import OUTPUT


def read(path):
    return json.loads(Path(path).read_text())


def inverse_sampling_interval(events, draws, alpha=.05):
    """Invert negative-binomial tails for stopping at exactly events successes."""
    if not 0 < events <= draws:
        raise ValueError("Need 0 < events <= draws")
    return [float(beta.ppf(alpha/2, events, draws-events+1)),
            1.0 if draws == events else float(beta.ppf(1-alpha/2, events, draws-events))]


def audit(output):
    manifest, summary = read(output/"manifest.json"), read(output/"summary.json")
    all_rows, tasks = [], []
    for task in summary["tasks"]:
        rows = []
        exclusions = {e["seed"] for e in manifest.get("exclusions",[]) if e["task_id"] == task["task_id"]}
        traversed = task.get("traversed_seed_indices", task["tested_seeds"])
        for seed in range(traversed):
            root = output/task["task_id"]/f"seed_{seed:05d}"
            if seed in exclusions:
                record = read(root/"excluded.json")
                assert record["excluded_from_probability_denominator"] and not record["selected"]
                continue
            pair, config = read(root/"pair.json"), read(root/"base_config.json")
            assert pair["seed"] == seed and pair["task_id"] == task["task_id"]
            assert pair["config_sha256"] == config["config_sha256"]
            if "source_pair_path" in pair:
                assert hashlib.sha256(Path(pair["source_pair_path"]).read_bytes()).hexdigest() == pair["source_pair_sha256"]
            raw = [read(path) for path in pair["raw_trial_paths"]]
            for path, expected in zip(pair["raw_trial_paths"], pair["raw_trial_sha256"]):
                assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
            states = []
            for condition, trial in zip(("full30", "nominal"), raw):
                assert not trial["runtime_error"]
                p = trial["rollout"]
                result = p["counterfactual_result"]
                spec, e = result["spec"], result["evaluation"]
                assert spec["seed"] == seed
                assert spec["execution_mode"] == "kinematic" and e["physics_steps"] == 0
                assert spec["kinematic_record_robot_table_clearance"]
                assert spec["sqp_loss_weights"] == [1,0,0] and spec["ipopt_max_iterations"] == 20
                randomized = manifest.get("environment_randomization", False)
                assert spec["environment_seed"] == (seed if randomized else -1) and spec["angle_deg"] == 0
                assert spec["environment_randomization_probability"] == (1.0 if randomized else 0.0)
                routing = result["domain_randomization"]["seed_routing"]
                assert routing["environment_randomization_enabled"] == randomized
                for component in ("table_seed", "front_camera_seed", "lighting_seed"):
                    assert routing[component] == (seed if randomized else -1)
                assert spec["sqp_max_time_s"] == 0
                assert not e["task_interaction"] and not e["objects_considered"]
                states.append(result["domain_randomization"])
                if manifest.get("white_region_containment"):
                    initialization = result["domain_randomization"]
                    bounds = initialization["table_bounds_xy_m"]
                    margin = initialization["table_edge_margin_m"]
                    regions = initialization["white_region_footprints_xy_m"]
                    if task["task_id"].startswith("geometry_region_"):
                        assert len(regions) == 1
                    for region in regions:
                        assert len(region["footprint"]) >= 4
                        assert all(
                            bounds[axis][0] + margin - 1e-9 <= point[axis]
                            <= bounds[axis][1] - margin + 1e-9
                            for point in region["footprint"] for axis in (0, 1)
                        ), "White target footprint extends outside table"
                complete = bool(e["trajectory_complete"] and e["optimizer_feasible"] and
                    e["executed_frames"] > 0 and result["trajectory_kinematics"]["samples"] == e["executed_frames"])
                minimum = e["robot_table_clearance"]["distribution"]["minimum_m"]
                clearance = minimum is not None and math.isfinite(minimum) and minimum >= .005
                qualified = bool(result["task_success"] and e["optimizer_feasible"] and complete and clearance)
                assert trial["success"] == qualified == pair[condition]["success"]
                assert pair[condition]["trajectory_complete"] == complete
                if qualified:
                    v = result["trajectory_kinematics"]["mean_joint_velocity_rad_s"]
                    assert math.isfinite(v) and trial["velocity_rad_s"] == v == pair[condition]["velocity_rad_s"]
                else:
                    assert trial["velocity_rad_s"] is None
                for stage, name in enumerate(("pre", "post")):
                    caps = config[f"full30_{name}_caps_deg"] if condition == "full30" else [0]*6
                    assert trial[f"{name}_caps_deg"] == caps
                    assert spec["sqp_subtask_stage_negative_limits_deg"][0][stage] == caps[::2]
                    assert spec["sqp_subtask_stage_positive_limits_deg"][0][stage] == caps[1::2]
            assert states[0] == states[1], "Paired seeded initialization differs"
            full, nominal = pair["full30"], pair["nominal"]
            comparable = full["success"] and nominal["success"]
            selected = not full["success"] or (comparable and full["velocity_rad_s"]-nominal["velocity_rad_s"] > 1e-12)
            assert pair["selected"] == selected
            assert pair["comparable"] == comparable
            rows.append(pair)
        assert len(rows) == task["tested_seeds"]
        selected = [r["seed"] for r in rows if r["selected"]]
        assert selected == task["selected_seeds"] and len(selected) == task["selected_count"]
        if task["target_reached"]:
            assert len(selected) == manifest["target"] and rows[-1]["selected"]
            assert sum(r["selected"] for r in rows[:-1]) == manifest["target"]-1
        assert task["full30_failed"] == sum(not r["full30"]["success"] for r in rows)
        assert task["full30_velocity_worse"] == sum(r["category"] == "full30_velocity_worse" for r in rows)
        assert task["nominal_failed"] == sum(not r["nominal"]["success"] for r in rows)
        extra = dict(task)
        extra["inverse_sampling_95pct_interval_iid"] = (inverse_sampling_interval(len(selected), len(rows))
            if task["target_reached"] else None)
        tasks.append(extra)
        all_rows.extend(rows)
    payload = dict(complete=summary["complete"], all_targets_reached=summary["all_targets_reached"],
        environment_randomization=manifest.get("environment_randomization", False),
        exclusions=manifest.get("exclusions",[]), excluded_count=summary.get("excluded_count",0),
        audited_pairs=len(all_rows), audited_backend_calls=2*len(all_rows), tasks=tasks,
        checks=["raw file hashes", "same paired randomization", "physics_steps=0", "authored signed bounds",
                "full solve and >=5mm independently qualified", "finite full speed only", "selection rule",
                "contiguous seed prefix excluding explicit exclusions; stopping at exactly25"])
    if manifest.get("white_region_containment"):
        payload["checks"].append("actual white target footprint inside translated table with 15mm margin")
    write_json(output/"analysis.json", payload)
    fields = ["task_id", "seed", "selected", "category", "comparable", "full30_success", "full30_reason",
        "full30_velocity_rad_s", "full30_minimum_table_clearance_m", "nominal_success", "nominal_reason",
        "nominal_velocity_rad_s", "nominal_minimum_table_clearance_m", "relative_velocity_change"]
    with (output/"pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            flat = {k:row[k] for k in fields if k in row}
            for condition in ("full30", "nominal"):
                for key in ("success", "reason", "velocity_rad_s", "minimum_table_clearance_m"):
                    flat[f"{condition}_{key}"] = row[condition][key]
            writer.writerow(flat)
    lines = ["# 十任务30°困难seed筛选结果", "",
        f"环境域随机化：{'全部开启，概率1.0' if payload['environment_randomization'] else '关闭'}；物体初始化按seed随机化。",
        f"状态：{'已完成' if payload['complete'] else '进行中'}；逐seed配对审计{len(all_rows)}例，"
        f"对应{2*len(all_rows)}次正式纯FK评估。",
        "", "困难定义：30°不合格（包括最小桌面净空不足5mm），或两组合格但30°速度更差。",
        "无容差失败不作为速度比较基准；两组均失败仍选入并单列。成功不是物体物理操作成功。",
        f"显式排除{payload['excluded_count']}个已遍历seed，不计机器人失败或概率分母。排除名单：{payload['exclusions']}。",
        "", "| 任务 | 已遍历 | 入选 | 30°失败 | 速度退化 | 无容差失败 | 观察比例 | 停止规则概率估计 | 95%区间 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for t in tasks:
        fmt = lambda v: f"{100*v:.2f}%" if v is not None else "—"
        ci = t["inverse_sampling_95pct_interval_iid"]
        interval = f"{fmt(ci[0])}–{fmt(ci[1])}" if ci else "—"
        lines.append(f"| {t['task_name']} | {t['tested_seeds']} | {t['selected_count']} | {t['full30_failed']} | "
            f"{t['full30_velocity_worse']} | {t['nominal_failed']} | {fmt(t['observed_difficulty_fraction'])} | "
            f"{fmt(t['inverse_sampling_unbiased_probability'])} | {interval} |")
    lines += ["", "观察比例为入选数/遍历数。达到25例时，逆二项停止规则的概率估计为24/(T−1)；"
        "置信区间通过逆二项尾概率反演。无偏性与区间覆盖率以初始化独立同分布为前提；"
        "这些估计描述剔除显式异常后的有效项目seed初始化分布，不外推为真实机器人操作总体概率。",
        "", "## 入选seed", ""]
    for t in tasks:
        lines += [f"### {t['task_name']}", "", ", ".join(map(str,t["selected_seeds"])) or "暂无", ""]
    lines += ["## 数据入口", "", "- manifest.json：冻结配置和代码指纹。",
        "- summary.json：实时进度、遍历次数和后端调用次数。",
        "- analysis.json：独立核验结果与概率区间。",
        "- pairs.csv：全部已测试seed的配对指标，不只保留入选者。",
        "- 各任务seed_XXXXX/pair.json、trials/*.json：原始配置、释放峰值、完整后端结果和净空。", ""]
    (output/"report_zh.md").write_text("\n".join(lines))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = audit(args.output)
    print(json.dumps({k:result[k] for k in ("complete", "all_targets_reached", "audited_pairs", "audited_backend_calls")}))


if __name__ == "__main__":
    main()
