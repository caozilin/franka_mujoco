"""POST-first 30° peak probe and deterministic 5°-ceiled corner initialization.

Only the already identified 33 no-feasible PRE-grid cases are selected. Every
simulation is delegated to run_trial and the shared UI execution backend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import time

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import DIRECTIONS, effective_caps, run_trial
from benchmark_geometry_metric_diagnostics import _THREAD_ENV
from benchmark_seed_pre_grid_prior import code_fingerprint
from tasktol.tolerance.grid import box_corner_initial_caps, upward_aligned_maxima

OUTPUT = Path("analysis_results/post_first_corners_5deg_20261009")
HISTORY = Path("analysis_results/paper_cbo_20261008/analysis.json")
STAGE_ORDER = ("postgrasp", "pregrasp")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def initial_design(peaks, mask, step=5.0):
    if len(peaks) != 6 or len(mask) != 3:
        raise ValueError("Expected six signed directions and three mask axes")
    maximum = upward_aligned_maxima(effective_caps(peaks, mask), step)
    points = box_corner_initial_caps(maximum)
    k = sum(value > 0 for value in maximum)
    return dict(measured_peak_directional_deg=list(peaks), aligned_maximum_deg=list(maximum),
                effective_dimensions=k, theoretical_initial_count=2+2*k,
                unique_initial_count=len(points), initial_caps_deg=[list(p) for p in points],
                levels_deg=[[round(i*step, 12) for i in range(round(v/step)+1)] for v in maximum],
                initial_order="zero, maximum, each signed dimension maximum, each signed dimension zero")


def stage_config(base, stage, root, *, fixed_pre=None, fixed_post=None,
                 allow_nonzero_fixed_pre=False):
    if stage not in STAGE_ORDER:
        raise ValueError("Unknown stage")
    pre = list(fixed_pre or [0.0]*6)
    post = list(fixed_post or [0.0]*6)
    if any(len(caps) != 6 or any(not math.isfinite(v) or not 0 <= v <= 30 for v in caps) for caps in (pre, post)):
        raise ValueError("Stage bounds require six finite values between 0 and 30 degrees")
    if stage == "postgrasp" and any(pre) and not allow_nonzero_fixed_pre:
        raise ValueError("POST must be measured first with PRE fixed at zero")
    return dict(base, root=str(Path(root).resolve()), search_stage=stage,
                stage_mask=base["post_mask" if stage == "postgrasp" else "pre_mask"],
                fixed_pre_caps_deg=pre, fixed_post_caps_deg=post)


def initialize(output, history, step, limit=None, execution_mode="simulation"):
    if execution_mode not in ("simulation", "kinematic"):
        raise ValueError("Invalid execution mode")
    old = read(history)
    cases = sorted(old["no_feasible_domain_cases"])
    if limit is not None:
        cases = cases[:limit]
    fingerprint = code_fingerprint()
    configs = []
    for case_id in cases:
        custom = "/layout_" in case_id
        old_root = Path("analysis_results/custom_layout_pre_grid_5deg_20261007" if custom else
                        "analysis_results/seed_pre_grid_prior_5deg_20261007")/case_id
        old_config = read(old_root/"grid_config.json")
        snapshot = old_root/"layout.json" if custom else None
        if snapshot is not None and not snapshot.is_file():
            raise ValueError("Missing original custom snapshot")
        base = dict(case=old_config["case"], case_id=case_id, snapshot=str(snapshot.resolve()) if snapshot else None,
                    snapshot_sha256=sha(snapshot) if snapshot else None,
                    pre_mask=old_config["pre_mask"], post_mask=old_config["post_mask"],
                    step_deg=step, clearance_m=0.005, record_robot_table_clearance=True,
                    constraint_only_clearance_recording=True, direction_order=list(DIRECTIONS),
                    frame_mode="realtime_nominal", objective="squared_delta_q_only; EMA release=0",
                    preset_horizon=1, ipopt_max_iterations=20, ipopt_max_cpu_time_s=1e6,
                    code_sha256=fingerprint, runner_sha256=sha(__file__),
                    stage_order=list(STAGE_ORDER), grid_peak_statistic="selected stage peak_directional_deg",
                    alignment="ceil step-degree multiples; hard maximum 30 degrees; 1e-5 degree numerical snap")
        if execution_mode == "kinematic":
            base.update(execution_mode=execution_mode,
                        clearance_domain="solved_joint_positions_10hz_fk; no physics/interpolation",
                        task_success_semantics="kinematic feasibility, not physical placement")
        config = stage_config(base, "postgrasp", output/case_id)
        config["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        path = Path(config["root"])/"base_config.json"
        if path.exists() and read(path) != config:
            raise ValueError(f"Changed experiment configuration: {path}")
        write_json(path, config)
        configs.append(config)
    manifest = dict(history=str(history.resolve()), history_sha256=sha(history), cases=cases,
                    configs=configs, workers_default=10, scope="POST only, PRE fixed 0; initial corners only, no BO",
                    stage_order=list(STAGE_ORDER), probe_extra_calls=1, initial_theoretical_calls="2+2k; duplicates reused")
    path = output/"manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Changed experiment manifest")
    write_json(path, manifest)
    return configs


def run_case(config):
    root, start = Path(config["root"]), time.monotonic()
    # Explicit PRE0 / POST declared30, never the previous PRE30/POST30 baseline.
    baseline = run_trial(config, None, retry_runtime_errors=True)
    if baseline["runtime_error"]:
        raise RuntimeError(baseline["error"])
    stat = baseline["rollout"]["release_statistics"][config["search_stage"]]
    design = initial_design(stat["peak_directional_deg"], config["stage_mask"], config["step_deg"])
    design.update(config_sha256=config["config_sha256"], stage=config["search_stage"],
                  baseline_stage_samples=stat["samples"], baseline_success=baseline["success"],
                  baseline_reason=baseline["reason"], grid_point_count=math.prod(len(x) for x in design["levels_deg"]))
    write_json(root/"initial_design.json", design)
    points = []
    for caps in design["initial_caps_deg"]:
        row = run_trial(config, caps, retry_runtime_errors=True)
        if row["runtime_error"]:
            raise RuntimeError(row["error"])
        if any(row["pre_caps_deg"]):
            raise AssertionError("POST-only experiment released PRE")
        points.append({k:row[k] for k in ("point_key", "pre_caps_deg", "post_caps_deg", "success",
                                        "task_success", "reason", "velocity_rad_s", "trajectory_complete")})
    best = min((p for p in points if p["success"]), key=lambda p:(p["velocity_rad_s"], p["point_key"]), default=None)
    result = dict(case=config["case_id"], **design, initial_success_count=sum(p["success"] for p in points),
                  failure_reasons=dict(Counter(p["reason"] for p in points if not p["success"])),
                  simulations=1+len(points), zero_success=points[0]["success"],
                  zero_reason=points[0]["reason"], maximum_success=points[-1 if len(points)==1 else 1]["success"],
                  best_initial_point=best, points=points, elapsed_seconds=time.monotonic()-start,
                  conclusion="found_feasible_initial" if best else "no_feasible_initial; not an exhaustiveness claim")
    write_json(root/"summary.json", result)
    return result


def summarize(output, results, total):
    ordered = sorted(results, key=lambda r:r["case"])
    payload = dict(complete=len(results)==total, completed_cases=len(results), total_cases=total,
                   found_feasible=sum(r["best_initial_point"] is not None for r in results),
                   zero_success=sum(r["zero_success"] for r in results),
                   simulations=sum(r["simulations"] for r in results), results=ordered)
    configs = read(output/"manifest.json")["configs"]
    mode = configs[0].get("execution_mode", "simulation") if configs else "simulation"
    payload["execution_mode"] = mode
    write_json(output/"summary.json", payload)
    lines = ["# POST先行：PRE固定0，向上5°上限与角点初始化", "",
             f"完成{len(results)}/{total}例；仅初始点，不做联合全枚举或后续BO。找到合格初始盒{payload['found_feasible']}例，"
             f"全零合格{payload['zero_success']}例，包含30°试跑共{payload['simulations']}次。",
             "", "每例先PRE0/POST30，再PRE0/POST0，再全上限及逐维角点。上限来自POST最大累计释放峰值向上取整5°，最终不超过30°。",
             "仅实际接触使执行失败；完整轨迹最终还需5mm净空才作为合格标注。求解拒绝直接失败。失败点没有合格速度。",
             "k按六个正反释放方向计。初始点理论2+2k，重复点去重，30°试跑另计一次。其他5维不全开30°，而使用实测向上取整的上限。",
             "", "| 实例 | k | POST上限° | 合格/初始点 | 全零 | 最好初始速度rad/s |", "|---|---:|---|---:|---|---:|"]
    for r in ordered:
        best = r["best_initial_point"]
        velocity = f"{best['velocity_rad_s']:.9f}" if best else "—"
        lines.append(f"| {r['case']} | {r['effective_dimensions']} | {r['aligned_maximum_deg']} | "
                     f"{r['initial_success_count']}/{r['unique_initial_count']} | {r['zero_success']} | {velocity} |")
    lines += ["", "未找到合格初始点不表示整个5°网格无解。0容差在声明容差模式下显式执行，完整PRE/POST上限逐点保存。",
              "若30°试跑未到POST，samples=0也会记录，不将截至提前失败的峰值解释为完整POST释放范围。",
              "", "每例base_config.json、initial_design.json、trials/*.json、summary.json保留配置、原始轨迹摘要、失败原因和查询顺序；可原目录重跑恢复。"]
    if mode == "kinematic":
        lines += ["", "本轮为纯运动学：physics_steps=0；净空在每个10Hz求解后的关节位置FK几何上查询。",
                  "成功仅指完整求解、机械臂自碰撞/桌面接触检查通过且净空≥5mm，不代表真实物体抓取/放置成功。",
                  "速度定义为相邻10Hz求解关节位置差的L2范数均值除以0.1s；不混用物理执行速度。"]
    (output/"report_zh.md").write_text("\n".join(lines)+"\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--step-deg", type=float, default=5)
    parser.add_argument("--limit-cases", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--execution-mode", choices=("simulation", "kinematic"), default="simulation")
    args = parser.parse_args()
    if args.workers <= 0 or not math.isfinite(args.step_deg) or args.step_deg <= 0 or not math.isclose(30/args.step_deg, round(30/args.step_deg)) or (args.limit_cases is not None and args.limit_cases <= 0):
        parser.error("Positive workers, step and optional case limit required")
    os.environ.update(_THREAD_ENV)
    configs = initialize(args.output, args.history, args.step_deg, args.limit_cases, args.execution_mode)
    if args.prepare_only:
        return
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, config) for config in configs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            payload = summarize(args.output, results, len(configs))
            print(json.dumps({k:payload[k] for k in ("completed_cases", "total_cases", "found_feasible", "simulations")}), flush=True)
    write_json(args.output/"completion.json", {k:payload[k] for k in ("complete", "total_cases", "simulations")})


if __name__ == "__main__":
    main()
