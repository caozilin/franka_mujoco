"""Compare the shared single-step and H=10 preset controller on one seeded task."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from benchmark_geometry_metric_diagnostics import _run_condition
from tasktol.data.task_sets import training_tasks
from tasktol.control.ipopt import IpoptSettings
from tasktol.tolerance.frame import (
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
)


def write_report(output: Path, results: dict, metadata: dict | None = None) -> None:
    """Display the project's four standard metrics before execution diagnostics."""
    labels = {"single": "单步", "block_h10": "H=10 Block",
              "block_h10_warm": "H=10 有热启动", "block_h10_cold": "H=10 无热启动"}
    columns = tuple(results)
    table_header = "| 指标 | " + " | ".join(labels[name] for name in columns) + " |\n"
    separator = "|---|" + "---:|" * len(columns) + "\n"
    frame_mode = (metadata or {}).get("tolerance_frame_mode", TOLERANCE_FRAME_MODE_REALTIME_NOMINAL)
    frame_label = "阶段目标坐标系" if frame_mode == TOLERANCE_FRAME_MODE_STAGE_ENDPOINT else "实时名义坐标系"
    report = f"# {frame_label} Block 对比\n\n"
    if metadata:
        report += f"任务：{metadata['task']}；seed {metadata['seed']}；{frame_label}；pre Rx 两侧为 0。\n\n"
        budget = metadata['solver_budget']
        report += f"每次求解预算：{budget['max_iterations']} 次迭代、{budget['max_cpu_time_s'] * 1000:g} ms CPU 时间。Block 一次优化后执行全部 H 帧。\n\n"
    report += "## 四个标准指标\n\n"
    report += "口径：完整 10 Hz 优化命令轨迹。mY 为平均 Yoshikawa 可操作度；σmin 为完整 Jacobian 最小奇异值的全轨迹最小值。\n\n"
    report += table_header + separator
    for key, label in (("velocity_rad_s", "速度（rad/s）"), ("acceleration_rad_s2", "加速度（rad/s²）"),
                       ("mY", "mY"), ("sigma_min", "σmin（全轨迹最小值）")):
        values = [results[name]["standard_metrics"][key] for name in columns]
        report += "| " + label + " | " + " | ".join("缺失" if value is None else f"{value:.6f}" for value in values) + " |\n"
    if any(not results[name]["task_success"] for name in columns):
        report += "\n未完成条件的指标仅覆盖终止前的部分轨迹，不能与完整单步轨迹直接比较。\n"
    report += "\n## 执行信息\n\n" + table_header + separator
    for label, values in (
        ("成功", ["是" if results[n]["task_success"] else "否" for n in columns]),
        ("拒绝帧数", [str(results[n]["optimizer_rejected_frames"]) for n in columns]),
        ("平均每次求解耗时 ms", [f"{results[n]['optimizer_elapsed_ms']['mean']:.2f}" for n in columns]),
    ):
        report += "| " + label + " | " + " | ".join(values) + " |\n"
    if all("optimizer_calls" in results[name] for name in columns):
        for key, label in (("frames", "执行帧数"), ("optimizer_calls", "优化调用次数"),
                           ("block_cached_execution_frames", "直接执行已求解目标的帧数")):
            report += "| " + label + " | " + " | ".join(str(results[name][key]) for name in columns) + " |\n"
    report += "\n## 视频\n\n"
    for name in columns:
        if (output / name / "main_rgb.mp4").exists():
            report += f"- [{labels[name]}]({(output / name / 'main_rgb.mp4').resolve()})\n"
    (output / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--task', default='geometry_region_cylinder_lying')
    parser.add_argument('--output', type=Path, default=Path('analysis_results/realtime_block_h10_seed11_pre_rx0'))
    parser.add_argument('--record-media', action='store_true')
    parser.add_argument('--compare-warm-start', action='store_true', help='Compare single step, H=10 with previous-block extrapolation, and H=10 without it.')
    parser.add_argument("--tolerance-frame-mode", choices=(TOLERANCE_FRAME_MODE_REALTIME_NOMINAL, TOLERANCE_FRAME_MODE_STAGE_ENDPOINT), default=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL)
    parser.add_argument("--ipopt-max-iterations", type=int, default=20)
    parser.add_argument("--ipopt-max-time", type=float, default=0.095)
    args = parser.parse_args()
    os.environ.setdefault('MUJOCO_GL', 'egl')
    scene, task = next((scene, task) for scene, task in training_tasks() if task.task_id == args.task)
    results = {}
    conditions = (('single', 1, True), ('block_h10', 10, True))
    if args.compare_warm_start:
        conditions = (('single', 1, True), ('block_h10_warm', 10, True), ('block_h10_cold', 10, False))
    if args.output.exists():
        parser.error(f'Output already exists; choose a new --output directory: {args.output}')
    for name, horizon, warm_start in conditions:
        print(f'Running {name}: {task.task_id}, seed={args.seed}', flush=True)
        result = _run_condition(
            scene.scene_id, scene.runtime_scene, task.task_id, task.runtime_task,
            task.instructions[0], args.seed, 'dataset_tolerance_pre_rx0', args.output / name,
            objective_profile='delta_q_conditioning', objective_sigma_min_weight=0.0,
            objective_ema_release_loss_weight=0.1, tolerance_frame_mode=args.tolerance_frame_mode,
            ipopt_settings=IpoptSettings(max_iterations=args.ipopt_max_iterations, max_cpu_time_s=args.ipopt_max_time),
            preset_horizon=horizon, block_warm_start=warm_start, zero_pre_rx=True, record_media=args.record_media,
            media_width=640 if args.record_media else 64, media_height=480 if args.record_media else 48,
        )
        results[name] = result
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({key: result[key] for key in ('standard_metrics', 'task_success', 'termination_reason', 'optimizer_rejected_frames', 'optimizer_elapsed_ms', 'optimizer_controller_modes', 'stage_tolerance_bounds_deg', 'block_warm_start_used_frames', 'block_seed_source_counts')}, ensure_ascii=False), flush=True)
    write_report(args.output, results, {
        "task": args.task, "seed": args.seed, "tolerance_frame_mode": args.tolerance_frame_mode,
        "solver_budget": {"max_iterations": args.ipopt_max_iterations, "max_cpu_time_s": args.ipopt_max_time},
    })
    (args.output / 'comparison.json').write_text(json.dumps({
        'task': args.task, 'seed': args.seed, 'tolerance_frame_mode': args.tolerance_frame_mode,
        'zero_pre_rx': True, 'block_execution_mode': 'execute_all_knots',
        'solver_budget': {'max_iterations': args.ipopt_max_iterations, 'max_cpu_time_s': args.ipopt_max_time},
        'conditions': results,
    }, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
