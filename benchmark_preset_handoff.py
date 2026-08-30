#!/usr/bin/env python3
"""Run preset BlockSQP until pre-grasp handoff, then closed-loop OpenPI."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.preset_handoff_runner import (
    PresetHandoffBenchmarkConfig,
    run_preset_handoff_benchmark,
)
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tolerance.state import (
    ORIENTATION_REFERENCE_BASELINE,
    ORIENTATION_REFERENCE_SHADOW,
)


ORIENTATION_REFERENCE_MODES = {
    "shadow": ORIENTATION_REFERENCE_SHADOW,
    "baseline": ORIENTATION_REFERENCE_BASELINE,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", help="task_id, task name, or dataset task-directory name",
    )
    parser.add_argument("count", type=int, help="number of complete episodes")
    parser.add_argument(
        "--handoff-before-grasp", type=int, default=10,
        help="switch to VLA this many frames before preset gripper closure",
    )
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/v1"))
    parser.add_argument("--output-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument(
        "--orientation-reference",
        choices=tuple(ORIENTATION_REFERENCE_MODES),
        default="shadow",
    )
    parser.add_argument("--run-name", default="preset_handoff")
    parser.add_argument("--model-name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_preset_handoff_benchmark(PresetHandoffBenchmarkConfig(
        task=args.task,
        count=args.count,
        handoff_before_grasp=args.handoff_before_grasp,
        robot_uid=args.robot,
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        seed=args.seed,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        maximum_steps=args.max_steps,
        replan_steps=args.replan_steps,
        orientation_reference_mode=(
            ORIENTATION_REFERENCE_MODES[args.orientation_reference]
        ),
        run_name=args.run_name,
        model_name=args.model_name,
    ))
    print(f"Preset-handoff benchmark complete: {result}")


if __name__ == "__main__":
    main()
