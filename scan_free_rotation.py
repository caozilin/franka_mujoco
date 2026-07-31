"""CLI for three-robot position-only RangedIK orientation-release scans."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.analysis.free_rotation_scan import (
    FreeRotationScanConfig,
    run_free_rotation_scan,
)
from tasktol.simulation.robots import ROBOT_CHOICES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan tabletop and relative-extreme XYZ targets while RangedIK "
            "leaves Rx/Ry/Rz completely unconstrained."
        ),
    )
    parser.add_argument(
        "--robots", nargs="+", choices=ROBOT_CHOICES, default=list(ROBOT_CHOICES),
        help="robot models to scan (default: panda xarm7 ur5e)",
    )
    parser.add_argument("--scene", default="Blocks")
    parser.add_argument("--paths", type=int, default=6, help="continuous paths per robot")
    parser.add_argument("--points", type=int, default=12, help="random interior points per path")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--step-cm", type=float, default=2.5)
    parser.add_argument("--position-tolerance-mm", type=float, default=15.0)
    parser.add_argument("--max-iterations", type=int, default=24)
    parser.add_argument(
        "--output", type=Path,
        default=Path("analysis_results/free_rotation"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_free_rotation_scan(FreeRotationScanConfig(
        robot_uids=tuple(args.robots),
        scene=args.scene,
        paths_per_robot=args.paths,
        interior_points_per_path=args.points,
        seed=args.seed,
        cartesian_step_m=args.step_cm / 100.0,
        position_tolerance_m=args.position_tolerance_mm / 1000.0,
        max_iterations=args.max_iterations,
        output_dir=args.output,
    ))
    print(f"Result: {result}")


if __name__ == "__main__":
    main()
