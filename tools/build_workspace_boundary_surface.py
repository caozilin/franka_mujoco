#!/usr/bin/env python3
"""Build the 2 mm fixed-pose IK workspace-boundary surface for one robot."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tasktol.reachability.boundary_builder import (
    build_workspace_boundary_surface,
    extend_workspace_boundary_surface_for_table_randomization,
)
from tasktol.reachability.boundary_surface import (
    BOUNDARY_GRID_SPACING_M,
    WorkspaceBoundarySurface,
)
from tasktol.reachability.metric import BadnessSettings
from tasktol.simulation.robots import ROBOT_CHOICES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, choices=ROBOT_CHOICES)
    parser.add_argument("--output-dir", type=Path, default=Path("assets/reachability"))
    parser.add_argument("--spacing", type=float, default=BOUNDARY_GRID_SPACING_M)
    parser.add_argument("--z-min", type=float)
    parser.add_argument("--z-max", type=float)
    parser.add_argument(
        "--extend-existing-for-table-randomization",
        action="store_true",
        help="preserve the existing asset and compute only missing +/-Z table-randomization slices",
    )
    parser.add_argument(
        "--table-z-padding",
        type=float,
        default=0.03,
        help="vertical table-randomization range added below/above nominal grasp heights",
    )
    parser.add_argument("--max-iterations", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.extend_existing_for_table_randomization and (
        args.z_min is not None or args.z_max is not None
    ):
        raise ValueError("Incremental extension cannot be combined with --z-min/--z-max")
    started = time.perf_counter()

    def progress(completed: int, total: int, evaluations: int) -> None:
        elapsed = time.perf_counter() - started
        print(
            f"\r{args.robot}: Z {completed}/{total}, IK {evaluations}, {elapsed:.1f}s",
            end="", file=sys.stderr, flush=True,
        )

    destination = args.output_dir / f"{args.robot}_workspace_boundary_v2.npz"
    settings = replace(
        BadnessSettings(), maximum_iterations=args.max_iterations,
    )
    if args.extend_existing_for_table_randomization:
        if not destination.exists():
            raise FileNotFoundError(
                f"Cannot incrementally extend missing surface: {destination}",
            )
        surface = extend_workspace_boundary_surface_for_table_randomization(
            WorkspaceBoundarySurface.load(destination),
            padding_m=args.table_z_padding,
            settings=settings,
            progress=progress,
        )
    else:
        surface = build_workspace_boundary_surface(
            robot_uid=args.robot,
            spacing_m=args.spacing,
            z_min_m=args.z_min,
            z_max_m=args.z_max,
            settings=settings,
            progress=progress,
        )
    surface.save(destination)
    elapsed = time.perf_counter() - started
    print(
        f"\r{args.robot}: saved {surface.x_boundary_m.shape} to {destination} "
        f"({surface.metadata['ik_evaluations']} IK probes, {elapsed:.1f}s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
