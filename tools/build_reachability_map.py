"""Build a fixed-Home tabletop reachability map in the empty scene."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tasktol.reachability.builder import build_table_reachability_map
from tasktol.reachability.metric import BadnessSettings
from tasktol.simulation.robots import ROBOT_CHOICES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="panda", choices=ROBOT_CHOICES)
    parser.add_argument("--output-dir", type=Path, default=Path("assets/reachability"))
    parser.add_argument("--coarse-spacing", type=float, default=0.05)
    parser.add_argument("--transition-spacing", type=float, default=0.025)
    parser.add_argument("--minimum-spacing", type=float, default=0.01)
    parser.add_argument("--danger-badness", type=float, default=1.0)
    parser.add_argument("--variation-threshold", type=float, default=0.75)
    parser.add_argument("--restarts", type=int, default=9)
    parser.add_argument("--max-iterations", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = replace(
        BadnessSettings(),
        restart_count=args.restarts,
        maximum_iterations=args.max_iterations,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    last_report = [0.0]

    def progress(count: int, _total: int | None) -> None:
        now = time.perf_counter()
        if now - last_report[0] >= 1.0:
            print(
                f"\r{args.robot}: evaluated {count} unique targets",
                end="", file=sys.stderr, flush=True,
            )
            last_report[0] = now

    reachability_map = build_table_reachability_map(
        robot_uid=args.robot,
        coarse_spacing_m=args.coarse_spacing,
        transition_spacing_m=args.transition_spacing,
        minimum_spacing_m=args.minimum_spacing,
        danger_badness=args.danger_badness,
        variation_threshold=args.variation_threshold,
        settings=settings,
        progress=progress,
    )
    destination = args.output_dir / f"{args.robot}_table_home_v1.npz"
    reachability_map.save(destination)
    reachable_count = int(reachability_map.reachable.sum())
    elapsed = time.perf_counter() - started
    print(
        f"\r{args.robot}: saved {reachability_map.count} targets to {destination} "
        f"({reachable_count} reachable, {elapsed:.1f}s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
