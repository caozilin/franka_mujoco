"""Command-line entry point for reproducible offscreen demonstration batches."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.data import CollectionConfig, collect_batch
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="Blocks")
    parser.add_argument("--task", default=BLOCK_TO_PLATE_TASK)
    parser.add_argument("--batch-size", "--bs", type=int, default=5)
    parser.add_argument(
        "--output", type=Path,
        default=Path("datasets/blocks_blue_block_to_plate"),
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument(
        "--max-attempts", type=int, default=None,
        help=(
            "maximum total attempts; default reserves 30%% retries "
            "(at least 10) beyond --bs"
        ),
    )
    parser.add_argument(
        "--mode", choices=("overwrite", "append"), default="overwrite",
        help="overwrite replaces episodes but preserves instructions.json; append adds episodes",
    )
    parser.add_argument(
        "--workers", type=int, default=10,
        help="parallel episode processes (Windows spawn; benchmarked default: 10)",
    )
    environment = parser.add_mutually_exclusive_group()
    environment.add_argument(
        "--environment-randomization",
        dest="environment_randomization_probability",
        action="store_const", const=1.0,
        help="apply table/camera/lighting randomization to every randomized episode",
    )
    environment.add_argument(
        "--no-environment-randomization",
        dest="environment_randomization_probability",
        action="store_const", const=0.0,
        help="keep table/camera/lighting nominal in every episode",
    )
    environment.add_argument(
        "--environment-randomization-probability",
        dest="environment_randomization_probability",
        type=float,
        help="per-episode probability in [0, 1] for table/camera/lighting randomization",
    )
    parser.set_defaults(environment_randomization_probability=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = collect_batch(CollectionConfig(
        scene=args.scene,
        task=args.task,
        batch_size=args.batch_size,
        output_dir=args.output,
        width=args.width,
        height=args.height,
        maximum_frames=args.max_frames,
        maximum_attempts=args.max_attempts,
        mode=args.mode,
        workers=args.workers,
        environment_randomization_probability=(
            args.environment_randomization_probability
        ),
    ))
    print(f"Dataset complete: {manifest}")


if __name__ == "__main__":
    main()
