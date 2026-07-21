"""Command-line entry point for reproducible offscreen demonstration batches."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_collection import CollectionConfig, collect_batch
from teleop.preset_tasks import BLOCK_TO_PLATE_TASK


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
        "--max-attempts", type=int, default=100,
        help="maximum total attempts used to obtain the requested successful episodes",
    )
    parser.add_argument(
        "--mode", choices=("overwrite", "append"), default="overwrite",
        help="overwrite replaces episodes but preserves instructions.json; append adds episodes",
    )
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
    ))
    print(f"Dataset complete: {manifest}")


if __name__ == "__main__":
    main()
