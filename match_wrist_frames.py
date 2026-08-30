"""Match wrist frames between tolerance and no-tolerance trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.wrist_frame_matching import (
    WristFrameMatchingConfig,
    run_wrist_frame_matching,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots", nargs="+", type=Path,
        help="paired benchmark root(s), or individual task/seed directory",
    )
    parser.add_argument(
        "--window", type=int, default=10,
        help="search this many frames before and after the query frame",
    )
    parser.add_argument("--comparison-width", type=int, default=96)
    parser.add_argument("--comparison-height", type=int, default=72)
    parser.add_argument(
        "--query", choices=("with_tolerance", "no_tolerance"),
        default="with_tolerance",
        help="condition whose frames are enumerated as the A/master timeline",
    )
    parser.add_argument("--output-name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_name = args.output_name or (
        "wrist_frame_matches.json"
        if args.query == "with_tolerance"
        else "wrist_frame_matches_no_tolerance_query.json"
    )
    outputs = run_wrist_frame_matching(
        tuple(args.roots),
        config=WristFrameMatchingConfig(
            search_radius=args.window,
            comparison_width=args.comparison_width,
            comparison_height=args.comparison_height,
            query_condition=args.query,
        ),
        output_name=output_name,
    )
    summaries = [path for path in outputs if path.name.endswith("_summary.json")]
    print(f"Wrist-frame matching complete: {len(outputs) - len(summaries)} pairs")
    for path in summaries:
        print(path)


if __name__ == "__main__":
    main()
