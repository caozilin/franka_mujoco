#!/usr/bin/env python3
"""Prepare VLA and nominal-action data for matched wrist frames."""

from __future__ import annotations

import argparse
from pathlib import Path

from tasktol.benchmark.wrist_match_analysis import (
    DEFAULT_ANALYSIS_NAME,
    DEFAULT_MATCHING_NAME,
    discover_seed_directories,
    write_wrist_match_action_analysis,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--matching-name", default=DEFAULT_MATCHING_NAME,
    )
    parser.add_argument(
        "--output-name", default=DEFAULT_ANALYSIS_NAME,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    directories = tuple(dict.fromkeys(
        directory
        for root in args.roots
        for directory in discover_seed_directories(root, args.matching_name)
    ))
    if not directories:
        raise FileNotFoundError("no wrist_frame_matches.json files found")
    for directory in directories:
        output = write_wrist_match_action_analysis(
            directory, args.output_name, args.matching_name,
        )
        print(output)


if __name__ == "__main__":
    main()
