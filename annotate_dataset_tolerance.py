"""Attach deferred six-dimensional tolerance labels to one base episode."""

import argparse
import json
from pathlib import Path

from tasktol.data.tolerance_labels import (
    write_bayesian_tolerance_labels,
    write_tolerance_labels,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--labels", type=Path, help="JSON with trajectory_sha256, subtasks (rad), source")
    inputs.add_argument("--bayesian-observation", type=Path, help="JSON with trajectory_sha256 and selected observation")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    request = json.loads((args.labels or args.bayesian_observation).read_text(encoding="utf-8"))
    options = dict(expected_trajectory_sha256=request["trajectory_sha256"], overwrite=args.overwrite)
    if args.labels:
        path = write_tolerance_labels(args.episode, request["subtasks"], source=request["source"], **options)
    else:
        path = write_bayesian_tolerance_labels(args.episode, request["observation"], **options)
    print(path)


if __name__ == "__main__":
    main()
