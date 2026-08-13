"""Replay failed cached counterfactual trials and render representative videos."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
from tasktol.counterfactual.video import VIDEO_VIEWS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument(
        "--reason",
        action="append",
        default=[],
        help="Only include this termination/hard-failure reason; repeat as needed.",
    )
    parser.add_argument("--stage", choices=("pregrasp", "postgrasp"), default=None)
    parser.add_argument("--axis", choices=("x", "y", "z"), default=None)
    parser.add_argument("--direction", type=int, choices=(-1, 1), default=None)
    parser.add_argument(
        "--seed", type=int, action="append", default=[],
        help="Only replay this episode seed; repeat as needed.",
    )
    parser.add_argument(
        "--controller-mode",
        choices=(
            "specific", "ranged_release", "sqp_specific", "sqp_release",
            "hybrid_stage_release",
        ),
        default=None,
        help="Only replay failures produced by this controller mode.",
    )
    parser.add_argument(
        "--angle",
        type=float,
        action="append",
        default=[],
        help="Only include this counterfactual angle in degrees; repeat as needed.",
    )
    parser.add_argument("--view", choices=VIDEO_VIEWS, default="combined")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    return parser.parse_args()


def failure_reason(record: dict[str, object]) -> str:
    reasons = record.get("hard_failure_reasons", [])
    if isinstance(reasons, list) and reasons:
        return str(reasons[0])
    return str(record.get("termination_reason", "task_failure"))


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def select_representative(
    failures: list[dict[str, object]], limit: int
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    seen_reasons: set[str] = set()
    for record in failures:
        reason = failure_reason(record)
        if reason not in seen_reasons:
            selected.append(record)
            seen_reasons.add(reason)
            if len(selected) == limit:
                return selected
    selected_ids = {id(record) for record in selected}
    selected.extend(
        record for record in failures if id(record) not in selected_ids
    )
    return selected[:limit]


def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be positive")
    records = [
        json.loads(line)
        for line in args.trials.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failures = [record for record in records if not bool(record.get("success"))]
    requested_angles = set(args.angle)
    requested_seeds = set(args.seed)
    failures = [
        record for record in failures
        if (
            (
                not requested_seeds
                or int(record["spec"].get("seed")) in requested_seeds
            )
            and (
                args.controller_mode is None
                or record["spec"].get("controller_mode")
                == args.controller_mode
            )
            and (args.stage is None or record["spec"].get("stage") == args.stage)
            and (args.axis is None or record["spec"].get("axis") == args.axis)
            and (
                args.direction is None
                or record["spec"].get("direction") == args.direction
            )
            and (
                not requested_angles
                or float(record["spec"].get("angle_deg", float("nan")))
                in requested_angles
            )
        )
    ]
    if args.reason:
        requested = set(args.reason)
        failures = [
            record for record in failures
            if failure_reason(record) in requested
            or str(record.get("termination_reason")) in requested
        ]
    selected = select_representative(failures, args.limit)
    output = args.output or args.trials.parent / "failure_videos"
    output.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "schema_version": "1.0",
        "source": str(args.trials),
        "view": args.view,
        "videos": [],
    }
    videos = manifest["videos"]
    assert isinstance(videos, list)
    for index, record in enumerate(selected, start=1):
        spec = CounterfactualTrialSpec(**record["spec"])
        reason = failure_reason(record)
        filename = (
            f"{index:02d}_failure_{safe_name(reason)}_seed_{spec.seed}.mp4"
        )
        path = output / filename
        print(
            f"[{index}/{len(selected)}] {reason} seed={spec.seed} -> {filename}",
            flush=True,
        )
        replay = run_counterfactual_trial(
            spec,
            video_path=path,
            video_width=args.width,
            video_height=args.height,
            video_view=args.view,
        )
        videos.append({
            "path": filename,
            "seed": spec.seed,
            "cached_reason": reason,
            "cached_termination_reason": record.get("termination_reason"),
            "cached_evaluation": record.get("evaluation"),
            "spec": asdict(spec),
            "replay_success": replay.success,
            "replay_termination_reason": replay.termination_reason,
            "replay_evaluation": replay.evaluation,
        })
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"Rendered {len(selected)} failure videos: {output}", flush=True)


if __name__ == "__main__":
    main()
