"""Render paired success/failure examples for single and joint tolerances."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile

from tasktol.counterfactual.replay_cases import select_replay_cases
from tasktol.counterfactual.runner import (
    run_counterfactual_trial,
)
from tasktol.counterfactual.video import VIDEO_VIEWS
from tasktol.simulation.robots import ROBOT_CHOICES
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK


TASK_DIRECTORY = "blocks_blue_block_to_plate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="Blocks")
    parser.add_argument("--task", default=BLOCK_TO_PLATE_TASK)
    parser.add_argument("--robot", choices=ROBOT_CHOICES, default="panda")
    parser.add_argument(
        "--annotation",
        type=Path,
        default=None,
        help="tolerance_annotation.json; defaults to the robot task directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="video directory; defaults beside the annotation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "prefer this cached seed when selecting examples; falls back to "
            "another seed when needed to obtain both outcomes"
        ),
    )
    parser.add_argument(
        "--view",
        choices=VIDEO_VIEWS,
        default="combined",
        help="combined writes main and wrist RGB side by side in each MP4",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--target-error-deg", type=float, default=3.0)
    return parser.parse_args()


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        temporary = Path(stream.name)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    task_root = Path("datasets") / args.robot / TASK_DIRECTORY
    annotation_path = (
        args.annotation
        if args.annotation is not None
        else task_root / "tolerance_annotation.json"
    )
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    if annotation.get("scene") != args.scene:
        raise ValueError(
            f"Annotation scene is {annotation.get('scene')!r}, not {args.scene!r}"
        )
    if annotation.get("task") != args.task:
        raise ValueError(
            f"Annotation task is {annotation.get('task')!r}, not {args.task!r}"
        )
    if annotation.get("robot_uid") != args.robot:
        raise ValueError(
            f"Annotation robot is {annotation.get('robot_uid')!r}, not {args.robot!r}"
        )
    case_seeds = annotation.get("search", {}).get("case_seeds", [])
    preferred_seed = (
        int(args.seed)
        if args.seed is not None
        else (int(case_seeds[0]) if case_seeds else None)
    )
    output = (
        args.output
        if args.output is not None
        else annotation_path.parent / "counterfactual_boundary_videos"
    )
    output.mkdir(parents=True, exist_ok=True)
    trials_path = annotation_path.parent / annotation.get(
        "raw_trials_file", "counterfactual_trials.jsonl",
    )
    cases, unavailable = select_replay_cases(
        annotation,
        trials_path,
        preferred_seed=preferred_seed,
    )
    videos: list[dict[str, object]] = []
    total = len(cases)
    for index, case in enumerate(cases, start=1):
        outcome = "success" if case.expected_success else "failure"
        spec = replace(
            case.spec,
            maximum_frames=args.max_frames,
            target_rotation_tolerance_deg=args.target_error_deg,
        )
        filename = (
            f"{index:02d}_{case.category}_{outcome}_"
            f"{case.label}_seed_{spec.seed}.mp4"
        )
        video_path = output / filename
        print(
            f"[{index:02d}/{total}] {case.category} {outcome} "
            f"{case.label} seed={spec.seed} -> {video_path.name}",
            flush=True,
        )
        result = run_counterfactual_trial(
            spec,
            video_path=video_path,
            video_width=args.width,
            video_height=args.height,
            video_view=args.view,
        )
        videos.append({
            "index": index,
            "path": filename,
            "category": case.category,
            "label": case.label,
            "expected_outcome": outcome,
            "source": case.source,
            "spec": asdict(spec),
            "seed": spec.seed,
            "view": args.view,
            "success": result.success,
            "matches_expected_outcome": (
                result.success == case.expected_success
            ),
            "termination_reason": result.termination_reason,
            "target_reached": result.target_reached,
            "target_rotation_error_deg": result.target_rotation_error_deg,
            "postgrasp_error_bias_rad": list(
                result.postgrasp_error_bias_rad,
            ),
            "evaluation": result.evaluation,
        })
        _atomic_json(output / "manifest.json", {
            "schema_version": "2.0",
            "annotation": str(annotation_path),
            "scene": args.scene,
            "task": args.task,
            "robot_uid": args.robot,
            "preferred_seed": preferred_seed,
            "view": args.view,
            "per_view_resolution": [args.width, args.height],
            "video_count": len(videos),
            "videos": videos,
            "unavailable_cases": unavailable,
        })
    if not cases:
        _atomic_json(output / "manifest.json", {
            "schema_version": "2.0",
            "annotation": str(annotation_path),
            "scene": args.scene,
            "task": args.task,
            "robot_uid": args.robot,
            "preferred_seed": preferred_seed,
            "view": args.view,
            "per_view_resolution": [args.width, args.height],
            "video_count": 0,
            "videos": [],
            "unavailable_cases": unavailable,
        })
    print(
        f"Rendered {len(videos)} videos; "
        f"{len(unavailable)} unavailable examples: {output}",
    )


if __name__ == "__main__":
    main()
