"""Render paired success/failure examples for single and joint tolerances."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile

from tasktol.counterfactual.replay_cases import (
    CounterfactualReplayCase,
    select_replay_cases,
)
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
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
    parser.add_argument(
        "--all-joint-failures",
        action="store_true",
        help="render every failed rollout from the final combined validation",
    )
    parser.add_argument(
        "--single-axis-failure-panel",
        action="append",
        default=[],
        help=(
            "render every failed rollout from this exact single-axis panel; "
            "repeat the option to select multiple panels"
        ),
    )
    parser.add_argument(
        "--representative-failures",
        type=int,
        default=None,
        help=(
            "with --all-joint-failures, render at most this many cases while "
            "balancing failure reasons and fixed stages"
        ),
    )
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
    if args.single_axis_failure_panel:
        requested = set(args.single_axis_failure_panel)
        available = {
            str(panel.get("label", ""))
            for panel in annotation.get("evaluation_log", [])
            if str(panel.get("label", "")).startswith("single ")
        }
        missing = sorted(requested - available)
        if missing:
            raise ValueError(
                "Unknown single-axis failure panel(s): " + ", ".join(missing)
            )
        cases = []
        for panel in annotation.get("evaluation_log", []):
            label = str(panel.get("label", ""))
            if label not in requested:
                continue
            for detail in panel.get("trials_detail", []):
                if detail.get("executable") or "spec" not in detail:
                    continue
                reasons = detail.get("hard_failure_reasons", [])
                reason = (
                    str(reasons[0])
                    if reasons
                    else str(detail.get("termination_reason", "task_failure"))
                )
                cases.append(CounterfactualReplayCase(
                    category="single_axis_failure",
                    label=(label + "_" + reason).replace(" ", "_"),
                    expected_success=False,
                    spec=CounterfactualTrialSpec(**detail["spec"]),
                    source="single_axis_search_panel",
                ))
        unavailable = []
    elif args.all_joint_failures:
        final_panels = [
            panel
            for panel in annotation.get("evaluation_log", [])
            if (
                panel.get("label") == "full-task sqp-directed combined maxima"
                or panel.get("label") == "full-task bilateral SQP release"
                or panel.get("label") == "held-out SQP bilateral release"
                or str(panel.get("label", "")).startswith("hybrid corner=")
            )
        ]
        if not final_panels:
            raise ValueError("Annotation has no final combined validation panel")
        cases = []
        for panel in final_panels:
            for detail in panel.get("trials_detail", []):
                if detail.get("executable"):
                    continue
                seed = int(detail["seed"])
                reasons = detail.get("hard_failure_reasons", [])
                reason = (
                    str(reasons[0])
                    if reasons
                    else (
                        "target_not_reached"
                        if not detail.get("target_reached")
                        else "soft_loss"
                    )
                )
                if "spec" in detail:
                    spec = CounterfactualTrialSpec(**detail["spec"])
                else:
                    joint_logs = annotation.get("joint_validation_log", [])
                    vectors_by_seed = (
                        joint_logs[0].get("stage_vectors_deg_by_seed", {})
                        if joint_logs else {}
                    )
                    vectors = vectors_by_seed[str(seed)]
                    spec = CounterfactualTrialSpec(
                        scene=args.scene,
                        task=args.task,
                        robot_uid=args.robot,
                        seed=seed,
                        stage="joint",
                        axis="vector",
                        direction=1,
                        angle_deg=0,
                        pregrasp_rotation_vector_deg=tuple(vectors["pregrasp"]),
                        postgrasp_rotation_vector_deg=tuple(vectors["postgrasp"]),
                    )
                cases.append(CounterfactualReplayCase(
                    category="joint_failure",
                    label=reason.replace(":", "_"),
                    expected_success=False,
                    spec=spec,
                    source="final_combined_validation_failure",
                ))
        if args.representative_failures is not None:
            if args.representative_failures <= 0:
                raise ValueError("--representative-failures must be positive")

            def fixed_stage(case: CounterfactualReplayCase) -> str:
                return (
                    "postgrasp"
                    if any(case.spec.postgrasp_rotation_vector_deg)
                    else "pregrasp"
                )

            priority = (
                "robot_receptacle_collision",
                "robot_table_collision",
                "joint_limit_reached",
                "soft_loss",
                "target_not_reached",
                "robot_distractor_collision",
            )
            selected: list[CounterfactualReplayCase] = []
            for reason in priority:
                for stage in ("pregrasp", "postgrasp"):
                    match = next((
                        case for case in cases
                        if case.label == reason
                        and fixed_stage(case) == stage
                        and case not in selected
                    ), None)
                    if match is not None:
                        selected.append(match)
                        if len(selected) >= args.representative_failures:
                            break
                if len(selected) >= args.representative_failures:
                    break
            if len(selected) < args.representative_failures:
                selected.extend(
                    case for case in cases
                    if case not in selected
                )
            cases = selected[:args.representative_failures]
        unavailable = []
    else:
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
