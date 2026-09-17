"""Run reproducible A/C conditioning smoke trials on geometry tasks.

This intentionally calls the same counterfactual simulation backend used by
the UI and offline evaluation rather than maintaining a benchmark-only loop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.data.task_sets import resolve_training_task
from tasktol.tolerance.annotations import static_stage_rotation_masks


DEFAULT_TASKS = (
    "geometry_plate_ball",
    "geometry_plate_box_lying",
    "cylinder_to_narrow_box",
)
PROFILES = (
    "ranged",
    "delta_q_squared_only",
    "delta_q_squared_sigma_min_legacy",
    "delta_q_squared_conditioning_safeguard",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--robot", default="panda")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--maximum-frames", type=int, default=1500)
    parser.add_argument(
        "--controller-mode",
        choices=("sqp_specific", "sqp_release"),
        default="sqp_specific",
    )
    parser.add_argument("--annotation", type=Path)
    parser.add_argument(
        "--use-task-tolerance",
        action="store_true",
        help=(
            "Use the registered task Pre/Post rotation masks with the UI's "
            "default 30 degree ranged limits."
        ),
    )
    parser.add_argument("--sqp-max-time", type=float, default=0.0)
    parser.add_argument("--sqp-trust-region", type=float, default=1.0)
    parser.add_argument(
        "--sqp-hessian-mode",
        choices=("profile", "bfgs", "fixed"),
        default="profile",
    )
    parser.add_argument("--sqp-fixed-hessian-scale", type=float, default=2.0)
    parser.add_argument("--sqp-secondary-weight", type=float, default=0.1)
    parser.add_argument(
        "--diagnose-conditioning-gradient", action="store_true",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis_results/conditioning_geometry_smoke.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    records: list[dict[str, object]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    release: dict[str, object] = {}
    if args.annotation is not None:
        annotation = json.loads(args.annotation.read_text(encoding="utf-8"))
        masks = annotation["stage_rotation_masks"]
        if isinstance(masks, dict):
            masks = [masks["pregrasp"], masks["postgrasp"]]
        release = {
            "sqp_stage_rotation_masks": tuple(tuple(row) for row in masks),
            "sqp_stage_negative_limits_deg": tuple(
                tuple(row)
                for row in annotation["sqp_stage_negative_limits_deg"]
            ),
            "sqp_stage_positive_limits_deg": tuple(
                tuple(row)
                for row in annotation["sqp_stage_positive_limits_deg"]
            ),
        }

    for task_id in args.tasks:
        scene, task = resolve_training_task(task_id, task_id)
        task_release = dict(release)
        if args.use_task_tolerance:
            masks = static_stage_rotation_masks(
                scene.runtime_scene,
                task.runtime_task,
            )
            if masks is None:
                raise ValueError(
                    f"No registered static rotation masks for {task_id!r}"
                )
            limits = tuple(
                tuple(30.0 if bool(axis) else 0.0 for axis in row)
                for row in masks
            )
            task_release = {
                "sqp_stage_rotation_masks": tuple(tuple(row) for row in masks),
                "sqp_stage_negative_limits_deg": limits,
                "sqp_stage_positive_limits_deg": limits,
            }
        for profile in args.profiles:
            spec = CounterfactualTrialSpec(
                scene=scene.runtime_scene,
                task=task.runtime_task,
                robot_uid=args.robot,
                seed=args.seed,
                angle_deg=0,
                maximum_frames=args.maximum_frames,
                controller_mode=args.controller_mode,
                sqp_loss_profile=profile,
                sqp_loss_weights=(1.0, 0.0, args.sqp_secondary_weight),
                sqp_conditioning_eta_low=0.05,
                sqp_conditioning_eta_high=0.10,
                sqp_max_time_s=args.sqp_max_time,
                sqp_trust_region=args.sqp_trust_region,
                sqp_hessian_mode=args.sqp_hessian_mode,
                sqp_fixed_hessian_scale=args.sqp_fixed_hessian_scale,
                sqp_diagnose_conditioning_gradient=(
                    args.diagnose_conditioning_gradient
                ),
                **task_release,
            )
            started = perf_counter()
            result = run_counterfactual_trial(spec)
            elapsed_s = perf_counter() - started
            payload = result.as_dict()
            payload["training_scene_id"] = scene.scene_id
            payload["training_task_id"] = task.task_id
            payload["elapsed_s"] = elapsed_s
            records.append(payload)
            args.output.write_text(
                json.dumps(records, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            conditioning = result.evaluation.get("sqp_conditioning", {})
            solver = result.evaluation.get("sqp_solver", {})
            print(
                json.dumps(
                    {
                        "task": task_id,
                        "profile": profile,
                        "success": result.success,
                        "task_success": result.task_success,
                        "termination": result.termination_reason,
                        "executed_frames": result.evaluation.get(
                            "executed_frames"
                        ),
                        "min_eta": conditioning.get(
                            "minimum_inverse_condition_index"
                        ),
                        "mean_eta": conditioning.get(
                            "mean_inverse_condition_index"
                        ),
                        "active_fraction": conditioning.get(
                            "active_fraction"
                        ),
                        "rejected_cycles": solver.get("rejected_cycles"),
                        "status_counts": solver.get("status_counts"),
                        "max_elapsed_ms": solver.get("maximum_elapsed_ms"),
                        "elapsed_s": round(elapsed_s, 3),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
