"""Contact inventory and controlled offsets through the canonical task runner.

No physics loop lives here. The only interventions are a constant compile-time
material profile and an explicitly logged offset to preset Cartesian frames.
All commands, stepping, contacts and task evaluation remain in the shared
run_counterfactual_trial/PresetSimulationBackend path.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import traceback
from unittest.mock import patch
from contextlib import ExitStack

import mujoco
import numpy as np

import tasktol.counterfactual.runner as runner
from tasktol.simulation import loader
from tasktol.simulation.contact_materials import (
    CONTACT_MATERIAL_REVISION, MATERIALS, add_contact_material_pairs, material_for_body,
)
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.randomization.objects import body_planar_footprint
from tasktol.tasks.registry import registered_tasks
from tasktol.geometry import axis_angle_matrix


def candidate_model(scene, robot_uid="panda"):
    path, temporary = loader.build_scene_xml(scene, robot_uid)
    try:
        spec = mujoco.MjSpec.from_file(str(path))
        add_contact_material_pairs(spec)
        return spec.compile()
    finally:
        for item in temporary:
            item.unlink(missing_ok=True)


def asset_model(scene, robot_uid="panda"):
    """Immutable asset-only A/B control, even after production promotion."""
    path, temporary = loader.build_scene_xml(scene, robot_uid)
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        for item in temporary:
            item.unlink(missing_ok=True)


def inventory():
    rows = []
    for scene in dict.fromkeys(scene for scene, _ in registered_tasks()):
        model = candidate_model(scene)
        bodies = []
        for body in range(1, model.nbody):
            j = int(model.body_jntadr[body])
            if model.body_jntnum[body] and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                name = model.body(body).name
                bodies.append(dict(body=name, mass_kg=float(model.body_mass[body]),
                                   material=material_for_body(name).name))
        rows.append(dict(scene=scene, tasks=[t for s, t in registered_tasks() if s == scene],
                         bodies=bodies, material_pairs=sum(
                             model.pair(i).name.startswith("tasktol_material__")
                             for i in range(model.npair))))
    return dict(revision=CONTACT_MATERIAL_REVISION, scenes=rows,
                registered_task_count=len(registered_tasks()))


def offset_trial(scene, task, *, seed=-1, profile="candidate", offset_fraction=0.,
                 variant=None, max_frames=800, material_overrides=None, grasp_yaw_deg=0.):
    original_setup = runner._setup_trial
    original_interval = PresetSimulationBackend.run_control_interval
    metadata, samples = {}, []

    def setup(*args, **kwargs):
        model, data, handles, plan, executor, environment = original_setup(*args, **kwargs)
        frames = tuple(plan.frames)
        first_closed = next((i for i, f in enumerate(frames) if f.gripper_closed), None)
        if first_closed is None:
            metadata["no_grasp"] = True
            return model, data, handles, plan, executor, environment
        yaw = axis_angle_matrix(np.array((0., 0., 1.)), np.radians(grasp_yaw_deg))
        frames = tuple(replace(f, rotation=yaw @ f.rotation) for f in frames)
        grasp = frames[first_closed]
        axis = grasp.rotation[:, 1].copy()
        axis[2] = 0.
        norm = np.linalg.norm(axis)
        if norm < .5:
            raise ValueError("Offset test requires a horizontal jaw closing axis")
        axis /= norm
        movable = []
        active = set(environment["active_scene_bodies"])
        for body in range(1, model.nbody):
            j = int(model.body_jntadr[body])
            if (model.body(body).name in active and model.body_jntnum[body]
                    and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE):
                movable.append(body)
        if not movable:
            metadata["fixed_mechanism"] = True
            return model, data, handles, plan, executor, environment
        body = min(movable, key=lambda b: np.linalg.norm(data.xpos[b]-grasp.position))
        footprint = body_planar_footprint(model, data, body)
        projection = np.asarray(footprint) @ axis[:2]
        width = float(np.ptp(projection))
        margin = max(0., (handles.spec.gripper_max_aperture_m-width)/2.)
        offset_m = float(offset_fraction * min(margin, .016))
        shift = offset_m * axis
        # Offset capture, not the destination! Translating the entire plan
        # moves an insertion target off its hole and confounds placement with
        # the grasp material. Remove the bias smoothly after the lift without
        # changing frame count, gripper timing, object state or success rules.
        lift_indices = [i for i, f in enumerate(frames) if i >= first_closed
                        and "lift" in f.phase.lower()]
        lift_end = max(lift_indices, default=plan.postgrasp_start_index + 10)
        modified = tuple(replace(f, position=f.position + shift * np.clip(
            1. - max(0, i-lift_end)/10., 0., 1.)) for i, f in enumerate(frames))
        plan = replace(plan, frames=modified)
        executor.frames = list(modified)
        metadata.update(body=model.body(body).name, body_id=body,
            material=material_for_body(model.body(body).name).name,
            contact_material=(asdict(material_for_body(model.body(body).name)) if profile == "candidate" else "asset"),
            initial_position_m=data.xpos[body].tolist(), first_closed=first_closed,
            close_end=plan.postgrasp_start_index - 1,
            intervention_protocol="capture_only_v2", offset_removal_start=lift_end,
            grasp_axis=axis.tolist(), projected_width_m=width,
            available_capture_margin_m=margin, requested_offset_fraction=offset_fraction,
            applied_offset_m=offset_m, geometric_capture_possible=margin > .001)
        return model, data, handles, plan, executor, environment

    def interval(self, **kwargs):
        # Samples come from the real shared physics callback, not mj_forward
        # reconstructions of recorded video or a substitute simulator loop.
        original_observer = kwargs.get("physics_observer")
        frame = int(kwargs.get("frame_index", 0))
        final = {}
        def observe(step):
            if original_observer is not None:
                original_observer(step)
            if "body_id" not in metadata:
                return
            m, d = self.model, self.data
            body = metadata["body_id"]
            fingers = set()
            support_normal, fingertip_normal = 0., 0.
            for index, contact in enumerate(d.contact):
                b1, b2 = (int(m.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
                if body not in (b1, b2) or contact.dist > .001:
                    continue
                other = m.body(b2 if b1 == body else b1).name
                force = np.zeros(6)
                mujoco.mj_contactForce(m, d, index, force)
                if other == "work_surface":
                    support_normal += max(0., float(force[0]))
                if "finger" in other or "pad" in other:
                    if force[0] > .05:
                        fingers.add(other)
                    fingertip_normal += max(0., float(force[0]))
            final.update(frame=frame, time_s=float(d.time), position_m=d.xpos[body].tolist(),
                aperture_m=float(np.sum(d.qpos[self.handles.finger_qpos_ids])),
                bilateral_contact=len(fingers) >= 2,
                support_normal_N=support_normal, finger_normal_N=fingertip_normal,
                gripper_closed=bool(kwargs["gripper_closed"]))
        kwargs["physics_observer"] = observe
        out = original_interval(self, **kwargs)
        if final:
            samples.append(final.copy())
        return out

    spec = runner.CounterfactualTrialSpec(scene=scene, task=task, seed=seed,
        angle_deg=0, maximum_frames=max_frames, scene_variant_index=variant,
        nominal_plan_selection_enabled=False)
    started = time.monotonic()
    with ExitStack() as stack, patch.object(runner, "_setup_trial", setup), patch.object(
        PresetSimulationBackend, "run_control_interval", interval,
    ):
        for name, changes in (material_overrides or {}).items():
            stack.enter_context(patch.dict(MATERIALS, {name: replace(MATERIALS[name], **changes)}))
        if profile == "candidate":
            with patch.object(runner, "load_scene_model", candidate_model):
                result = runner.run_counterfactual_trial(spec)
        else:
            with patch.object(runner, "load_scene_model", asset_model):
                result = runner.run_counterfactual_trial(spec)
    initial = np.asarray(metadata.get("initial_position_m", (0., 0., 0.)))
    closed = [s for s in samples if s["gripper_closed"]]
    max_lift = max((s["position_m"][2]-initial[2] for s in closed), default=0.)
    held = [s for s in closed if s["position_m"][2]-initial[2] > .03
            and s["bilateral_contact"] and s["support_normal_N"] < .2]
    held_ids = {s["frame"] for s in held}
    longest, run = 0, 0
    for s in samples:
        run = run+1 if s["frame"] in held_ids else 0
        longest = max(longest, run)
    close_samples = [s for s in samples if metadata.get("first_closed", -1) <= s["frame"]
                     <= metadata.get("close_end", -2)]
    movement = (np.asarray(close_samples[-1]["position_m"])-np.asarray(close_samples[0]["position_m"])
                if close_samples else np.zeros(3))
    return dict(scene=scene, task=task, seed=seed, variant=variant, profile=profile,
        offset_fraction=offset_fraction,
        material_overrides=material_overrides,
        grasp_yaw_deg=grasp_yaw_deg,
        elapsed_s=time.monotonic()-started, metadata=metadata,
        task_success=bool(result.success), maximum_lift_m=float(max_lift),
        lifted_with_bilateral_contact=longest >= 3, held_frames=len(held),
        held_consecutive_frames=longest, closure_translation_m=movement.tolist(),
        result=result.as_dict(), samples=samples)


def _suite_case(job):
    path, params = job
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    try:
        result = offset_trial(**params)
    except Exception:
        result = dict(**params, infrastructure_error=traceback.format_exc())
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def run_suite(directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    fixed = {"Click Bell", "Press Button", "Press Power Strip", "Rotate Knob",
             "Unseen Objects - Press Button", "Unseen Objects - Four-slot Power Strip"}
    for index, (scene, task) in enumerate(registered_tasks()):
        for profile in ("asset", "candidate"):
            for offset in ((0.,) if scene in fixed else (0., -.75, .75)):
                name = f"{index:02d}_{profile}_{offset:+.2f}.json"
                jobs.append((directory/name, dict(scene=scene, task=task, profile=profile,
                                                offset_fraction=offset)))
    started = time.time()
    summary = dict(status="running", jobs=len(jobs), completed=0, rows=[], started_unix=started)
    (directory/"progress.json").write_text(json.dumps(summary, indent=2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_suite_case, job): job[0].name for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            compact = {k: v for k, v in row.items() if k not in ("samples", "result")}
            compact["file"] = futures[future]
            summary["rows"].append(compact)
            summary["completed"] += 1
            (directory/"progress.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(dict(completed=summary["completed"], total=len(jobs),
                file=futures[future], success=row.get("task_success"),
                lifted=row.get("lifted_with_bilateral_contact"),
                infrastructure_error=bool(row.get("infrastructure_error")))), flush=True)
    summary.update(status="complete", elapsed_s=time.time()-started)
    (directory/"summary.json").write_text(json.dumps(summary, indent=2))
    (directory/"progress.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scene", default="Geometry Plate - Upright Box")
    parser.add_argument("--task", default="Blue block -> plate")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--variant", type=int)
    parser.add_argument("--offset-fraction", type=float, default=0.)
    parser.add_argument("--profile", choices=("candidate", "asset"), default="candidate")
    args = parser.parse_args()
    if args.suite:
        run_suite(args.output, args.workers)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    result = inventory() if args.inventory else offset_trial(args.scene, args.task,
        seed=args.seed, profile=args.profile, variant=args.variant,
        offset_fraction=args.offset_fraction)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("result", "samples", "scenes")},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
