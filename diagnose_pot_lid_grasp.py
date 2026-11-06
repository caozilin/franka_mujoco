"""Controlled lid-grasp diagnostics using only the shared execution backend.

No controller, evaluator or production asset is changed. Temporary test
interventions act on the initialized in-memory model/state or semantic grasp
marker; every rollout delegates to run_counterfactual_trial unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

import tasktol.counterfactual.runner as runner
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK,
    CLOSE_CYLINDRICAL_POT_LID_TASK,
)


LONG_SCENE = "Round Handle Pot with Pear"
CASES = {
    "long": (LONG_SCENE, ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK),
    "close": ("Close Cylindrical Pot Lid", CLOSE_CYLINDRICAL_POT_LID_TASK),
    "open": ("Open Cylindrical Pot Lid", OPEN_CYLINDRICAL_POT_LID_TASK),
}


def tilt(data, body):
    return float(np.degrees(np.arccos(np.clip(data.xmat[body].reshape(3, 3)[2, 2], -1., 1.))))


def layout_statistics(count=100):
    model = load_scene_model(LONG_SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=LONG_SCENE)
    manager.activate(data, LONG_SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)
    samples = []
    for seed in range(count):
        layout = randomizer.apply(data, seed)
        pot = next(p for p in layout.placements if "teleop_pot" in p.names)
        samples.append(dict(seed=seed, pot_xy=pot.anchor_xy.tolist(),
                            yaw_deg=float(np.degrees(pot.yaw_rad))))
    xy = np.array([s["pot_xy"] for s in samples])
    return dict(count=count, pot_xy_min=xy.min(axis=0).tolist(),
                pot_xy_max=xy.max(axis=0).tolist(),
                pot_xy_span_mm=(1000*np.ptp(xy, axis=0)).tolist(), samples=samples)


def capture_case(which, seed):
    scene, task = CASES[which]
    spec = runner.CounterfactualTrialSpec(scene=scene, task=task, seed=seed,
        angle_deg=0, nominal_plan_selection_enabled=False)
    model, data, handles, plan, executor, environment = runner._setup_trial(spec)
    lid = model.body("teleop_pot_lid").id
    joint = int(model.body_jntadr[lid])
    qa, da = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
    return dict(pot_pos=model.body("teleop_pot").pos.copy(),
                pot_quat=model.body("teleop_pot").quat.copy(),
                lid_qpos=data.qpos[qa:qa+7].copy(),
                lid_qvel=data.qvel[da:da+6].copy())


def trial(*, which="long", seed=0, matched=None, dz_mm=0.,
          remove_support=False, flatten_at_lift=False, flip_tilt=False,
          cylinder_contact=False, coplanar_bottom=False,
          glass_support_only=False, frictionless_pot=False):
    scene, task = CASES[which]
    spec = runner.CounterfactualTrialSpec(scene=scene, task=task, seed=seed,
        angle_deg=0, maximum_frames=(120 if which == "long" else 200),
        nominal_plan_selection_enabled=False)
    original_setup = runner._setup_trial
    original_interval = PresetSimulationBackend.run_control_interval
    original_loader = runner.load_scene_model
    rows, metadata = [], {}
    reference = matched
    lift_index, lift_end, handled = 0, 0, False

    def loader(*args, **kwargs):
        model = original_loader(*args, **kwargs)
        if coplanar_bottom:
            # Align the glass underside with the rim underside. The original
            # 1.6 mm underside step leaves only ~1.3 mm of ring/wall support.
            model.geom("teleop_pot_lid_glass").pos[2] = -.0016
        if glass_support_only:
            for g in range(model.ngeom):
                if model.geom(g).name.startswith("teleop_pot_lid_rim_collision_"):
                    model.geom_contype[g] = model.geom_conaffinity[g] = 0
        if frictionless_pot:
            pot = model.body("teleop_pot").id
            geoms = np.flatnonzero(model.geom_bodyid == pot)
            model.geom_priority[geoms] = 2
            model.geom_condim[geoms] = 1
        return model

    def setup(*args, **kwargs):
        nonlocal lift_index, lift_end
        model, data, handles, plan, executor, environment = original_setup(*args, **kwargs)
        lid = model.body("teleop_pot_lid").id
        joint = int(model.body_jntadr[lid])
        qa, da = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        if reference is not None:
            model.body("teleop_pot").pos[:] = reference["pot_pos"]
            model.body("teleop_pot").quat[:] = reference["pot_quat"]
            data.qpos[qa:qa+7] = reference["lid_qpos"]
            data.qvel[da:da+6] = reference["lid_qvel"]
        if dz_mm:
            model.site("teleop_pot_lid_grasp_site").pos[2] += dz_mm/1000
        if flip_tilt:
            # Reflect roll/pitch while preserving position and yaw.
            data.qpos[qa+4:qa+6] *= -1
        if cylinder_contact:
            # Diagnostic intervention: vertical contact sides within the same
            # nominal radial footprint, not a proposed production-model change.
            geom = model.geom("teleop_pot_lid_knob").id
            model.geom_type[geom] = mujoco.mjtGeom.mjGEOM_CYLINDER
            model.geom_dataid[geom] = -1
            model.geom_pos[geom] = (0., 0., .028)
            model.geom_quat[geom] = (1., 0., 0., 0.)
            model.geom_size[geom] = (.019, .0096, 0.)
            model.geom_rbound[geom] = np.hypot(.019, .0096)
        mujoco.mj_forward(model, data)
        executor.start(task, scene, data, *runner.ee_pose(data, handles),
                       episode_seed=seed, nominal_selection_enabled=False)
        plan = runner.build_counterfactual_plan(executor.frames, spec.stage, spec.axis, 0.)
        indices = [i for i,f in enumerate(executor.frames) if f.phase == "Lift pot lid"]
        lift_index, lift_end = indices[0], indices[-1]
        close = next(f for f in executor.frames if f.phase == "Close gripper")
        metadata.update(initial_lid_z=float(data.xpos[lid,2]),
            initial_lid_tilt_deg=tilt(data,lid), lift_index=lift_index, lift_end=lift_end,
            target_ee_relative=(close.position-data.xpos[lid]).tolist())
        return model, data, handles, plan, executor, environment

    def interval(self, **kwargs):
        nonlocal handled
        model, data, handles = self.model, self.data, self.handles
        frame = kwargs.get("frame_index", 0)
        lid, pot = model.body("teleop_pot_lid").id, model.body("teleop_pot").id
        if frame == lift_index and not handled:
            handled = True
            if remove_support:
                geoms = np.flatnonzero((model.geom_bodyid == pot)
                    & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
                # Isolate support without making the static pot disappear
                # from geometry-based phase classification and footprints.
                model.geom_contype[geoms] = 1 << 28
                model.geom_conaffinity[geoms] = 1 << 28
            if flatten_at_lift:
                j = int(model.body_jntadr[lid])
                qa, da = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
                quat = data.qpos[qa+3:qa+7]
                yaw = np.arctan2(data.xmat[lid].reshape(3,3)[1,0], data.xmat[lid].reshape(3,3)[0,0])
                quat[:] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
                data.qvel[da+3:da+6] = 0.
            mujoco.mj_forward(model,data)
        out = original_interval(self, **kwargs)
        if lift_index-14 <= frame <= lift_end+8:
            contacts, pot_contacts, pot_details = [], 0, []
            for index in range(data.ncon):
                c = data.contact[index]
                g1,g2 = int(c.geom1),int(c.geom2)
                b1,b2 = int(model.geom_bodyid[g1]),int(model.geom_bodyid[g2])
                if {b1,b2} == {lid,pot}:
                    pot_contacts += 1
                    f = np.zeros(6)
                    mujoco.mj_contactForce(model,data,index,f)
                    world_force=c.frame.reshape(3,3).T @ f[:3]
                    if b1==lid:
                        world_force *= -1
                    pot_details.append(dict(pair=[model.geom(g1).name,model.geom(g2).name],
                        distance=float(c.dist),normal_z=float(c.frame[2]),
                        force_on_lid=world_force.tolist(),position=c.pos.tolist()))
                if lid not in (b1,b2):
                    continue
                other = b2 if b1 == lid else b1
                if "finger" not in model.body(other).name:
                    continue
                force = np.zeros(6)
                mujoco.mj_contactForce(model,data,index,force)
                utilization = float(np.linalg.norm(force[1:3])/(c.friction[0]*force[0])) if force[0]>1e-8 else None
                contacts.append(dict(finger=model.body(other).name,
                    object_geom=model.geom(g1 if b1==lid else g2).name,
                    normal_force=float(force[0]),friction_utilization=utilization,
                    position=c.pos.tolist(),normal=c.frame[:3].tolist()))
            rows.append(dict(frame=frame,lid_z=float(data.xpos[lid,2]),
                tilt_deg=tilt(data,lid),pot_contacts=pot_contacts,
                ee_relative=(data.site(handles.ee_site_id).xpos-data.xpos[lid]).tolist(),
                finger_q=data.qpos[handles.finger_qpos_ids].tolist(), contacts=contacts))
            rows[-1]["pot_contact_details"]=pot_details
        return out

    with patch.object(runner,"load_scene_model",loader), patch.object(runner,"_setup_trial",setup), patch.object(PresetSimulationBackend,"run_control_interval",interval):
        result = runner.run_counterfactual_trial(spec).as_dict()
    lift_rows = [r for r in rows if lift_index <= r["frame"] <= lift_end+3]
    end = min(rows,key=lambda r:abs(r["frame"]-lift_end))
    return dict(which=which,seed=seed,dz_mm=dz_mm,remove_support=remove_support,
        flatten_at_lift=flatten_at_lift,flip_tilt=flip_tilt,cylinder_contact=cylinder_contact,
        coplanar_bottom=coplanar_bottom,
        glass_support_only=glass_support_only,frictionless_pot=frictionless_pot,
        initialization=metadata, lift_end_rise_mm=1000*(end["lid_z"]-metadata["initial_lid_z"]),
        lift_end_contact_count=len(end["contacts"]),
        success=result["success"],termination_reason=result["termination_reason"],
        evaluation=result.get("evaluation"), trace=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Keep the pre-fix evidence and historical layout record immutable by
    # default when rerunning diagnostics against a newer production model.
    parser.add_argument("--output",type=Path,default=Path("analysis_results/pot_lid_grasp_diagnosis_20261025/current_model"))
    parser.add_argument("--cases",nargs="*",default=["baseline_long","baseline_close","matched_open",
        "matched_close","remove_pot_support","flatten_lift","lower_3mm","raise_3mm","vertical_sides"])
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"layout_statistics.json").write_text(json.dumps(layout_statistics(),indent=2))
    reference=capture_case("long",args.seed)
    configs={
        "baseline_long":{},"baseline_close":dict(which="close"),
        "matched_open":dict(which="open",matched=reference),
        "matched_close":dict(which="close",matched=reference),
        "remove_pot_support":dict(remove_support=True),
        "flatten_lift":dict(flatten_at_lift=True),
        "lower_3mm":dict(dz_mm=-3.),"raise_3mm":dict(dz_mm=3.),
        "vertical_sides":dict(cylinder_contact=True),
        "coplanar_bottom":dict(coplanar_bottom=True),
        "glass_support_only":dict(glass_support_only=True),
        "frictionless_pot":dict(frictionless_pot=True),
    }
    for name in args.cases:
        result=trial(seed=args.seed,**configs[name])
        (args.output/f"{name}_seed{args.seed}.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(case=name,**{k:result[k] for k in ("success","termination_reason","lift_end_rise_mm","lift_end_contact_count")}),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
