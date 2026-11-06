"""Regression rollouts for full-yaw pot layouts and continuous lid contacts.

Uses the official counterfactual entry point and observes its shared backend;
there is no task-specific control or physics loop. Historical layouts are
standard custom-layout files, reconstructed from the former recorded sampler.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import zlib

import mujoco
import numpy as np

import tasktol.counterfactual.runner as runner
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.layouts import capture_custom_layout, save_custom_layout
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.simulation.randomization.objects import (
    ObjectLayoutRandomizer, body_planar_footprint, polygon_distance,
)
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import (
    ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK, CLOSE_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK, CLOSE_HANDLE_POT_LID_TASK,
)


CASES = {
    "long": ("Round Handle Pot with Pear", ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK),
    "open_round": ("Open Cylindrical Pot Lid", OPEN_CYLINDRICAL_POT_LID_TASK),
    "close_round": ("Close Cylindrical Pot Lid", CLOSE_CYLINDRICAL_POT_LID_TASK),
    "open_bridge": ("Open Handle Pot Lid", OPEN_HANDLE_POT_LID_TASK),
    "close_bridge": ("Close Handle Pot Lid", CLOSE_HANDLE_POT_LID_TASK),
}


def historical_layout(seed, output):
    """Reconstruct recorded old layouts 0/1, never change the live sampler."""
    scene = CASES["long"][0]
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((
        seed, ObjectLayoutRandomizer._RNG_STREAM_ID,
        zlib.crc32(b"Round Handle Pot with Pear layout"),
    ))))
    pot_xy = manager.workspace_xy(np.array((.53, -.05))) + rng.uniform(-np.array((.012,.018)), np.array((.012,.018)))
    pot_yaw = float(rng.uniform(-np.deg2rad(20),np.deg2rad(20)))
    pear_xy = manager.workspace_xy(np.array((.28,.18))) + rng.uniform(-np.array((.015,.018)), np.array((.015,.018)))
    pear_yaw = float(rng.uniform(-np.pi,np.pi))
    recorded = Path("analysis_results/pot_lid_grasp_diagnosis_20261025/layout_statistics.json")
    if not recorded.exists():
        raise FileNotFoundError("Historical layout record is required for exact regression")
    row = json.loads(recorded.read_text())["samples"][seed]
    np.testing.assert_allclose(pot_xy,row["pot_xy"],atol=1e-12)
    assert abs(np.degrees(pot_yaw)-row["yaw_deg"]) < 1e-10
    for name,xy,yaw in (("teleop_pot",pot_xy,pot_yaw),
                        ("teleop_pot_lid",pot_xy,pot_yaw),
                        ("fruit_task_pear",pear_xy,pear_yaw)):
        p=data.body(name).xpos.copy()
        p[:2]=xy
        # The pear is authored lying on its side. Layout yaw left-multiplies
        # that pose; replacing its quaternion with yaw alone stands it up.
        yaw_quat=np.array((np.cos(yaw/2),0.,0.,np.sin(yaw/2)))
        quat=np.empty(4)
        mujoco.mju_mulQuat(quat,yaw_quat,data.body(name).xquat.copy())
        manager.set_layout_pose(data,name,p,quat)
    mujoco.mj_forward(model,data)
    path=output/f"historical_layout_seed{seed}.json"
    save_custom_layout(path,capture_custom_layout(manager,data,robot="panda",source_seed=seed))
    return path


def run_case(case,seed,output,*,historical=False,randomize_environment=True):
    scene,task=CASES[case]
    original_setup=runner._setup_trial
    original_interval=PresetSimulationBackend.run_control_interval
    observation={}
    first_lift=[]
    first_release=[]
    rows=[]

    def setup(*args,**kwargs):
        result=original_setup(*args,**kwargs)
        model,data,handles,plan,executor,_=result
        prefix="teleop_pot_lift_lid" if "bridge" in case else "teleop_pot_lid"
        body=model.body(prefix).id
        observation.update(prefix=prefix,initial_z=float(data.xpos[body,2]),
            initial_tilt_deg=float(np.degrees(np.arccos(np.clip(data.xmat[body].reshape(3,3)[2,2],-1,1)))))
        first_lift.extend(i for i,f in enumerate(executor.frames) if f.phase=="Lift pot lid")
        first_release.extend(i for i,f in enumerate(executor.frames) if f.phase=="Release pot lid")
        return result

    def interval(self,**kwargs):
        result=original_interval(self,**kwargs)
        index=kwargs.get("frame_index",0)
        if first_release and index==first_release[-1] and case.startswith("long"):
            m,d=self.model,self.data
            footprint=body_planar_footprint(m,d,m.body(observation["prefix"]).id,
                                           include_visual_geoms=True)
            table=m.body("work_surface").id
            g=int(m.body_geomadr[table])
            lower=d.geom_xpos[g,:2]-m.geom_size[g,:2]
            upper=d.geom_xpos[g,:2]+m.geom_size[g,:2]
            clearance=dict(table_edge_m=float(min(np.min(footprint-lower),np.min(upper-footprint))))
            for name in ("teleop_pot","fruit_task_pear"):
                outline=body_planar_footprint(m,d,m.body(name).id,include_visual_geoms=True)
                clearance[f"{name}_m"]=float(polygon_distance(footprint,outline))
            observation["first_release_clearances"]=clearance
        if first_lift and first_lift[0]-1<=index<=first_lift[-1]:
            m,d=self.model,self.data
            body=m.body(observation["prefix"]).id
            contacts=0
            for c in d.contact:
                b1,b2=int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])
                if body in (b1,b2) and "finger" in m.body(b2 if b1==body else b1).name:
                    contacts+=1
            rows.append(dict(frame=index,lid_z=float(d.xpos[body,2]),finger_contacts=contacts))
        return result

    layout=historical_layout(seed,output) if historical else None
    spec=runner.CounterfactualTrialSpec(scene=scene,task=task,seed=seed,
        environment_seed=(seed if randomize_environment else -1),
        angle_deg=0,maximum_frames=700,custom_layout_path=None if layout is None else str(layout))
    with patch.object(runner,"_setup_trial",setup),patch.object(PresetSimulationBackend,"run_control_interval",interval):
        result=runner.run_counterfactual_trial(spec).as_dict()
    if rows:
        observation.update(first_lift_rise_mm=1000*(rows[-1]["lid_z"]-rows[0]["lid_z"]),
                           first_lift_end_finger_contacts=rows[-1]["finger_contacts"])
    result["grasp_observation"]=observation
    label=f"{case}_{'historical' if historical else 'random'}_seed{seed}"
    path=output/f"{label}.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(dict(case=label,success=result["success"],reason=result["termination_reason"],
        grasp=observation),ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("analysis_results/pot_lid_model_fix_20261025"))
    parser.add_argument("--cases",nargs="+",choices=tuple(CASES),default=list(CASES))
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,1])
    parser.add_argument("--historical",action="store_true")
    parser.add_argument("--no-environment-randomization",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.historical and args.cases!=["long"]:
        parser.error("Historical layout replay is only defined for --cases long")
    for case in args.cases:
        for seed in args.seeds:
            run_case(case,seed,args.output,historical=args.historical,
                randomize_environment=not args.no_environment_randomization)


def summarize_results(output):
    """Aggregate saved rollouts and the updated sampling extent for audit."""
    from diagnose_pot_lid_grasp import layout_statistics

    output=Path(output)
    records=[]
    for path in sorted(output.glob("*.json")):
        if path.name in ("summary.json","layout_statistics.json"):
            continue
        record=json.loads(path.read_text())
        if "success" in record:
            records.append(dict(file=path.name,success=record["success"],
                reason=record["termination_reason"],
                grasp=record.get("grasp_observation"),
                final_conditions=record.get("evaluation",{}).get("final_conditions")))
    stats=layout_statistics(100)
    (output/"layout_statistics.json").write_text(json.dumps(stats,indent=2))
    summary=dict(counterfactual_cache_version=runner.COUNTERFACTUAL_CACHE_VERSION,
        records=records,layout_extent={k:v for k,v in stats.items() if k!="samples"},
        yaw_range_deg=[min(r["yaw_deg"] for r in stats["samples"]),
                       max(r["yaw_deg"] for r in stats["samples"])])
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__=="__main__":
    main()
