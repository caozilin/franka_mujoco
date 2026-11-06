"""Read measured contact sweeps without modifying raw experiment records."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import mujoco

from tasktol.data.collector import _atomic_write_json
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import find_handles
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.evaluation.predicates.contact import RobotTableClearanceRecorder


def measure_hand_clearance(payload, first_time_s, last_time_s):
    """FK-only geometry audit of recorded states, no rollout or controller."""
    model = load_scene_model("Whiteboard", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Whiteboard")
    manager.activate(data, "Whiteboard")
    handles = find_handles(model)
    randomization = payload["episode"]["domain_randomization"]
    board = model.body("wipe_board").id
    pose = next((p for p in randomization["object_layout"]["placements"] if "wipe_board" in p["bodies"]), None)
    if pose is not None:
        model.body_pos[board, :2] = pose["anchor_xy_m"]
    model.body_pos[board, 2] += randomization["table_offset_m"][2]
    yaw = 0. if pose is None else pose["yaw_rad"]
    model.body_quat[board] = (np.cos(yaw / 2), 0., 0., np.sin(yaw / 2))
    query = RobotTableClearanceRecorder(model, robot_root_name="hand", table_body_name="wipe_board")
    samples = []
    for frame in payload["trajectory"]:
        if not first_time_s - .011 <= 1. + frame["time_s"] <= last_time_s:
            continue
        data.qpos[handles.qpos_ids] = frame["joint_state"]["position_rad"]
        data.qpos[handles.finger_qpos_ids] = frame["gripper_state"]["finger_positions_m"]
        mujoco.mj_kinematics(model, data)
        distance, _, _ = query.minimum(data)
        samples.append(1000 * distance)
    return dict(sample_rate_hz=10, samples=len(samples),
        minimum_mm=min(samples) if samples else None,
        penetration_samples=sum(x < 0 for x in samples), invalid_pair_queries=query._invalid_pair_queries)


def aggregate(records):
    measured = [r for r in records if r.get("metrics", {}).get("wipe_samples", 0)]
    def values(name, stat):
        return [r["metrics"][name][stat] for r in measured if r["metrics"][name][stat] is not None]
    def extreme(name, stat, reducer):
        x = values(name, stat)
        return reducer(x) if x else None
    return dict(n=len(records), success=sum(r["success"] for r in records),
        errors=sum("error" in r for r in records),
        minimum_contact_fraction=min((r["metrics"]["contact_fraction"] for r in measured), default=None),
        force_mean_range_n=[extreme("normal_force_n", "mean", min), extreme("normal_force_n", "mean", max)],
        max_force_n=extreme("normal_force_n", "maximum", max),
        max_press_force_n=max((r.get("press_peak_force_n", 0.) for r in records), default=None),
        max_reference_axis_speed_m_s=max((r.get("max_reference_axis_speed_m_s", 0.) for r in records), default=None),
        max_reference_linear_speed_m_s=max((r.get("max_reference_linear_speed_m_s", 0.) for r in records), default=None),
        min_hand_clearance_mm=min((r["hand_clearance"]["minimum_mm"] for r in records
            if r.get("hand_clearance", {}).get("minimum_mm") is not None), default=None),
        hand_penetration_cases=sum(r.get("hand_clearance", {}).get("penetration_samples", 0) > 0 for r in records),
        max_tangential_force_n=extreme("tangential_force_n", "maximum", max),
        max_slip_mm=extreme("relative_slip_mm", "maximum", max),
        min_plastic_clearance_mm=extreme("plastic_clearance_mm", "minimum", min),
        penetration_range_mm=[extreme("penetration_mm", "minimum", min), extreme("penetration_mm", "maximum", max)],
        max_ee_error_mm=extreme("ee_error_mm", "maximum", max),
        failures=[dict(seed=r["case"]["seed"], key=r["key"],
            reason=r.get("result", {}).get("termination_reason"),
            remaining=r.get("result", {}).get("final_conditions", {}).get("marks_remaining"),
            error=r.get("error")) for r in records if not r["success"]])


def summarize(output):
    records, invalid_records = [], []
    for path in sorted((output / "cases").glob("*/result.json")):
        try:
            records.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            invalid_records.append(str(path))
    for record in records:
        trace = output / "cases" / record["key"] / "contact_trace.json"
        if trace.exists():
            rows = json.loads(trace.read_text())["samples"]
            record["press_peak_force_n"] = max((r["normal_force_n"] for r in rows
                if r["phase"] == "Press cloth onto whiteboard"), default=0.)
            wipe = [r for r in rows if r["phase"] == "Wipe whiteboard"]
            trajectories = list((output / "cases" / record["key"] / "recording").glob("*/trajectory.json"))
            if wipe and trajectories:
                payload = json.loads(trajectories[0].read_text())
                trajectory = payload["trajectory"]
                geometry_path = trace.with_name("hand_clearance.json")
                if geometry_path.exists():
                    record["hand_clearance"] = json.loads(geometry_path.read_text())
                else:
                    record["hand_clearance"] = measure_hand_clearance(payload, wipe[0]["time_s"], wipe[-1]["time_s"])
                    _atomic_write_json(geometry_path, record["hand_clearance"])
                # Collector starts after exactly 1 s of scene settling. JSON
                # records the pre-action observation at each 0.1 s interval.
                commands = [r["action"][:3] for r in trajectory
                    if wipe[0]["time_s"] - .011 <= 1. + r["time_s"] <= wipe[-1]["time_s"]]
                if commands:
                    velocity = np.array(commands) * 10.
                    record["max_reference_axis_speed_m_s"] = float(np.abs(velocity).max())
                    record["max_reference_linear_speed_m_s"] = float(np.linalg.norm(velocity, axis=1).max())
    grouped = defaultdict(list)
    for r in records:
        case = r["case"]
        field = {"depth": "depth_mm", "friction": "friction", "thickness": "thickness_mm",
                 "speed": "wipe_speed_m_s", "grasp": "grasp_z_mm"}.get(case["group"])
        label = case["group"] if field is None else f"{case['group']}={case[field]}"
        grouped[label].append(r)
    report = dict(completed=len(records), invalid_records=invalid_records,
        groups={k: aggregate(v) for k, v in grouped.items()},
        all=aggregate(records))
    _atomic_write_json(output / "analysis.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
