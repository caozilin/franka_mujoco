"""Prepare recorded Panda subtasks for counterfactual.run_counterfactual_trial.

This adapter is for offline, 10 Hz real-data annotation with known APP frames.
It does not change references for online policies or preset motion planning.
"""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..counterfactual.runner import CounterfactualTrialSpec, PreparedNominalTrial
from ..counterfactual.stored import StoredKinematicContext, StoredStageReference, StoredSubtaskReference
from ..geometry import rotation_vector
from ..simulation.robot import ee_pose, find_handles
from ..simulation.robots import PANDA
from ..tasks.evaluation.predicates import RobotTableClearanceRecorder
from ..tasks.planning.types import TaskFrame
from ..tolerance.annotations import box_tolerance_frame
from ..tolerance.specification import rotation_tolerance_bounds

DT = 0.1
HOLD_STEPS = 3
TARGET_STEPS = 30
RECOVERY = "hold_0.3s_linear_3s"


def recover_approach(accepted, nominal, step_rad):
    """Return absolute rotations and completion step, including step 0 as the anchor.

    Hold the world-frame bias over moving nominal poses for 0.3 s. Then
    subtract a constant angle per step, capped by the composed SO(3) budget.
    The 3 s target includes the hold. Never extend into the grasp.
    """
    from scipy.spatial.transform import Rotation

    nominal = np.asarray(nominal, dtype=float)
    accepted = np.asarray(accepted, dtype=float)
    if (nominal.ndim != 3 or nominal.shape[1:] != (3, 3) or len(nominal) < 2
            or accepted.shape != (3, 3) or not 0 < step_rad < np.pi):
        raise ValueError("Expected an anchor, APP rotations and a positive step below pi")
    for matrices in (nominal, accepted):
        if (not np.isfinite(matrices).all()
                or not np.allclose(matrices @ matrices.swapaxes(-2, -1), np.eye(3), atol=1e-7, rtol=0)
                or np.any(np.linalg.det(matrices) < 0)):
            raise ValueError("Invalid rotation matrix")
    rotations = Rotation.from_matrix(nominal)
    increments = rotations[1:] * rotations[:-1].inv()
    if np.any(increments.magnitude() > step_rad + 1e-9):
        raise ValueError("Nominal APP rotation exceeds step budget")
    bias = rotation_vector(accepted @ nominal[0].T)
    theta = np.linalg.norm(bias)
    result = nominal.copy()
    if theta <= 1e-10:
        result[0] = accepted
        return result, 0

    # For decrease x about the bias axis, the composed increment has
    # quaternion scalar a*cos(x/2) + b*sin(x/2). Solve for the largest x
    # in the feasible interval containing zero, including opposing motion.
    quat = increments.as_quat(canonical=True)
    a = quat[:, 3]
    b = quat[:, :3] @ (bias / theta)
    half_width = np.arccos(np.clip(np.cos(step_rad / 2) / np.hypot(a, b), -1., 1.))
    capacity = np.maximum(0., 2 * (np.arctan2(b, a) + half_width))
    capacity[:HOLD_STEPS] = 0.
    cumulative = np.cumsum(capacity)
    if cumulative[-1] < theta - 1e-10:
        raise ValueError("Insufficient rotation budget before grasp")
    n = min(len(capacity), TARGET_STEPS)
    if cumulative[n - 1] >= theta - 1e-10:
        # Find the lowest uniform rate that fits the target window.
        low, high = 0., max(capacity[:n])
        for _ in range(60):
            rate = (low + high) / 2
            if np.minimum(capacity[:n], rate).sum() >= theta:
                high = rate
            else:
                low = rate
        cumulative = np.cumsum(np.minimum(capacity[:n], high))
    # When the target window is insufficient, use all available capacity.
    end = int(np.flatnonzero(cumulative >= theta - 1e-10)[0]) + 1
    fraction = 1 - np.r_[0., cumulative[:end - 1]] / theta
    result[:end] = Rotation.from_rotvec(fraction[:, None] * bias).as_matrix() @ nominal[:end]
    result[0] = accepted
    check = Rotation.from_matrix(result)
    if np.any((check[1:] * check[:-1].inv()).magnitude() > step_rad + 1e-9):
        raise ValueError("Recovered APP rotation exceeds step budget")
    return result, end


class _PandaPlaneRecorder(RobotTableClearanceRecorder):
    """Measure the moving arm and gripper against the calibrated work plane."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        bodies = {*(f"link{i}" for i in range(2, 8)), "hand", "left_finger", "right_finger"}
        self.robot_geoms = tuple(
            g for g in self.robot_geoms if model.body(int(model.geom_bodyid[g])).name in bodies
        )
        if not self.robot_geoms or len(self.table_geoms) != 1:
            raise ValueError("Missing Panda collision geometry or calibrated work plane")
        self.joints = []

    def minimum(self, data):
        # The infinite plane has no finite AABB for the box-table fallback.
        table, = self.table_geoms
        distance, geom = min(
            (float(mujoco.mj_geomDistance(self.model, data, g, table,
                                         self.distance_limit_m, self._fromto)), g)
            for g in self.robot_geoms
        )
        if not np.isfinite(distance) or distance >= self.distance_limit_m:
            raise ValueError("Invalid arm-to-plane distance")
        return distance, geom, table

    def sample(self, data, *, phase, frame_index):
        self.joints.append(data.qpos[:PANDA.arm_dof].tolist())
        return super().sample(data, phase=phase, frame_index=frame_index)

    def summary(self):
        return {**super().summary(), "joint_position_rad": self.joints}


@lru_cache(maxsize=1)
def _scene(table_z_m):
    xml = Path(__file__).resolve().parents[2] / PANDA.source_xml
    doc = ET.parse(xml)
    doc.find("compiler").set("meshdir", str(xml.parent / "assets"))
    world = doc.find("worldbody")
    world.find("body[@name='link0']").set("pos", "0 0 0")
    table = ET.SubElement(world, "body", name="work_surface", pos=f"0 0 {table_z_m}")
    ET.SubElement(table, "geom", name="recorded_table_plane", type="plane", size="0 0 0.01")
    model = mujoco.MjModel.from_xml_string(ET.tostring(doc.getroot(), encoding="unicode"))
    handles = find_handles(model)
    if not np.array_equal(handles.qpos_ids, np.arange(PANDA.arm_dof)):
        raise ValueError("Unexpected joint order in Panda scene")
    return model, handles


def prepare_panda_subtask(source, label, index, previous_q=None, *, strict=False):
    """Prepare one real-data subtask from data.json and a v2 tolerance label.

    Supply the previous accepted trial's last joint_position_rad row for
    every subsequent subtask. Strict controls use exactly the same entry.
    """
    config = source["session_config"]
    rows = source["frames"]
    if (config["collect_hz"] != 10 or len(rows) != label["frame_count"]
            or label["units"] != "rad" or label["schema"] != "tasktol_real_rotation_tolerance/2.0"):
        raise ValueError("Expected matching 10 Hz Panda data and radian labels")
    part = label["subtasks"][index]
    start, stop, end = part["start"], part["stop"], part["end"]
    n = part["counts"]["pregrasp"]
    if (index < 0 or part["index"] != index or (index == 0) != (previous_q is None)
            or (index == 0) != (start == 0) or not 0 <= start < start + n <= stop <= end <= len(rows)
            or (index and label["subtasks"][index - 1]["end"] != start)
            or any(f["phase"] != "pregrasp" for f in rows[start:start + n])):
        raise ValueError("Invalid subtask boundary or missing accepted joint handoff")
    table_z = float(label["table_z_m"])
    if not np.isfinite(table_z):
        raise ValueError("Invalid table height")
    model, handles = _scene(table_z)
    data = mujoco.MjData(model)
    before = rows[max(start - 1, 0)]
    q = np.asarray(before["commanded_joint_state"] if not index else previous_q, dtype=float)
    if q.shape != (PANDA.arm_dof,) or not np.isfinite(q).all():
        raise ValueError("Invalid entry joints")
    data.qpos[handles.qpos_ids] = q
    data.qpos[handles.finger_qpos_ids] = before["gripper"]["width_m"] / 2
    mujoco.mj_forward(model, data)
    p0 = np.asarray(before["nominal_pose"][:3])
    anchor = np.asarray(before["nominal_rotation_matrix"])
    r0 = ee_pose(data, handles)[1] if index else anchor
    rotations = np.array([row["nominal_rotation_matrix"] for row in rows[start:end]], dtype=float)
    completion = 0
    if index:
        plan, completion = recover_approach(
            r0, np.concatenate((anchor[None], rotations[:n])), config["max_rotation_velocity"] * DT,
        )
        rotations[:n] = plan[1:]

    frames, targets, refs = [], [], {}
    masks = tuple(tuple(m) for m in part["masks"])
    last_p, last_r = p0, r0
    for j, rot in enumerate(rotations, start):
        row = rows[j]
        phase = row["phase"] if j < stop else "release"
        pos = np.asarray(row["nominal_pose"][:3])
        grip = float(row["action"][6])
        fingers = [row["gripper"]["width_m"] / 2] * 2
        frames.append(dict(
            frame_index=j, source_frame_index=row["source_frame_index"],
            action=[*(pos - last_p), *rotation_vector(rot @ last_r.T), grip],
            phase=phase, subtask_index=index,
            nominal_target_pose=dict(position_m=pos.tolist(), rotation_vector_base_rad=rotation_vector(rot).tolist()),
            joint_state=dict(position_rad=q.tolist() if j == start else row["commanded_joint_state"]),
            gripper_state=dict(finger_positions_m=fingers, raw_joint_positions_m=fingers),
        ))
        targets.append(TaskFrame(pos, rot, grip > 0, phase))
        if phase in ("pregrasp", "postgrasp"):
            refs[phase] = StoredStageReference(rot, box_tolerance_frame(rot), masks[int(phase == "postgrasp")])
        last_p, last_r = pos, rot
    context = StoredKinematicContext(
        handles, DT, ("work_surface",), p0, r0,
        (StoredSubtaskReference(part["name"], refs["pregrasp"], refs["postgrasp"]),),
        clearance_recorder_factory=_PandaPlaneRecorder,
    )
    meta = dict(episode=label["episode_id"], subtask_index=index, initial_q=q.tolist(),
                recovery=RECOVERY if index else "none", hold_steps=HOLD_STEPS if index else 0,
                correction_frames=completion, table_z_m=table_z)
    prepared = PreparedNominalTrial(model, data, PANDA.uid, tuple(targets), meta, context)
    caps = np.degrees([rotation_tolerance_bounds(part[key]) for key in ("pregrasp", "postgrasp")])
    if strict:
        caps.fill(0.)
    spec = CounterfactualTrialSpec(
        scene="recorded_table_plane", task=label["task"], seed=int(label["episode_id"].rsplit("_", 1)[1]),
        angle_deg=0, maximum_frames=len(frames), execution_mode="kinematic", controller_mode="sqp_specific",
        sqp_loss_profile="delta_q_squared_only", sqp_loss_weights=(1., 0., 10.), sqp_max_time_s=0.,
        ipopt_max_iterations=20, kinematic_check_table_collisions=False,
        kinematic_continue_after_table_contact=True, kinematic_record_robot_table_clearance=True,
        kinematic_record_clearance_samples=True, sqp_stage_rotation_masks=masks,
        sqp_stage_negative_limits_deg=tuple(map(tuple, caps[:, 0::2])),
        sqp_stage_positive_limits_deg=tuple(map(tuple, caps[:, 1::2])),
    )
    return prepared, spec, tuple(frames)
