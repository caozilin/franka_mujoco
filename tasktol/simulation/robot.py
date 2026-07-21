from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..config import (
    ARM_ACTUATORS,
    DEFAULT_FINGER_ROLLING_FRICTION,
    DEFAULT_FINGER_TORSIONAL_FRICTION,
    FRANKA_HOME_Q,
    GRIPPER_ACTUATOR,
    GRIPPER_OPEN_CTRL,
    MAX_SAFE_GRIPPER_FORCE_SCALE,
)


@dataclass(frozen=True)
class RobotHandles:
    joint_ids: np.ndarray
    qpos_ids: np.ndarray
    dof_ids: np.ndarray
    actuator_ids: np.ndarray
    gripper_id: int
    ee_site_id: int
    joint_lower: np.ndarray
    joint_upper: np.ndarray


def find_handles(model: mujoco.MjModel) -> RobotHandles:
    joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
    )
    actuator_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ARM_ACTUATORS]
    )
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR)
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    if np.any(joint_ids < 0) or np.any(actuator_ids < 0) or gripper_id < 0 or ee_site_id < 0:
        raise RuntimeError("The Panda model is missing expected joints, actuators, or the ee_site.")
    return RobotHandles(
        joint_ids=joint_ids,
        qpos_ids=model.jnt_qposadr[joint_ids],
        dof_ids=model.jnt_dofadr[joint_ids],
        actuator_ids=actuator_ids,
        gripper_id=gripper_id,
        ee_site_id=ee_site_id,
        joint_lower=model.jnt_range[joint_ids, 0].copy(),
        joint_upper=model.jnt_range[joint_ids, 1].copy(),
    )


def configure_contact_solver(model: mujoco.MjModel, max_timestep: float) -> None:
    if max_timestep <= 0.0:
        raise ValueError("--physics-timestep must be positive.")
    model.opt.timestep = min(float(model.opt.timestep), max_timestep)
    model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_IMPLICITFAST", mujoco.mjtIntegrator.mjINT_IMPLICIT)
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.iterations = max(int(model.opt.iterations), 50)
    model.opt.tolerance = 1e-10
    model.opt.impratio = max(float(model.opt.impratio), 5.0)
    model.opt.noslip_iterations = max(2, min(int(model.opt.noslip_iterations), 3))
    model.opt.noslip_tolerance = 1e-8


def configure_gripper(model: mujoco.MjModel, handles: RobotHandles, force_scale: float, max_force: float, finger_friction: float) -> None:
    if force_scale <= 0.0 or max_force <= 0.0 or finger_friction <= 0.0:
        raise ValueError("Gripper force scale, force cap and friction must be positive.")
    scale = min(force_scale, MAX_SAFE_GRIPPER_FORCE_SCALE)
    model.actuator_gainprm[handles.gripper_id] *= scale
    model.actuator_biasprm[handles.gripper_id] *= scale
    model.actuator_forcelimited[handles.gripper_id] = 1
    model.actuator_forcerange[handles.gripper_id] = [-max_force, max_force]

    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if "finger" not in body_name.lower():
            continue
        if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
            continue
        model.geom_friction[geom_id, 0] = max(float(model.geom_friction[geom_id, 0]), finger_friction)
        model.geom_friction[geom_id, 1] = max(float(model.geom_friction[geom_id, 1]), DEFAULT_FINGER_TORSIONAL_FRICTION)
        model.geom_friction[geom_id, 2] = max(float(model.geom_friction[geom_id, 2]), DEFAULT_FINGER_ROLLING_FRICTION)


def set_gripper_fully_open(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: RobotHandles,
) -> None:
    """Place both fingers symmetrically at their maximum aperture immediately."""
    finger_joint_ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
    ])
    if np.any(finger_joint_ids < 0):
        raise RuntimeError("The Panda model is missing its two finger joints.")
    finger_qpos_ids = model.jnt_qposadr[finger_joint_ids].astype(int)
    finger_dof_ids = model.jnt_dofadr[finger_joint_ids].astype(int)
    data.qpos[finger_qpos_ids] = model.jnt_range[finger_joint_ids, 1]
    data.qvel[finger_dof_ids] = 0.0
    data.qacc[finger_dof_ids] = 0.0
    data.qacc_warmstart[finger_dof_ids] = 0.0
    data.ctrl[handles.gripper_id] = GRIPPER_OPEN_CTRL
    mujoco.mj_forward(model, data)


def set_home(model: mujoco.MjModel, data: mujoco.MjData, handles: RobotHandles) -> None:
    data.qpos[handles.qpos_ids] = FRANKA_HOME_Q
    data.ctrl[handles.actuator_ids] = FRANKA_HOME_Q
    data.ctrl[handles.gripper_id] = GRIPPER_OPEN_CTRL
    mujoco.mj_forward(model, data)


def ee_pose(data: mujoco.MjData, handles: RobotHandles) -> tuple[np.ndarray, np.ndarray]:
    return (
        data.site_xpos[handles.ee_site_id].copy(),
        data.site_xmat[handles.ee_site_id].reshape(3, 3).copy(),
    )
