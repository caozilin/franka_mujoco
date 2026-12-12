"""Continuous seeded approach paths and task-relative feedback."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import mujoco
import numpy as np

from ...geometry import rotation_matrix, rotation_vector
from ...simulation.robot import RobotHandles, ee_pose
from ..catalog import ADJUST_BOTTLE_TASK, BALL_TO_PLATE_TASK, BOX_TO_NARROW_BOX_TASK, CYLINDER_TO_NARROW_BOX_TASK, ROTATE_KNOB_TASK
from ..subtasks import identify_pick_place_subtasks
from .perturbations import EpisodePerturbations
from .timing import MINIMUM_MOVING_SPEED_FRACTION, preset_speed_fraction, retime_preset_frames
from .types import MotionLimits, PlanningInfeasibleError, TaskAction, TaskFrame

_POSITION_TOLERANCE_M = 0.00075
_ROTATION_TOLERANCE_RAD = math.radians(0.5)
_FEEDBACK_STEP_M = 0.001
_FAR_XY_SIGMA_M = 0.025
_FAR_Z_SIGMA_M = 0.015
_FAR_ROTATION_SIGMA_RAD = math.radians(1.5)
_FAR_SEPARATION_M = 0.065
_GRASP_CLEARANCE_BLEND_TICKS = 3
_BLOCK_GRASP_MIN_CLEARANCE_M = 0.020
_BLOCK_GRASP_REFERENCE_CLEARANCE_M = 0.023
GRASP_RECOVERY_HEIGHT_M = 0.050
_GRASP_LINKAGE_CLEARANCE_M = {"panda": 0.0, "xarm7": 0.012, "ur5e": 0.006}
_BLOCK_GRASP_XY_TOLERANCE_M = 0.002
_BLOCK_GRASP_YAW_TOLERANCE_RAD = math.radians(2.0)
_BLOCK_GRASP_PLANNED_XY_M = 0.0014
_BLOCK_PLACEMENT_PLANNED_XY_M = 0.0011
_BLOCK_GRASP_PLANNED_YAW_RAD = math.radians(1.65)
_BLOCK_GRASP_LOW_CORRECTION_FRACTION = 0.85
_BLOCK_GRASP_MICROADJUST_SPEED_CAP = 0.15
_BLOCK_GRASP_FAST_YAW_SPEED_CAP = 0.35
_BLOCK_GRASP_RECOVERY_PHASE = "Correct yaw while descending to rectangular block"
_BLOCK_PLACEMENT_RECOVERY_PHASE = "Correct yaw while lowering rectangular block over narrow box"
GRASP_ALIGNMENT_WAIT_TICKS = 10
GRASP_ALIGNMENT_WAIT_PHASE = "Wait for block grasp alignment"
PLACEMENT_ALIGNMENT_WAIT_PHASE = "Wait for block placement alignment"
_BLOCK_RECOVERY_PHASES = {
    "grasp": _BLOCK_GRASP_RECOVERY_PHASE, "placement": _BLOCK_PLACEMENT_RECOVERY_PHASE,
    "contact": "Align while approaching contact",
}
_GRASP_COMPENSATION_M = 0.004
_PLACEMENT_COMPENSATION_M = 0.006
_WIPE_HEIGHT_COMPENSATION_M = 0.010
_PRECISE_PLACEMENT = ("narrow box", "matching paper")
_SOURCE_BODIES = ("paper_object_", "narrow_box_cylinder_", "narrow_box_block_",
                  "board_eraser", "adjust_bottle_", "teleop_pot_lid", "teleop_pot_lift_lid")


@dataclass(frozen=True)
class AdjustmentGate:
    index: int
    phase: str
    rotation_axes: np.ndarray
    grasp_index: int | None = None
    compensate_height: bool = False
    layer: str = "near"
    start: int = 0
    target: int = 0


@dataclass(frozen=True)
class BlockAlignment:
    recovery_start: int
    checkpoint: int
    target: int
    moving_geoms: tuple[int, ...]
    surface_geoms: tuple[int, ...]
    placement_site: int | None = None
    recovery_phase: str = ""
    smooth_yaw: bool = True


def _block_yaw(rotation: np.ndarray, target: np.ndarray) -> float:
    relative = rotation @ target.T
    return math.atan2(relative[1, 0], relative[0, 0])


def _block_yaw_speed_cap(yaw_error: float) -> float:
    u = float(np.clip((abs(math.degrees(yaw_error)) - 10.0) / 5.0, 0.0, 1.0))
    blend = u*u*(3.0 - 2.0*u)
    return _BLOCK_GRASP_MICROADJUST_SPEED_CAP + blend * (
        _BLOCK_GRASP_FAST_YAW_SPEED_CAP - _BLOCK_GRASP_MICROADJUST_SPEED_CAP
    )


def _block_recovery_drop(entry_yaw: float, final_yaw: float, steps: int) -> np.ndarray:
    """Distribute the drop with a lower vertical speed at larger yaw errors."""
    progress = np.linspace(0.0, 1.0, 65)
    yaw = np.abs(entry_yaw + progress * (final_yaw - entry_yaw))
    uncertainty = np.clip((np.degrees(yaw) - 3.0) / 27.0, 0.0, 1.0)
    z_rate = 0.2 + 0.8 * (1.0 - uncertainty)**2
    elapsed_per_yaw = np.array([1.0 / _block_yaw_speed_cap(value) for value in yaw])
    drop_rate = z_rate * elapsed_per_yaw
    cumulative = np.r_[0.0, np.cumsum(0.5 * (drop_rate[1:] + drop_rate[:-1]))]
    return np.interp(np.linspace(0.0, 1.0, steps + 1), progress, cumulative / cumulative[-1])


def _smooth_block_yaw_handoff(
    frames: list[TaskFrame], entry: int, checkpoint: int, target: np.ndarray, limits: MotionLimits,
) -> None:
    """Share yaw travel across the approach and recovery without a stop at entry."""
    first = max(0, entry - 6)
    last = min(checkpoint, entry + 6)
    if first >= entry or entry >= last:
        return
    yaw = np.array([_block_yaw(frame.rotation, target) for frame in frames[first:last + 1]])
    direction = math.copysign(1.0, yaw[0])
    error = yaw * direction
    translation = np.linalg.norm(np.diff([frame.position for frame in frames[first:last + 1]], axis=0), axis=1)
    linear_tick = limits.linear_speed_m_s / limits.command_rate_hz
    angular_tick = limits.angular_speed_rad_s / limits.command_rate_hz
    floor = MINIMUM_MOVING_SPEED_FRACTION

    for _ in range(12):
        for i in range(1, len(error) - 1):
            before, current, after = error[i - 1:i + 2]
            # Adjust the heading between adjacent commands, keeping their
            # total turn and both ends of the window fixed.
            updated = 0.5 * current + 0.25 * (before + after)
            left_min = 0.0 if translation[i - 1] >= floor * linear_tick else floor * angular_tick
            right_min = 0.0 if translation[i] >= floor * linear_tick else floor * angular_tick
            left_cap = _block_yaw_speed_cap(before) if first + i > entry else 1.0
            right_cap = _block_yaw_speed_cap(updated) if first + i + 1 > entry else 1.0
            lower = max(after + right_min, before - left_cap * angular_tick)
            upper = min(before - left_min, after + right_cap * angular_tick)
            if lower <= updated <= upper:
                error[i] = updated

    for i, shift in enumerate(direction * error - yaw, start=first):
        if abs(shift) > 1e-12:
            frame = frames[i]
            turn = rotation_matrix(np.array((0.0, 0.0, shift)))
            frames[i] = replace(frame, rotation=turn @ frame.rotation)


def _first_descent(frames: list[TaskFrame], first: int, last: int) -> int | None:
    """Find the leading edge of the last contiguous lowering phase."""
    for index in range(last, first - 1, -1):
        phase = frames[index].phase
        if phase.casefold().startswith(("lower ", "descend ")):
            while index > first and frames[index - 1].phase == phase:
                index -= 1
            return index
    return None


def _rotation_axes(frames: list[TaskFrame], start: int, stop: int) -> np.ndarray:
    travel = np.zeros(3)
    for index in range(max(start + 1, 1), stop + 1):
        travel += abs(rotation_vector(frames[index].rotation @ frames[index - 1].rotation.T))
    return travel > math.radians(0.5)


def adjustment_gates(
    nominal: list[TaskFrame], *, grasp_yaw_only: bool = False,
) -> dict[int, AdjustmentGate]:
    gates = {}
    spans = identify_pick_place_subtasks(nominal)

    def add(gate: AdjustmentGate, first: int, target: int) -> None:
        # Finish the offset before the endpoint dwell, not at its last frame.
        stop = target
        while (stop > gate.index
               and np.linalg.norm(nominal[stop - 1].position - nominal[target].position) <= 1e-12
               and np.linalg.norm(rotation_vector(
                   nominal[stop - 1].rotation @ nominal[target].rotation.T,
               )) <= 1e-12):
            stop -= 1
        threshold = np.linalg.norm(nominal[gate.index - 1].position - nominal[target].position)
        farther = [
            i for i in range(max(2, first), gate.index)
            if i not in gates
            and np.linalg.norm(nominal[i - 1].position - nominal[target].position) >= threshold + 0.025
        ]
        if farther:
            far_index = next((
                i for i in reversed(farther)
                if np.linalg.norm(nominal[i - 1].position - nominal[target].position)
                >= threshold + _FAR_SEPARATION_M
            ), farther[0])
            axes = gate.rotation_axes & _rotation_axes(nominal, max(0, first - 1), far_index)
            gates[far_index] = AdjustmentGate(far_index, gate.phase, axes, layer="far",
                                              start=first, target=stop)
        gates[gate.index] = replace(gate, start=first, target=stop)

    def after_lift(first: int, last: int) -> int:
        return max((i + 1 for i in range(first, last)
                    if nominal[i].phase.casefold().startswith(("lift ", "raise "))), default=first)

    for span in spans:
        descent = _first_descent(nominal, 0, span.pregrasp_index)
        if descent:
            axes = _rotation_axes(nominal, 0, span.pregrasp_index)
            if grasp_yaw_only:
                # The approach may correct existing tilt as it moves. That
                # correction does not authorize new roll or pitch noise.
                axes[:2] = False
            add(AdjustmentGate(
                descent, "grasp", axes,
            ), 1, span.pregrasp_index)
        release = span.postgrasp_index + 1
        if release < len(nominal):
            lower = _first_descent(nominal, span.pregrasp_index + 1, span.postgrasp_index)
            if lower:
                precise = any(text in nominal[lower].phase.casefold() for text in _PRECISE_PLACEMENT)
                goal_z = nominal[span.postgrasp_index].position[2]
                clearance = 0.032 if precise else 0.055
                entry = next((i for i in range(lower, span.postgrasp_index)
                              if nominal[i].position[2] - goal_z <= clearance), lower)
                add(AdjustmentGate(
                    entry, "placement",
                    _rotation_axes(nominal, span.pregrasp_index + 1, span.postgrasp_index),
                    span.pregrasp_index if precise else None,
                ), after_lift(span.pregrasp_index + 1, entry), span.postgrasp_index)
    for index, frame in enumerate(nominal):
        if not index or not frame.phase.casefold().startswith("press "):
            continue
        if frame.phase == nominal[index - 1].phase:
            continue
        wiping = frame.phase == "Press cloth onto whiteboard"
        axes_start = after_lift(0, index) if wiping else 0
        end = next((i - 1 for i in range(index + 1, len(nominal))
                    if nominal[i].phase != frame.phase), len(nominal) - 1)
        add(AdjustmentGate(
            index, "contact", _rotation_axes(nominal, axes_start, index - 1),
            next((span.pregrasp_index for span in spans), None) if wiping else None,
            compensate_height=wiping,
        ), axes_start, end)
    return dict(sorted(gates.items()))


def _limited_step(delta: np.ndarray, maximum: float) -> np.ndarray:
    norm = np.linalg.norm(delta)
    return delta * min(1.0, maximum / norm) if norm else delta


def _visible_body(model: mujoco.MjModel, data: mujoco.MjData,
                  prefixes: tuple[str, ...]) -> int | None:
    for body in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        first_geom = int(model.body_geomadr[body])
        geom_count = int(model.body_geomnum[body])
        if (name.startswith(prefixes) and data.xpos[body, 2] > 0.0 and geom_count
                and np.any(model.geom_rgba[first_geom:first_geom + geom_count, 3] > 0.0)):
            return body
    return None


def _geom_projection(model: mujoco.MjModel, data: mujoco.MjData, geom: int,
                     axis: np.ndarray) -> tuple[float, float]:
    """Project collision geometry onto a unit world axis, in metres."""
    center = float(data.geom_xpos[geom] @ axis)
    local = data.geom_xmat[geom].reshape(3, 3).T @ axis
    size = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        half = abs(local) @ size
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        half = size[0]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        half = np.linalg.norm(local[:2]) * size[0] + abs(local[2]) * size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        half = size[0] + abs(local[2]) * size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        half = np.linalg.norm(local * size)
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        projected = model.mesh_vert[start:start + model.mesh_vertnum[mesh]] @ local
        return center + float(projected.min()), center + float(projected.max())
    else:
        half = model.geom_rbound[geom]
    return center - float(half), center + float(half)


def collision_top_z(model: mujoco.MjModel, data: mujoco.MjData, geoms: tuple[int, ...]) -> float:
    up = np.array((0.0, 0.0, 1.0))
    return max(_geom_projection(model, data, geom, up)[1] for geom in geoms)


def _finger_collision_geoms(model: mujoco.MjModel, robot_uid: str) -> tuple[int, ...]:
    names = ("rb_left_pad", "rb_right_pad") if robot_uid == "ur5e" else ("left_finger", "right_finger")
    bodies = {model.body(name).id for name in names}
    return tuple(i for i in range(model.ngeom) if model.geom_bodyid[i] in bodies and model.geom_contype[i])


@dataclass
class FineAdjustment:
    gates: dict[int, AdjustmentGate]
    samples: EpisodePerturbations
    frames: list[TaskFrame]
    handles: RobotHandles
    unperturbed_grasp_frames: list[TaskFrame]
    events: list[dict] = field(default_factory=list)
    _offsets: dict[int, np.ndarray] = field(default_factory=dict)
    _feedback: dict[int, AdjustmentGate] = field(default_factory=dict)
    _finish: dict[int, AdjustmentGate] = field(default_factory=dict)
    _near_events: dict[int, dict] = field(default_factory=dict)
    _timed_gates: dict[int, AdjustmentGate] = field(default_factory=dict)
    _timed_frames: list[TaskFrame] = field(default_factory=list)
    _linear_tick_m: float = 0.0
    _angular_tick_rad: float = 0.0
    _position_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    _source_body: int | None = None
    _source_initial: np.ndarray | None = None
    _initialized: bool = False
    _block_alignments: dict[str, BlockAlignment] = field(default_factory=dict)
    _block_alignment_checks: dict[int, str] = field(default_factory=dict)
    _block_microadjust_ticks: dict[int, str] = field(default_factory=dict)
    _timed_recoveries: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    _functional_turn: tuple[int, int] | None = None
    _block_alignment_waits: dict[str, int] = field(default_factory=dict)
    alignment_timeout_phase: str | None = None

    @property
    def alignment_wait_budget(self) -> int:
        return len(self._block_alignment_checks) * GRASP_ALIGNMENT_WAIT_TICKS

    @property
    def recovery_windows(self) -> dict[str, tuple[int, int, int]]:
        """Indices of the retimed high entry, low entry and final pose."""
        return self._timed_recoveries.copy()

    def shape_approaches(self) -> list[TaskFrame]:
        """Warp the moving reference, with no inserted entry or return leg."""
        result = self.frames.copy()
        if self.samples.seed == -1:
            return result
        for near in (gate for gate in self.gates.values() if gate.layer == "near"):
            far = next((gate for gate in self.gates.values()
                        if gate.layer == "far" and gate.target == near.target and gate.phase == near.phase), None)
            peak = (far or near).index - 1
            knee = near.index - 1
            end = near.target
            first = min(max(near.start, 0), max(0, peak - 1))
            if knee >= end:
                continue

            prefix = f"approach/{near.phase}/{near.index}"
            contact = near.phase == "contact"
            xy_sigma = _FAR_XY_SIGMA_M if far else (0.008 if contact else 0.0125)
            z_sigma = _FAR_Z_SIGMA_M if far else (0.005 if contact else 0.0075)
            amplitude = np.array([
                self.samples.sample(f"{prefix}/x", xy_sigma),
                self.samples.sample(f"{prefix}/y", xy_sigma),
                abs(self.samples.sample(f"{prefix}/z", z_sigma)),
            ])
            twist = self.samples.sample(f"{prefix}/bend", math.radians(13))
            speed_shape = self.samples.sample(f"{prefix}/decay", 0.22)
            goal = self.frames[end].position
            far_reference = self.frames[peak].position - goal
            near_reference = self.frames[knee].position - goal
            near_distance = np.linalg.norm(near_reference)
            required_distance = near_distance + 0.010
            if far and np.linalg.norm(far_reference + amplitude) <= required_distance:
                # Keep a true outer approach even if a lateral draw points
                # inward from the nominal far checkpoint.
                amplitude[:2] *= -1
                while np.linalg.norm(far_reference + amplitude) <= required_distance:
                    amplitude *= 0.5
            rot_axis = (far or near).rotation_axes
            rot_sigma = _FAR_ROTATION_SIGMA_RAD if far else math.radians(0.7)
            rotation = np.array([
                self.samples.sample(f"{prefix}/r{axis}", rot_sigma) if active else 0.0
                for axis, active in zip("xyz", rot_axis)
            ])

            def write_frame(index, dp, dr):
                f = self.frames[index]
                result[index] = TaskFrame(f.position + dp, rotation_matrix(dr) @ f.rotation,
                                          f.gripper_closed, f.phase)
                self._offsets[index] = dp

            def add_frame(index, scale, angle):
                c, s = math.cos(angle), math.sin(angle)
                xy = amplitude[:2] @ np.array([[c, s], [-s, c]])
                write_frame(index, scale * np.r_[xy, amplitude[2]], scale * rotation)

            for index in range(first, peak + 1):
                u = (index - first) / max(1, peak - first)
                growth = u*u*(3 - 2*u)
                add_frame(index, growth, twist * math.sin(math.pi*u))
            # The near radius is linked to the far draw. The rotation of the
            # direction varies the route while the offset radius only shrinks.
            if far:
                ratio = 0.40 + self.samples.sample(f"{prefix}/near_fraction", 0.05)
                peak_distance = np.linalg.norm(far_reference + amplitude)
                near_delta = rotation_matrix(np.array((0.0, 0.0, twist))) @ amplitude
                while np.linalg.norm(near_reference + ratio * near_delta) >= peak_distance:
                    ratio *= 0.5
            else:
                ratio = 1.0
            for index in range(peak + 1, end):
                if index <= knee:
                    segment_start, segment_end = peak, knee
                else:
                    segment_start, segment_end = knee, end
                u = (index - segment_start) / (segment_end - segment_start)
                decay = u + speed_shape * u * (1 - u)
                decay = decay*decay*(3 - 2*decay)
                if index <= knee:
                    add_frame(index, 1 - (1-ratio)*decay, twist * decay)
                else:
                    add_frame(index, ratio * (1-decay), twist + 0.5*twist*decay)
            self._finish[end + 1] = near
        return result

    def constrain_open_grasp_descent(
        self, shaped: list[TaskFrame], model: mujoco.MjModel, data: mujoco.MjData,
        limits: MotionLimits, fingertip_offset_m: float,
    ) -> None:
        """Blend the sampled path into the available jaw gap before overlap."""
        if self.samples.seed == -1:
            return
        source = _visible_body(model, data, _SOURCE_BODIES)
        if source is None:
            return
        first = int(model.body_geomadr[source])
        geoms = [i for i in range(first, first + model.body_geomnum[source])
                 if model.geom_contype[i] or model.geom_conaffinity[i]]
        if not geoms:
            return
        up = np.array((0.0, 0.0, 1.0))
        blend_height = _GRASP_CLEARANCE_BLEND_TICKS * limits.linear_speed_m_s / limits.command_rate_hz
        half_opening = 0.5 * self.handles.spec.gripper_max_aperture_m
        for gate in self.gates.values():
            if gate.phase != "grasp" or gate.layer != "near":
                continue
            goal = self.frames[gate.target]
            # Bent or side grasps do not enter a horizontal jaw gap from above.
            if goal.rotation[2, 2] >= -0.9:
                continue
            # Pick the geometry at the pinch, e.g. the lid handle over its base.
            vertical = {g: _geom_projection(model, data, g, up) for g in geoms}
            geom = min(geoms, key=lambda g: (
                max(vertical[g][0] - goal.position[2], goal.position[2] - vertical[g][1], 0.0),
                np.linalg.norm(data.geom_xpos[g] - goal.position),
            ))
            top = vertical[geom][1]
            for index in range(max(1, gate.start), gate.target):
                frame = shaped[index]
                jaw_axis = frame.rotation[:, 1].copy()
                jaw_axis[2] = 0.0
                axis_length = np.linalg.norm(jaw_axis)
                if axis_length < 1e-9 or frame.rotation[2, 2] >= -0.9:
                    continue
                jaw_axis /= axis_length
                fingertip_z = frame.position[2] + fingertip_offset_m * frame.rotation[2, 2]
                blend = float(np.clip(1.0 - (fingertip_z - top) / blend_height, 0.0, 1.0))
                if blend == 0.0:
                    continue
                object_low, object_high = _geom_projection(model, data, geom, jaw_axis)
                half_gap = half_opening * axis_length
                low, high = object_high - half_gap, object_low + half_gap
                if low > high:
                    continue
                projected = float(frame.position @ jaw_axis)
                shift = (float(np.clip(projected, low, high)) - projected) * blend**2 * (3.0 - 2.0 * blend)
                if abs(shift) > 1e-12:
                    position = frame.position + shift * jaw_axis
                    shaped[index] = replace(frame, position=position)
                    self._offsets[index] = position - self.frames[index].position

    def align_block_approaches(
        self, shaped: list[TaskFrame], model: mujoco.MjModel, data: mujoco.MjData,
        fingertip_offset_m: float, initial_position: np.ndarray, initial_rotation: np.ndarray,
        limits: MotionLimits, *, cylinder: bool = False,
    ) -> None:
        """Measure grasp and placement clearance against the matched narrow-box geometry."""
        if self.samples.seed == -1:
            return
        source_prefix = "narrow_box_cylinder_" if cylinder else "narrow_box_block_"
        source = _visible_body(model, data, (source_prefix,))
        gate = next((g for g in self.gates.values() if g.phase == "grasp" and g.layer == "near"), None)
        if source is None or gate is None:
            return
        first = int(model.body_geomadr[source])
        block_geoms = tuple(i for i in range(first, first + model.body_geomnum[source])
                            if model.geom_contype[i] or model.geom_conaffinity[i])
        finger_geoms = _finger_collision_geoms(model, self.handles.spec.uid)
        up = np.array((0.0, 0.0, 1.0))
        top = collision_top_z(model, data, block_geoms)
        key = "cylinder" if cylinder else "block"
        # The linked fingers' working pads extend further during rotation
        # and closure than the simple vertical envelope.
        extra_clearance = _GRASP_LINKAGE_CLEARANCE_M[self.handles.spec.uid]
        shape_options = {"task_key": key, "extra_clearance_m": extra_clearance}
        if cylinder:
            shape_options["recovery_phase"] = "Recover while descending to grasp"
        grasp = self._shape_block_recovery(
            shaped, gate, initial_position, initial_rotation, limits, top + fingertip_offset_m, first_index=0,
            **shape_options,
        )
        self._block_alignments["grasp"] = BlockAlignment(
            *grasp, gate.target, finger_geoms, block_geoms, recovery_phase=shape_options.get("recovery_phase", ""),
        )

        size = model.body(source).name.removeprefix(source_prefix)
        name = f"narrow_box_{size}" if cylinder else f"block_narrow_box_{size}"
        box = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        placement = next((g for g in self.gates.values() if g.phase == "placement" and g.layer == "near"), None)
        if box < 0 or placement is None or placement.grasp_index is None:
            return
        box_first = int(model.body_geomadr[box])
        box_geoms = tuple(i for i in range(box_first, box_first + model.body_geomnum[box])
                          if model.geom_contype[i] or model.geom_conaffinity[i])
        rim = collision_top_z(model, data, box_geoms)
        bottom = min(_geom_projection(model, data, i, up)[0] for i in block_geoms)
        grasp_z = self.unperturbed_grasp_frames[placement.grasp_index].position[2]
        surface_z = rim + max(fingertip_offset_m, grasp_z - bottom)
        transfer_start = shaped[placement.start - 1]
        if cylinder:
            shape_options["recovery_phase"] = "Recover while lowering for placement"
        release = self._shape_block_recovery(
            shaped, placement, transfer_start.position, transfer_start.rotation, limits,
            surface_z, first_index=placement.start, **shape_options,
        )
        interior = model.site(f"{name}_interior_site").id
        self._block_alignments["placement"] = BlockAlignment(
            *release, placement.target, block_geoms + finger_geoms, box_geoms, interior,
            recovery_phase=shape_options.get("recovery_phase", ""),
        )

    def align_training_approaches(
        self, shaped: list[TaskFrame], model: mujoco.MjModel, data: mujoco.MjData,
        fingertip_offset_m: float, initial_position: np.ndarray, initial_rotation: np.ndarray,
        limits: MotionLimits, *, task: str, scene: str,
    ) -> None:
        """Use the same recovery profile where the nominal path has room to align."""
        if self.samples.seed < 0:
            return
        self._entry_yaw_cohort_key = f"{self.handles.spec.uid}/{scene}/{task}"
        if task in (BOX_TO_NARROW_BOX_TASK, CYLINDER_TO_NARROW_BOX_TASK):
            self.align_block_approaches(shaped, model, data, fingertip_offset_m,
                                        initial_position, initial_rotation, limits,
                                        cylinder=task == CYLINDER_TO_NARROW_BOX_TASK)
            return
        if task == ROTATE_KNOB_TASK:
            turn_indices = [i for i, frame in enumerate(shaped) if frame.phase.startswith("Rotate knob ")]
            if turn_indices:
                self._functional_turn = turn_indices[0], turn_indices[-1]
        task_key = scene.casefold().replace(" ", "_")
        up = np.array((0.0, 0.0, 1.0))
        source = _visible_body(model, data, _SOURCE_BODIES)
        source_geoms = () if source is None else tuple(
            i for i in range(model.body_geomadr[source], model.body_geomadr[source] + model.body_geomnum[source])
            if model.geom_contype[i] or model.geom_conaffinity[i]
        )
        for gate in self.gates.values():
            if gate.layer != "near" or gate.phase in self._block_alignments:
                continue
            phase = gate.phase
            goal = self.frames[gate.target]
            first = 0 if phase == "grasp" else gate.start
            bottle_grasp = task == ADJUST_BOTTLE_TASK and phase == "grasp"
            if bottle_grasp:
                # Begin the bottle's final alignment on the descent segment.
                first = next((i for i in range(gate.target) if shaped[i].phase.startswith("Descend ")), first)
            if phase == "contact":
                # Button closure is a configuration change before pressing.
                first = max(first, next((i for i in range(gate.target)
                                        if shaped[i].phase.startswith("Descend above ")), first))
            origin = shaped[first - 1] if first else TaskFrame(initial_position, initial_rotation, False, "")
            surface = float(goal.position[2])
            if bottle_grasp:
                surface = collision_top_z(model, data, source_geoms) + fingertip_offset_m
            elif phase == "grasp" and goal.rotation[2, 2] < -0.9 and source_geoms:
                # Follow the graspable element on compound objects such as lids.
                geom = min(source_geoms, key=lambda i: np.linalg.norm(data.geom_xpos[i] - goal.position))
                surface = _geom_projection(model, data, geom, up)[1] + fingertip_offset_m
            reference_rotation = (self.unperturbed_grasp_frames[first - 1].rotation
                                  if first else initial_rotation)
            nominal_turn = rotation_vector(
                self.unperturbed_grasp_frames[gate.target].rotation @ reference_rotation.T
            )
            yaw_enabled = (task != BALL_TO_PLATE_TASK and gate.rotation_axes[2]
                           and abs(nominal_turn[2]) >= math.radians(1.0)
                           and np.linalg.norm(nominal_turn[:2]) <= math.radians(3.0))
            recovery_phase = {
                "grasp": "Recover while descending to grasp",
                "placement": "Recover while lowering for placement",
                "contact": "Recover while approaching contact",
            }[phase]
            indices = self._shape_block_recovery(
                shaped, gate, origin.position, origin.rotation, limits, surface, first_index=first,
                yaw_enabled=yaw_enabled, task_key=task_key, recovery_phase=recovery_phase,
                strict=bottle_grasp,
                extra_clearance_m=_GRASP_LINKAGE_CLEARANCE_M[self.handles.spec.uid] if bottle_grasp else 0.0,
            )
            if indices is not None:
                fingers = _finger_collision_geoms(model, self.handles.spec.uid) if bottle_grasp else ()
                self._block_alignments[phase] = BlockAlignment(
                    *indices, gate.target, fingers, source_geoms if bottle_grasp else (),
                    recovery_phase=recovery_phase, smooth_yaw=yaw_enabled,
                )

    def _shape_block_recovery(
        self, shaped: list[TaskFrame], gate: AdjustmentGate, initial_position: np.ndarray,
        initial_rotation: np.ndarray, limits: MotionLimits, surface_z: float, *, first_index: int,
        yaw_enabled: bool | None = None, task_key: str = "block",
        recovery_phase: str | None = None, strict: bool = True, extra_clearance_m: float = 0.0,
    ) -> tuple[int, int] | None:
        """Recover yaw continuously at height, then retain small corrections on descent."""
        goal = self.frames[gate.target]
        hover_z = surface_z + _BLOCK_GRASP_REFERENCE_CLEARANCE_M + extra_clearance_m
        checkpoint = next((i for i in range(max(first_index + 2, 2, gate.start), gate.target - 1)
                           if shaped[i - 1].position[2] >= hover_z > shaped[i].position[2]), None)
        if checkpoint is None:
            if not strict:
                return None
            raise PlanningInfeasibleError(f"Block {gate.phase} approach does not cross the alignment height")
        recovery_height = surface_z + GRASP_RECOVERY_HEIGHT_M
        recovery_start = max(
            (i for i in range(first_index, checkpoint - 1) if shaped[i].position[2] >= recovery_height),
            default=checkpoint - 1,
        )
        start = shaped[recovery_start]
        initial_yaw = _block_yaw(initial_rotation, goal.rotation)
        entry_yaw = 0.0
        yaw_key = f"approach/{gate.phase}/{task_key}_yaw"
        yaw_enabled = bool(gate.rotation_axes[2]) if yaw_enabled is None else yaw_enabled
        if yaw_enabled:
            nominal_start = (self.unperturbed_grasp_frames[first_index - 1].rotation
                             if first_index else initial_rotation)
            nominal_goal = self.unperturbed_grasp_frames[gate.target].rotation
            nominal_yaw = abs(_block_yaw(nominal_start, nominal_goal))
            magnitude = min(0.9 * abs(initial_yaw), self.samples.sample_block_entry_yaw(
                gate.phase, task_key=task_key, nominal_turn_rad=nominal_yaw,
                cohort_key=getattr(self, "_entry_yaw_cohort_key", ""),
            ))
            entry_yaw = math.copysign(magnitude, initial_yaw)
            self.samples.samples[f"{yaw_key}/reachable_entry_rad"] = entry_yaw
            low_yaw_limit = math.radians(1.45) + self.samples.sample(
                f"{yaw_key}/low_offset_rad", math.radians(0.1),
            )
        else:
            low_yaw_limit = _BLOCK_GRASP_PLANNED_YAW_RAD
        xy_limit = _BLOCK_PLACEMENT_PLANNED_XY_M if gate.phase == "placement" else _BLOCK_GRASP_PLANNED_XY_M
        remaining_xy = _limited_step(start.position[:2] - goal.position[:2], xy_limit)
        remaining_yaw = math.copysign(min(low_yaw_limit, 0.75 * abs(entry_yaw)), entry_yaw)
        recovery_steps = checkpoint - recovery_start
        drop = _block_recovery_drop(entry_yaw, remaining_yaw, recovery_steps)
        aligned_position = np.r_[goal.position[:2] + remaining_xy, hover_z]
        for i in range(recovery_start + 1, checkpoint + 1):
            frame = shaped[i]
            u = (i - recovery_start) / recovery_steps
            yaw = entry_yaw + u * (remaining_yaw - entry_yaw)
            shift = yaw - _block_yaw(frame.rotation, goal.rotation)
            position = start.position.copy()
            # Bring XY in earlier so it does not consume the Z speed budget
            # once yaw has entered the slower correction band.
            xy_progress = u * (1.6 - 0.6 * u)
            position[:2] += xy_progress * (aligned_position[:2] - start.position[:2])
            position[2] += drop[i - recovery_start] * (hover_z - start.position[2])
            rotation = rotation_matrix(np.array((0.0, 0.0, shift))) @ frame.rotation if yaw_enabled else frame.rotation
            shaped[i] = replace(frame, position=position, rotation=rotation,
                                phase=recovery_phase or _BLOCK_RECOVERY_PHASES[gate.phase])
        # End the approach with a nonzero derivative matched to the outgoing
        # rotation's share of the pose path, so the entry is a pass-through.
        previous = shaped[recovery_start - 1].position if recovery_start > first_index else initial_position
        linear_tick = limits.linear_speed_m_s / limits.command_rate_hz
        angular_tick = limits.angular_speed_rad_s / limits.command_rate_hz
        first_recovery = shaped[recovery_start + 1]
        first_turn = abs(remaining_yaw - entry_yaw) / recovery_steps
        first_arc = preset_speed_fraction(first_recovery.position - start.position,
                                          np.array((0.0, 0.0, first_turn)), linear_tick, angular_tick)
        approach_steps = recovery_start - first_index + 1
        approach_turn = abs(initial_yaw - entry_yaw)
        last_approach_translation = np.linalg.norm(start.position - previous) / linear_tick
        slope = 1.0
        if first_arc > 1e-12 and approach_turn > 1e-12:
            slope = float(np.clip(1.15 * first_turn / first_arc
                                  * last_approach_translation * approach_steps / approach_turn, 0.5, 2.75))
        for i in range(first_index, recovery_start + 1) if yaw_enabled else ():
            frame = shaped[i]
            u = (i - first_index + 1) / approach_steps
            progress = u*u*((3.0 - slope) + (slope - 2.0)*u)
            desired_yaw = initial_yaw + progress * (entry_yaw - initial_yaw)
            shift = desired_yaw - _block_yaw(frame.rotation, goal.rotation)
            shaped[i] = replace(frame, rotation=rotation_matrix(np.array((0.0, 0.0, shift))) @ frame.rotation)
        prefix = f"approach/{gate.phase}/{task_key}_final_correction"
        correction_start = 0.019 + self.samples.sample(f"{prefix}/start_height_m", 0.001)
        correction_end = 0.003 + self.samples.sample(f"{prefix}/end_height_m", 0.00075)
        if gate.phase == "placement":
            correction_end += max(0.0, goal.position[2] - surface_z)
        remaining_fraction = 1.0
        remaining_yaw_fraction = 1.0
        for i in range(checkpoint + 1, gate.target):
            frame = shaped[i]
            clearance = frame.position[2] - surface_z
            low = float(np.clip((clearance - correction_end) / (correction_start - correction_end), 0.0, 1.0))
            tail = float(np.clip((frame.position[2] - goal.position[2]) /
                                 (hover_z - goal.position[2]), 0.0, 1.0))
            # Preserve a small directional error through the upper approach.
            # Spend most of it in the low, still-clear section of the descent.
            residual = _BLOCK_GRASP_LOW_CORRECTION_FRACTION * low**2 * (3.0 - 2.0 * low)
            residual += (1.0 - _BLOCK_GRASP_LOW_CORRECTION_FRACTION) * tail
            remaining_fraction = min(remaining_fraction, residual)
            xy = goal.position[:2] + remaining_fraction * remaining_xy
            yaw = _block_yaw(frame.rotation, goal.rotation)
            # Carry a small part of the incoming turn into the first few
            # millimetres of descent before the remaining low correction.
            yaw_runout = max(0.0, 1.0 - (hover_z - frame.position[2]) / 0.006)
            remaining_yaw_fraction = min(remaining_yaw_fraction, 0.65 * remaining_fraction + 0.35 * yaw_runout**2)
            bounded_yaw = remaining_yaw_fraction * remaining_yaw
            rotation = rotation_matrix(np.array((0.0, 0.0, bounded_yaw - yaw))) @ frame.rotation if yaw_enabled else frame.rotation
            shaped[i] = replace(frame, position=np.r_[xy, frame.position[2]], rotation=rotation)
        return recovery_start, checkpoint

    def wait_for_block_alignment(
        self, model: mujoco.MjModel, data: mujoco.MjData, index: int, action: TaskAction,
    ) -> TaskAction | None:
        """Keep the current reference height until the moving geometry is aligned."""
        phase = self._block_alignment_checks.get(index)
        if phase is None:
            return None
        alignment = self._block_alignments[phase]
        goal = self.frames[alignment.target]
        position, rotation = ee_pose(data, self.handles)
        xy_error = float(np.linalg.norm(position[:2] - (goal.position + self._position_offset)[:2]))
        yaw_error = abs(_block_yaw(rotation, goal.rotation))
        up = np.array((0.0, 0.0, 1.0))
        tip = min(_geom_projection(model, data, i, up)[0] for i in alignment.moving_geoms)
        top = collision_top_z(model, data, alignment.surface_geoms)
        clearance = tip - top
        object_yaw_error = None
        if alignment.placement_site is not None:
            block = alignment.moving_geoms[0]
            site = alignment.placement_site
            release_shift = goal.position - self.unperturbed_grasp_frames[alignment.target].position
            xy_residual = data.geom_xpos[block, :2] - data.site_xpos[site, :2] - release_shift[:2]
            xy_error = float(np.linalg.norm(xy_residual))
            block_axis = data.geom_xmat[block].reshape(3, 3)[:2, 2]
            box_axis = data.site_xmat[site].reshape(3, 3)[:2, 0]
            signed = math.atan2(block_axis[0] * box_axis[1] - block_axis[1] * box_axis[0], block_axis @ box_axis)
            object_yaw_error = abs((signed + math.pi / 2) % math.pi - math.pi / 2)
        ready = (xy_error <= _BLOCK_GRASP_XY_TOLERANCE_M
                 and yaw_error <= _BLOCK_GRASP_YAW_TOLERANCE_RAD
                 and (object_yaw_error is None or object_yaw_error <= math.radians(3.0))
                 and clearance >= _BLOCK_GRASP_MIN_CLEARANCE_M)
        waits = self._block_alignment_waits.get(phase, 0)
        if not ready:
            waits += 1
            self._block_alignment_waits[phase] = waits
            if waits >= GRASP_ALIGNMENT_WAIT_TICKS:
                self.alignment_timeout_phase = phase
        if ready or self.alignment_timeout_phase is not None:
            self.events.append(dict(
                phase=phase, layer="block_final_descent", nominal_index=index,
                wait_ticks=waits, converged=ready,
                xy_error_m=xy_error, yaw_error_rad=yaw_error,
                fingertip_clearance_m=clearance, position_m=position.tolist(),
                **({"held_block_yaw_error_rad": object_yaw_error} if object_yaw_error is not None else {}),
            ))
        if ready:
            return None
        wait_phase = GRASP_ALIGNMENT_WAIT_PHASE if phase == "grasp" else PLACEMENT_ALIGNMENT_WAIT_PHASE
        value = np.r_[np.zeros(6), action.value[6]]
        if (alignment.placement_site is not None and clearance >= _BLOCK_GRASP_MIN_CLEARANCE_M
                and xy_error > _BLOCK_GRASP_XY_TOLERANCE_M and waits in (2, 5, 8)):
            # If the block is still off-centre after tracking catches up, make
            # one legal XY correction and give the controller time to follow.
            step = -_limited_step(xy_residual, MINIMUM_MOVING_SPEED_FRACTION * self._linear_tick_m)
            offset = self._position_offset + np.r_[step, 0.0]
            if np.linalg.norm(offset) <= _PLACEMENT_COMPENSATION_M:
                value[:2] = step
                self._position_offset = offset
        return TaskAction(value, wait_phase, action.status)

    def retime(self, shaped: list[TaskFrame], initial_position: np.ndarray,
               initial_rotation: np.ndarray, limits: MotionLimits) -> list[TaskFrame]:
        if self.samples.seed == -1:
            return retime_preset_frames(shaped, initial_position, initial_rotation, limits)[0]
        anchors = {gate.index - 1 for gate in self.gates.values()}
        anchors.update(gate.target for gate in self._finish.values())
        bands = {}
        blend_anchors = set()
        exact_arrivals = set()
        recovery_targets = {}
        for phase, alignment in self._block_alignments.items():
            recovery_start = alignment.recovery_start
            checkpoint = alignment.checkpoint
            goal = self.frames[alignment.target]
            recovery_phase = alignment.recovery_phase or _BLOCK_RECOVERY_PHASES[phase]
            recovery_targets[recovery_phase] = goal.rotation if alignment.smooth_yaw else None
            floor = MINIMUM_MOVING_SPEED_FRACTION
            entry_yaw = _block_yaw(shaped[recovery_start].rotation, goal.rotation) if alignment.smooth_yaw else 0.0
            recovery_band = (floor, _block_yaw_speed_cap(entry_yaw))
            bands.update({
                recovery_start: recovery_band,
                checkpoint: (floor, _BLOCK_GRASP_MICROADJUST_SPEED_CAP),
                alignment.target: (floor, 1.0),
            })
            # The original approach landmarks still map onto the continuous
            # recovery path, but must not cause it to brake partway through.
            anchors.difference_update(range(recovery_start + 1, checkpoint))
            anchors.add(checkpoint)
            blend_anchors.add(recovery_start)
            exact_arrivals.update((recovery_start, checkpoint, alignment.target))
            if phase == "placement" and abs(entry_yaw) >= math.radians(10.0):
                # Long equivalent wrist turns can carry cruise speed up to the
                # handoff. Settle into the recovery band during the transfer.
                transfer_start = next(g.start for g in self.gates.values()
                                      if g.phase == phase and g.layer == "near")
                brake = max(transfer_start - 1, recovery_start - 4)
                if brake < recovery_start:
                    bands[brake] = recovery_band
                    blend_anchors.add(brake)
                    exact_arrivals.add(brake)

        if self._functional_turn is not None:
            first, last = self._functional_turn
            recovery_targets[shaped[first].phase] = shaped[last].rotation
            bands[first - 1] = (MINIMUM_MOVING_SPEED_FRACTION, _BLOCK_GRASP_FAST_YAW_SPEED_CAP)
            bands[last] = (MINIMUM_MOVING_SPEED_FRACTION, 1.0)
            exact_arrivals.add(last)

        def speed_cap(phase: str, pose: TaskFrame) -> float:
            if phase not in recovery_targets:
                return 1.0
            rotation = recovery_targets[phase]
            return _BLOCK_GRASP_MICROADJUST_SPEED_CAP if rotation is None else _block_yaw_speed_cap(_block_yaw(pose.rotation, rotation))

        frames, mapping = retime_preset_frames(shaped, initial_position, initial_rotation, limits,
                                             anchors=anchors, speed_bands=bands, blend_speed_at=blend_anchors,
                                             exact_arrivals=exact_arrivals,
                                             speed_cap=speed_cap if recovery_targets else None)
        for phase, alignment in self._block_alignments.items():
            checkpoint = mapping[alignment.checkpoint]
            target = mapping[alignment.target]
            entry = mapping[alignment.recovery_start]
            if alignment.smooth_yaw:
                _smooth_block_yaw_handoff(frames, entry, checkpoint, self.frames[alignment.target].rotation, limits)
            self._block_microadjust_ticks.update((i, phase) for i in range(entry + 1, target + 1))
            self._timed_recoveries[phase] = entry, checkpoint, target
            if alignment.moving_geoms:
                first_descent = next(
                    i for i in range(checkpoint + 1, target + 1)
                    if frames[i].position[2] < frames[i - 1].position[2] - 1e-10
                )
                self._block_alignment_checks[first_descent] = phase
        if self._functional_turn is not None:
            first, last = self._functional_turn
            self._timed_recoveries["functional_turn"] = mapping[first - 1], mapping[last], mapping[last]
        self._timed_frames = frames
        self._linear_tick_m = limits.linear_speed_m_s / limits.command_rate_hz
        self._angular_tick_rad = limits.angular_speed_rad_s / limits.command_rate_hz
        self._timed_gates = {mapping[gate.index - 1] + 1: gate for gate in self.gates.values()}
        self._finish = {mapping[gate.target] + 1: gate for gate in self._finish.values()}
        self._feedback = {index: gate for stop, gate in self._finish.items()
                          for index in range(mapping[gate.index - 1] + 1, stop)}
        for gate in self._finish.values():
            if gate.phase == "placement" and gate.phase in self._block_alignments:
                alignment = self._block_alignments[gate.phase]
                for index in range(mapping[alignment.recovery_start] + 1, mapping[gate.target] + 1):
                    self._feedback[index] = gate
        return frames

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, index: int,
             action: TaskAction) -> TaskAction:
        if not self._initialized:
            self._source_body = _visible_body(model, data, _SOURCE_BODIES)
            if self._source_body is not None:
                self._source_initial = data.xpos[self._source_body].copy()
            self._initialized = True

        if self.samples.seed == -1:
            return action
        gate = self._timed_gates.get(index)
        active = self._feedback.get(index)
        finish = self._finish.get(index)
        if gate is None and active is None and finish is None:
            return action

        p, r = ee_pose(data, self.handles)
        if gate is not None:
            anchor = self.frames[gate.index - 1]
            desired_offset = self._offsets.get(gate.index - 1, np.zeros(3))
            entry = dict(phase=gate.phase, layer=gate.layer,
                         nominal_index=index, rotation_axes=gate.rotation_axes.tolist(),
                         actual_distance_to_goal_m=float(np.linalg.norm(
                             p - self.frames[gate.target].position - self._position_offset)),
                         requested_entry_offset_m=desired_offset.tolist(),
                         actual_entry_offset_m=(p - anchor.position - self._position_offset).tolist(),
                         entry_position_error_m=float(np.linalg.norm(
                             p - anchor.position - self._position_offset - desired_offset)),
                         relative_object_compensation_m=self._position_offset.tolist())
            if gate.layer == "near":
                self._near_events[gate.index] = entry
            self.events.append(entry)
        if finish is not None:
            frame = self.frames[finish.target]
            pos_error = float(np.linalg.norm(p - frame.position - self._position_offset))
            rot_error = float(np.linalg.norm(rotation_vector(frame.rotation @ r.T)[finish.rotation_axes]))
            self._near_events[finish.index].update(
                correction_position_error_m=pos_error, correction_rotation_error_rad=rot_error,
                correction_ticks=index - self._near_events[finish.index]["nominal_index"],
                converged=pos_error <= _POSITION_TOLERANCE_M and rot_error <= _ROTATION_TOLERANCE_RAD,
                relative_object_compensation_m=self._position_offset.tolist(),
            )
        if active is None:
            return action

        target_offset = self._position_offset
        if self._source_body is not None and self._source_initial is not None:
            measured = data.xpos[self._source_body]
            if active.phase == "grasp":
                target_offset = _limited_step(measured - self._source_initial, _GRASP_COMPENSATION_M)
            elif active.grasp_index is not None:
                references = self.frames if active.compensate_height else self.unperturbed_grasp_frames
                grasp = references[active.grasp_index]
                expected_local = grasp.rotation.T @ (self._source_initial - grasp.position)
                measured_local = r.T @ (measured - p)
                correction = self._timed_frames[index].rotation @ (expected_local - measured_local)
                if np.linalg.norm(correction) < 0.035:
                    if active.compensate_height:
                        target_offset = np.array((0.0, 0.0, np.clip(correction[2],
                                                   -_WIPE_HEIGHT_COMPENSATION_M, 0.005)))
                    else:
                        correction[2] = 0.0
                        target_offset = _limited_step(correction, _PLACEMENT_COMPENSATION_M)
            elif active.phase == "placement":
                target_offset = np.zeros(3)
        delta = _limited_step(0.30 * (target_offset - self._position_offset), _FEEDBACK_STEP_M)
        phase = self._block_microadjust_ticks.get(index)
        alignment = self._block_alignments[phase] if phase is not None else None
        recovery_phase = (alignment.recovery_phase or _BLOCK_RECOVERY_PHASES[phase]) if alignment else None
        if action.phase == recovery_phase:
            delta[2] = 0.0
        value = action.value.copy()
        value[:3] += delta
        speed = preset_speed_fraction(value[:3], value[3:6], self._linear_tick_m, self._angular_tick_rad)
        cap = 1.0
        if alignment is not None:
            if action.phase == recovery_phase and alignment.smooth_yaw:
                goal = self.frames[alignment.target]
                cap = _block_yaw_speed_cap(_block_yaw(self._timed_frames[index - 1].rotation, goal.rotation))
            else:
                cap = _BLOCK_GRASP_MICROADJUST_SPEED_CAP
        if speed < MINIMUM_MOVING_SPEED_FRACTION - 1e-9 or speed > cap + 1e-9:
            # Leave sub-threshold feedback pending for the next moving tick.
            return action
        self._position_offset += delta
        return TaskAction(value, action.phase, action.status)
