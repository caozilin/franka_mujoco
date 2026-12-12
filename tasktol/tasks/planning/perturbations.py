"""Episode-local semantic goal noise, applied before public action compilation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

from ...geometry import rotation_matrix, rotation_vector
from ...simulation.robot import RobotHandles, ee_pose
from ...simulation.scenes import (
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE, GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE, GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
)
from ..catalog import ADJUST_BOTTLE_TASK, CYLINDER_TO_NARROW_BOX_TASK, PRESS_BUTTON_TASK, ROTATE_KNOB_TASK
from ..subtasks import identify_pick_place_subtasks
from .types import TaskFrame
from .wipe_whiteboard import WIPE_COMPRESSION_JITTER_M


FIXED_TRAINING_PROFILE_REVISION = 17
_BOTTLE_PROFILE_REVISION = 21
_CENTERED_CYLINDER_AND_REGION_PROFILE_REVISION = 20
_CENTERED_GRASP_SIGMA_M = 0.00025
_AXIAL_TAIL_MAX_M = 0.0015
_AXIAL_STRATUM_SIZE = 10
_PRECISE_XY_SIGMA_M = 0.0002
_PRECISE_Z_SIGMA_M = 0.00025
_FREE_RELEASE_SCALE = 10
_MIN_LARGE_ENTRY_NOMINAL_TURN_RAD = math.radians(30.0)


@cache
def entry_yaw_cohorts() -> dict:
    path = Path(__file__).with_name("entry_yaw_cohorts.json")
    return json.loads(path.read_text()) if path.is_file() else {}


def select_entry_yaw_cohort(angles_deg: dict[int, float], key: str, count: int = 5) -> list[int]:
    """Draw without replacement, favoring greater nominal yaw travel."""
    eligible = sorted(seed for seed, angle in angles_deg.items() if angle > 30.0)
    if not eligible:
        return []
    weights = np.array([angles_deg[seed] - 30.0 for seed in eligible])
    rng = EpisodePerturbations._rng(0, f"{key}/cohort")
    return [int(seed) for seed in rng.choice(eligible, size=min(count, len(eligible)), replace=False,
                                             p=weights / weights.sum())]


def fixed_training_profile_revision(task: str, *, robot_uid: str = "panda", scene: str | None = None) -> int:
    if task == CYLINDER_TO_NARROW_BOX_TASK or scene in (
        GEOMETRY_PLATE_CYLINDER_LYING_SCENE, GEOMETRY_REGION_BOX_LYING_SCENE,
        GEOMETRY_REGION_BOX_UPRIGHT_SCENE, GEOMETRY_REGION_CYLINDER_LYING_SCENE,
        GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    ):
        return _CENTERED_CYLINDER_AND_REGION_PROFILE_REVISION
    if task == ADJUST_BOTTLE_TASK:
        return _BOTTLE_PROFILE_REVISION
    return FIXED_TRAINING_PROFILE_REVISION


@dataclass
class EpisodePerturbations:
    """Cache accepted scalar draws by subtask/node/axis, independent of call order.

    Gaussian draws are conditioned on |epsilon| <= 2 sigma. Extra geometric
    bounds also use rejection. Seed -1 is nominal.
    """

    seed: int
    samples: dict[str, float] = field(default_factory=dict)
    screening_entry_yaw: bool = False

    @staticmethod
    def _rng(seed: int, key: str) -> np.random.Generator:
        digest = hashlib.blake2b(key.encode(), digest_size=16).digest()
        words = np.frombuffer(digest, dtype="<u4").tolist()
        return np.random.default_rng(np.random.SeedSequence((seed, *words)))

    def sample(
        self, key: str, sigma: float, *, lower: float = -math.inf,
        upper: float = math.inf,
    ) -> float:
        if key in self.samples:
            return self.samples[key]
        if not math.isfinite(sigma) or sigma < 0.0:
            raise ValueError("sigma must be finite and non-negative")
        if self.seed == -1 or sigma == 0.0:
            value = 0.0
        else:
            low, high = max(-2.0 * sigma, lower), min(2.0 * sigma, upper)
            if not low < high:
                raise ValueError(f"No legal perturbation for {key}")
            rng = self._rng(self.seed, key)
            for _ in range(100_000):
                value = float(rng.normal(0.0, sigma))
                if low <= value <= high:
                    break
            else:
                raise ValueError(f"Unable to sample a legal perturbation for {key}")
        self.samples[key] = value
        return value

    def sample_axial_grasp(self, key: str) -> float:
        """Give each block of ten consecutive episode seeds one tail draw."""
        if key in self.samples:
            return self.samples[key]
        if self.seed == -1:
            return self.sample(key, 0.0)
        group, slot = divmod(self.seed, _AXIAL_STRATUM_SIZE)
        tail_slot = self._rng(group, f"{key}/stratum").integers(_AXIAL_STRATUM_SIZE)
        if slot != tail_slot:
            return self.sample(key, _CENTERED_GRASP_SIGMA_M)
        rng = self._rng(self.seed, key)
        magnitude = rng.uniform(2.0 * _CENTERED_GRASP_SIGMA_M, _AXIAL_TAIL_MAX_M)
        value = float(rng.choice((-1, 1)) * magnitude)
        self.samples[key] = value
        return value

    def sample_block_entry_yaw(self, phase: str, *, task_key: str = "block",
                               nominal_turn_rad: float, cohort_key: str = "") -> float:
        """Keep the large-entry draw independent of discrete pose selection."""
        key = f"approach/{phase}/{task_key}_yaw/entry_rad"
        if key in self.samples or self.seed < 0:
            return self.samples.get(key, 0.0)
        self.samples[f"{key}/nominal_turn_deg"] = math.degrees(nominal_turn_rad)
        selected = entry_yaw_cohorts().get(cohort_key, {}).get(phase)
        eligible = nominal_turn_rad > _MIN_LARGE_ENTRY_NOMINAL_TURN_RAD + 1e-12
        if selected is not None and 0 <= self.seed < 50:
            large = self.seed in selected
            extreme = bool(selected) and self.seed == selected[0]
        else:
            probability = 0.30 * float(np.clip(
                (nominal_turn_rad - _MIN_LARGE_ENTRY_NOMINAL_TURN_RAD) / math.radians(60.0), 0.0, 1.0,
            ))
            large = self._rng(self.seed, f"{key}/large").random() < probability
            extreme = self._rng(self.seed, f"{key}/extreme").random() < 0.2
        if self.screening_entry_yaw or not eligible or not large:
            value = abs(self.sample(key, math.radians(4.75)))
            self.samples[key] = value
            return value
        lower_deg = 28.0 if extreme else 10.0
        magnitude_deg = self._rng(self.seed, key).uniform(lower_deg, 30.0)
        value = math.radians(magnitude_deg)
        self.samples[key] = value
        return value

def strict_placement(task: str, phase: str) -> bool:
    """Classify each destination, including mixed multi-subtask episodes."""
    text = f"{task} {phase}".casefold()
    return any(word in text for word in (
        "region", "paper", "narrow box", "insert", "stack", "close pot lid",
        "onto pot", "stable", "without tilting",
    ))


def grasp_height_floor(
    model: mujoco.MjModel, data: mujoco.MjData, handles: RobotHandles,
) -> Callable[[np.ndarray], float]:
    """Lowest legal EE height over the live table for open and closed fingers.

    Transform collision geometry rigidly from EE coordinates; this is a
    geometric planning check and advances no physics or controller state.
    """
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "work_surface")
    table_geoms = np.flatnonzero(model.geom_bodyid == table) if table >= 0 else []
    table_top = max((float(data.geom_xpos[g, 2] +
                          np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g])
                     for g in table_geoms), default=-math.inf)
    root = int(model.site_bodyid[handles.ee_site_id])
    geom_ids = []
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        while body and body != root:
            body = int(model.body_parentid[body])
        if body == root and (model.geom_contype[g] or model.geom_conaffinity[g]):
            geom_ids.append(g)
    geometry = []
    probe = mujoco.MjData(model)
    mujoco.mj_copyData(probe, model, data)
    for opened in (True, False):
        for joint, qpos in zip(handles.finger_joint_ids, handles.finger_qpos_ids):
            upper = opened == handles.spec.gripper_open_at_upper
            probe.qpos[qpos] = model.jnt_range[joint, int(upper)]
        mujoco.mj_forward(model, probe)
        position, rotation = ee_pose(probe, handles)
        for g in geom_ids:
            geometry.append((g, rotation.T @ (probe.geom_xpos[g] - position),
                             rotation.T @ probe.geom_xmat[g].reshape(3, 3)))

    def floor(rotation: np.ndarray) -> float:
        bottom = math.inf
        for g, center, local_rotation in geometry:
            row = (rotation @ local_rotation)[2]
            size = model.geom_size[g]
            kind = model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                extent = float(np.abs(row) @ size)
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = float(size[0] + abs(row[2]) * size[1])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                extent = float(size[0] * np.linalg.norm(row[:2]) + size[1] * abs(row[2]))
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                extent = float(np.linalg.norm(row * size))
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[g])
                first = int(model.mesh_vertadr[mesh])
                vertices = model.mesh_vert[first:first + int(model.mesh_vertnum[mesh])]
                extent = -float(np.min(vertices @ row))
            else:
                extent = float(model.geom_rbound[g])
            bottom = min(bottom, float((rotation @ center)[2]) - extent)
        return table_top - bottom if geometry else -math.inf

    return floor


def perturb_task_frames(
    frames: Sequence[TaskFrame],
    initial_position: np.ndarray,
    initial_rotation: np.ndarray,
    noise: EpisodePerturbations,
    *,
    task: str,
    subtask_index: int,
    grasp_floor: Callable[[np.ndarray], float],
    fixed_training: bool = False,
    grasp_axis_xy: np.ndarray | None = None,
    wide_release_z: bool = True,
) -> list[TaskFrame]:
    """Deform the existing motion profiles between semantic goal anchors.

    No noise is drawn per tick. Descent and lift share pickup XY; grasp yaw is
    already reached at pregrasp and persists through descent/closure/lift.
    Constant nominal yaw axes acquire no independent orientation noise.
    """
    if noise.seed == -1:
        return list(frames)
    result = list(frames)
    cycle_start = 0
    contact_z_sigma = _PRECISE_Z_SIGMA_M if fixed_training else 0.001
    yaw_sigma = math.radians(0.25 if fixed_training else 1.0)

    def has_yaw(first: int, last: int) -> bool:
        previous = initial_rotation if first == 0 else frames[first - 1].rotation
        for frame in frames[first:last + 1]:
            if abs(float(rotation_vector(frame.rotation @ previous.T)[2])) > 1e-8:
                return True
            previous = frame.rotation
        return False

    if fixed_training and task == PRESS_BUTTON_TASK:
        first = next((i for i, f in enumerate(frames) if f.phase.startswith("Press ")), len(frames))
        offset = np.array([noise.sample(f"contact/button/{axis}", sigma) for axis, sigma in
                           zip("xyz", (_PRECISE_XY_SIGMA_M, _PRECISE_XY_SIGMA_M, _PRECISE_Z_SIGMA_M))])
        for i in range(first, len(frames)):
            u = (i - first + 1) / (len(frames) - first)
            f = frames[i]
            result[i] = TaskFrame(f.position + u*u*(3-2*u)*offset, f.rotation, f.gripper_closed, f.phase)
        return result

    for span in identify_pick_place_subtasks(frames):
        close = span.pregrasp_index + 1
        end = span.postgrasp_index
        knob = fixed_training and task == ROTATE_KNOB_TASK
        lifts = [i for i in range(close, end + 1)
                 if frames[i].phase.casefold().startswith(("lift ", "raise "))]
        descents = [i for i in range(cycle_start, close)
                    if frames[i].phase.casefold().startswith(("descend ", "lower "))]
        if (not lifts and not knob) or not descents:
            cycle_start = end + 1
            continue
        descent = descents[-1]
        while descent > cycle_start and frames[descent - 1].phase == frames[descent].phase:
            descent -= 1
        pre = descent - 1
        if pre < cycle_start:
            cycle_start = end + 1
            continue
        grasp = frames[span.pregrasp_index]
        prefix = f"subtask/{subtask_index + span.index}"

        def draw(node: str, axis: str, sigma: float, **bounds: float) -> float:
            return noise.sample(f"{prefix}/{node}/{axis}", sigma, **bounds)

        if not fixed_training:
            xy = np.array([draw("pregrasp", axis, 0.002) for axis in ("x", "y")])
        else:
            axis = grasp_axis_xy
            if axis is None:
                axis = grasp.rotation[:2, 0]
                if np.linalg.norm(axis) < 0.5:
                    axis = grasp.rotation[:2, 1]
                axis = axis / np.linalg.norm(axis)
            axial = noise.sample_axial_grasp(f"{prefix}/pregrasp/axial")
            lateral = draw("pregrasp", "lateral", _CENTERED_GRASP_SIGMA_M)
            transverse_axis = np.array((-axis[1], axis[0]))
            xy = axial * axis + lateral * transverse_axis
        yaw_active = has_yaw(cycle_start, pre)
        yaw = draw("grasp", "yaw", yaw_sigma if yaw_active else 0.0)
        biased_rotation = rotation_matrix(np.array((0.0, 0.0, yaw))) @ grasp.rotation
        dz = draw("grasp", "z", contact_z_sigma,
                  lower=grasp_floor(biased_rotation) - float(grasp.position[2]),
                  upper=float(frames[pre].position[2] - grasp.position[2]) - 0.010)
        grasp_offset = np.array((*xy, dz))
        pre_offset = np.array((*xy, draw("pregrasp", "z", 0.005)))
        lift_offset = grasp_offset if knob else np.array((*xy, dz + draw("lift", "z", 0.005)))
        lift_end = lifts[-1] if lifts else end
        # Separate height raises from the subsequent transfer; both inherit XY.
        lowerings = [i for i in range(lift_end + 1, end + 1)
                     if frames[i].phase.casefold().startswith(("lower ", "insert ", "press cloth "))]
        prior_offset = (np.zeros(3) if cycle_start == 0 else
                        result[cycle_start - 1].position - frames[cycle_start - 1].position)
        prior_yaw = (0.0 if cycle_start == 0 else float(rotation_vector(
            result[cycle_start - 1].rotation @ frames[cycle_start - 1].rotation.T)[2]))
        anchors: list[tuple[int, np.ndarray, float]] = [
            (cycle_start - 1, prior_offset, prior_yaw),
            (pre, pre_offset, yaw),
            (span.pregrasp_index, grasp_offset, yaw),
            ((lifts[0] if lifts else close) - 1, grasp_offset, yaw),
        ]
        anchors.extend((i, lift_offset, yaw) for i in lifts
                       if i == end or frames[i + 1].phase != frames[i].phase)
        # Keep an exceptional initial safety raise intact before approaching.
        approach = next((i for i in range(cycle_start, pre + 1)
                         if frames[i].phase.casefold().startswith("move above ")), cycle_start)
        if approach > cycle_start:
            anchors.append((approach - 1, prior_offset, prior_yaw))
        final_offset, final_yaw = lift_offset, yaw
        if knob:
            turn = next((i for i in range(close, end + 1) if frames[i].phase.startswith("Rotate knob")), end)
            final_offset = np.array((draw("contact", "x", _PRECISE_XY_SIGMA_M),
                                     draw("contact", "y", _PRECISE_XY_SIGMA_M),
                                     draw("contact", "z", _PRECISE_Z_SIGMA_M)))
            final_yaw = draw("contact", "yaw", yaw_sigma if has_yaw(turn, end) else 0.0)
            anchors.extend(((turn - 1, grasp_offset, yaw), (end, final_offset, final_yaw)))
        elif lowerings:
            lower_start = lowerings[0]
            final = frames[end]
            # The destination semantics take precedence over a mixed task name.
            strict = strict_placement("", final.phase + " " + frames[lower_start].phase)
            if not strict:
                strict = strict_placement(task, "") and "then" not in task.casefold()
            lower_phase = frames[lower_start].phase.casefold()
            free_release = not strict and not any(
                text in lower_phase for text in ("unified release", "press cloth")
            )
            if fixed_training:
                sigma_xy = _PRECISE_XY_SIGMA_M * (_FREE_RELEASE_SCALE if free_release else 1)
            else:
                sigma_xy = 0.0005 if strict else 0.005
            wiping = (frames[lower_start].phase.casefold().startswith("press cloth ")
                      and final.phase.casefold() == "wipe whiteboard")
            if wiping:
                # A lower/higher pinch changes the EE-to-cloth offset by dz.
                # Preserve that transform. Compression jitter is configurable;
                # the default zero jitter keeps the 2 mm contact target fixed.
                compression_delta = draw("contact", "compression_delta",
                    WIPE_COMPRESSION_JITTER_M / 2,
                    lower=-WIPE_COMPRESSION_JITTER_M, upper=WIPE_COMPRESSION_JITTER_M)
                if abs(compression_delta) > WIPE_COMPRESSION_JITTER_M:
                    raise ValueError("Cached whiteboard compression perturbation is out of range")
                final_z = dz - compression_delta
            else:
                # Lowering targets can sit on a support surface. A larger
                # vertical offset may lift the release, but cannot push below it.
                z_scale = _FREE_RELEASE_SCALE if fixed_training and free_release and wide_release_z else 1
                final_z = draw("placement", "z", contact_z_sigma * z_scale,
                               lower=-2 * contact_z_sigma if z_scale > 1 else -math.inf)
            final_offset = np.array((
                draw("placement", "x", sigma_xy),
                draw("placement", "y", sigma_xy),
                final_z,
            ))
            place_yaw_active = has_yaw(lift_end + 1, end)
            final_yaw = (draw("placement", "yaw", yaw_sigma)
                         if place_yaw_active else yaw)
            above_offset = np.array((*final_offset[:2], lift_offset[2]))
            anchors.extend(((lower_start - 1, above_offset, final_yaw),
                            (end, final_offset, final_yaw)))
            if wiping:
                # Finish the descent's perturbation AT first contact, not at
                # the end of the horizontal stroke. All later wipe frames
                # keep the same height and compression, without lift drift.
                lower_end = lower_start
                while lower_end < end and frames[lower_end + 1].phase == frames[lower_start].phase:
                    lower_end += 1
                anchors.append((lower_end, final_offset, final_yaw))
        else:
            anchors.append((end, final_offset, final_yaw))
        release_end = end
        while release_end + 1 < len(frames) and not frames[release_end + 1].gripper_closed:
            if not frames[release_end + 1].phase.casefold().startswith(("release", "hold", "settle")):
                break
            release_end += 1
        anchors.append((release_end, final_offset, final_yaw))
        # Coincident semantic endpoints (e.g. no close dwell) share one anchor.
        unique = {index: (offset, angle) for index, offset, angle in anchors}
        ordered = sorted(unique)
        for first, last in zip(ordered, ordered[1:]):
            p0 = initial_position if first < 0 else frames[first].position
            r0 = initial_rotation if first < 0 else frames[first].rotation
            distance = np.array([
                np.linalg.norm(frames[i].position - (p0 if i == first + 1 else frames[i - 1].position))
                + 0.05 * np.linalg.norm(rotation_vector(
                    frames[i].rotation @ (r0 if i == first + 1 else frames[i - 1].rotation).T))
                for i in range(first + 1, last + 1)
            ])
            progress = np.cumsum(distance)
            if progress.size and progress[-1] > 1e-12:
                progress /= progress[-1]
            else:
                progress = np.ones(last - first)
            offset0, yaw0 = unique[first]
            offset1, yaw1 = unique[last]
            for i, fraction in zip(range(first + 1, last + 1), progress):
                offset = offset0 + fraction * (offset1 - offset0)
                angle = yaw0 + fraction * (yaw1 - yaw0)
                frame = frames[i]
                result[i] = TaskFrame(
                    frame.position + offset,
                    rotation_matrix(np.array((0.0, 0.0, angle))) @ frame.rotation,
                    frame.gripper_closed, frame.phase,
                )
        cycle_start = release_end + 1
    return result
