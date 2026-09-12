"""Scene task registry and feedback-paced execution of generated skill plans."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

import mujoco
import numpy as np

from ...geometry import (
    project_rotation_target,
    rotation_error_in_frame,
    rotation_matrix,
    rotation_vector,
)
from ...simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE,
    ADJUST_RECTANGULAR_BOTTLE_SCENE,
    BOX_TO_NARROW_BOX_SCENE,
    CYLINDER_TO_NARROW_BOX_SCENE,
    GEOMETRY_PLATE_BALL_SCENE,
    GEOMETRY_PLATE_BOX_LYING_SCENE,
    GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
    GEOMETRY_PLATE_CUBE_SCENE,
    GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
    GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
    GEOMETRY_REGION_BOX_LYING_SCENE,
    GEOMETRY_REGION_BOX_UPRIGHT_SCENE,
    GEOMETRY_REGION_CUBE_SCENE,
    GEOMETRY_REGION_CYLINDER_LYING_SCENE,
    GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE,
    TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE,
    OPEN_CYLINDRICAL_POT_LID_SCENE,
    OPEN_HANDLE_POT_LID_SCENE,
    CLOSE_CYLINDRICAL_POT_LID_SCENE,
    CLOSE_HANDLE_POT_LID_SCENE,
    ROUND_HANDLE_POT_PEAR_SCENE,
    SceneManager,
)
from ...simulation.robot import RobotHandles, ee_pose
from ..catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    BLOCK_TO_PLATE_TASK,
    BOX_TO_NARROW_BOX_TASK,
    CUBE_TO_PLATE_TASK,
    CLICK_BELL_TASK,
    CYLINDER_TO_PLATE_TASK,
    CYLINDER_TO_NARROW_BOX_TASK,
    FRUIT_RECEPTACLE_TASKS,
    FRUIT_TRAY_SEQUENCE_TASK_SPECS,
    INSERT_OBJECT_TASK,
    LYING_BOX_TO_PLATE_TASK,
    LYING_BOX_TO_REGION_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    PRESS_BUTTON_TASK,
    PRESS_POWER_STRIP_TASK,
    ROTATE_KNOB_TASK,
    COLOR_BLOCK_STACK_TASKS,
    CLOSE_CYLINDRICAL_POT_LID_TASK,
    CLOSE_HANDLE_POT_LID_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK,
    POT_LID_TASKS,
    pot_lid_task_spec,
    ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
)
from .adjust_bottle import StandFallenBottle
from .cylinder_narrow_box import PlaceBoxInNarrowBox, PlaceCylinderInNarrowBox
from .insert_object import InsertObject
from .fruit_receptacles import PlaceFruit, PlaceFruitSequence
from .ball_paper_sequence import PlaceBallThenBlockOnPaper
from .paper_placement import PlaceBlockOnPaper
from .rotate_knob import RotateKnobClockwise
from .color_block_stack import StackColoredBlocks
from .pick_place import (
    PickBox,
    PickCylinder,
    PickSphere,
    PlaceOnPlate,
    gripper_vertical_envelope,
)
from .press_device import PressDevice
from .pot_lid import ManipulatePotLid
from .pot_fruit_sequence import RoundHandlePotPearSequence
from .types import MotionLimits, TaskAction, TaskCommand, TaskFrame


@lru_cache(maxsize=1)
def _training_runtime_tasks() -> frozenset[tuple[str, str]]:
    """Return curated runtime scene/task pairs without an import cycle."""
    from ...data.task_sets import training_tasks

    return frozenset(
        (scene.runtime_scene, task.runtime_task)
        for scene, task in training_tasks()
    )


def _end_after_final_release(frames: list[TaskFrame]) -> list[TaskFrame]:
    """Keep the final opening phase and remove all later trajectory frames."""
    release_starts = [
        index
        for index in range(1, len(frames))
        if frames[index - 1].gripper_closed
        and not frames[index].gripper_closed
    ]
    if not release_starts:
        return frames
    start = release_starts[-1]
    release_phase = frames[start].phase
    end = start + 1
    while (
        end < len(frames)
        and not frames[end].gripper_closed
        and frames[end].phase == release_phase
    ):
        end += 1
    return frames[:end]


def compile_task_actions(
    frames: tuple[TaskFrame, ...] | list[TaskFrame],
    initial_position: np.ndarray,
    initial_rotation: np.ndarray,
) -> list[TaskAction]:
    """Offline-convert absolute frames into base-frame 6+1 increments."""
    previous_position = np.asarray(initial_position, dtype=float).copy()
    previous_rotation = np.asarray(initial_rotation, dtype=float).copy()
    actions: list[TaskAction] = []
    for frame in frames:
        rotation_delta = frame.rotation @ previous_rotation.T
        cartesian = np.concatenate((
            frame.position - previous_position,
            rotation_vector(rotation_delta),
        ))
        actions.append(TaskAction(
            np.concatenate((
                cartesian,
                np.array((1.0 if frame.gripper_closed else -1.0,)),
            )),
            frame.phase,
            "",
        ))
        previous_position = frame.position.copy()
        previous_rotation = frame.rotation.copy()
    return actions


class PresetTaskExecutor:
    """Build the selected skill sequence and stream its 10 Hz commands."""

    _PICK_SPECS = {
        BLOCK_TO_PLATE_TASK: (PickBox, "teleop_tall_block", "teleop_tall_block_geom"),
        CUBE_TO_PLATE_TASK: (PickBox, "teleop_cube", "teleop_cube_geom"),
        BALL_TO_PLATE_TASK: (PickSphere, "teleop_ball", "teleop_ball_geom"),
        CYLINDER_TO_PLATE_TASK: (PickCylinder, "teleop_cylinder", "teleop_cylinder_geom"),
    }
    TASKS_BY_SCENE = {
        "Blocks": tuple(_PICK_SPECS),
        "Adjust Bottle": (ADJUST_BOTTLE_TASK,),
        ADJUST_CYLINDRICAL_BOTTLE_SCENE: (ADJUST_BOTTLE_TASK,),
        ADJUST_RECTANGULAR_BOTTLE_SCENE: (ADJUST_BOTTLE_TASK,),
        "Click Bell": (CLICK_BELL_TASK,),
        "Press Button": (PRESS_BUTTON_TASK,),
        "Press Power Strip": (PRESS_POWER_STRIP_TASK,),
        "Insert Object": (INSERT_OBJECT_TASK,),
        CYLINDER_TO_NARROW_BOX_SCENE: (CYLINDER_TO_NARROW_BOX_TASK,),
        BOX_TO_NARROW_BOX_SCENE: (BOX_TO_NARROW_BOX_TASK,),
        "Fruit Receptacles": FRUIT_RECEPTACLE_TASKS,
        "Paper Placement": (PLACE_OBJECT_ON_PAPER_TASK,),
        "Ball + Paper Placement": (BALL_PLATE_THEN_BLOCK_PAPER_TASK,),
        "Color Block Stack": COLOR_BLOCK_STACK_TASKS,
        "Rotate Knob": (ROTATE_KNOB_TASK,),
        "Open Pot Lid": (
            OPEN_CYLINDRICAL_POT_LID_TASK,
            OPEN_HANDLE_POT_LID_TASK,
        ),
        "Close Pot Lid": (
            CLOSE_CYLINDRICAL_POT_LID_TASK,
            CLOSE_HANDLE_POT_LID_TASK,
        ),
        GEOMETRY_PLATE_BOX_UPRIGHT_SCENE: (BLOCK_TO_PLATE_TASK,),
        GEOMETRY_PLATE_BOX_LYING_SCENE: (BLOCK_TO_PLATE_TASK,),
        GEOMETRY_PLATE_CUBE_SCENE: (CUBE_TO_PLATE_TASK,),
        GEOMETRY_PLATE_BALL_SCENE: (BALL_TO_PLATE_TASK,),
        GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE: (CYLINDER_TO_PLATE_TASK,),
        GEOMETRY_PLATE_CYLINDER_LYING_SCENE: (CYLINDER_TO_PLATE_TASK,),
        GEOMETRY_REGION_BOX_UPRIGHT_SCENE: (PLACE_OBJECT_ON_PAPER_TASK,),
        GEOMETRY_REGION_BOX_LYING_SCENE: (PLACE_OBJECT_ON_PAPER_TASK,),
        GEOMETRY_REGION_CUBE_SCENE: (PLACE_OBJECT_ON_PAPER_TASK,),
        GEOMETRY_REGION_CYLINDER_UPRIGHT_SCENE: (PLACE_OBJECT_ON_PAPER_TASK,),
        GEOMETRY_REGION_CYLINDER_LYING_SCENE: (PLACE_OBJECT_ON_PAPER_TASK,),
        TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE: (
            LYING_BOX_TO_PLATE_TASK,
            LYING_BOX_TO_REGION_TASK,
        ),
        OPEN_CYLINDRICAL_POT_LID_SCENE: (OPEN_CYLINDRICAL_POT_LID_TASK,),
        OPEN_HANDLE_POT_LID_SCENE: (OPEN_HANDLE_POT_LID_TASK,),
        CLOSE_CYLINDRICAL_POT_LID_SCENE: (CLOSE_CYLINDRICAL_POT_LID_TASK,),
        CLOSE_HANDLE_POT_LID_SCENE: (CLOSE_HANDLE_POT_LID_TASK,),
        ROUND_HANDLE_POT_PEAR_SCENE: (
            ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,
        ),
    }
    _PRESS_SPECS = {
        CLICK_BELL_TASK: ("click_bell_", "bell"),
        PRESS_BUTTON_TASK: ("press_button_", "button"),
        PRESS_POWER_STRIP_TASK: ("power_strip_", "power strip button"),
    }
    _LIMITS = MotionLimits(linear_speed_m_s=0.150, angular_speed_rad_s=math.radians(45.0))
    _POSITION_GATE = 0.018
    _ROTATION_GATE = math.radians(12.0)
    _MAX_GATE_TICKS = 6
    _PLATE_TRANSFER_CLEARANCE_M = 0.040

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles | None = None) -> None:
        self.model = model
        self.handles = handles
        self.gripper_envelope = gripper_vertical_envelope(model, handles)
        self.frames: list[TaskFrame] = []
        self.actions: list[TaskAction] = []
        self.index = 0
        self._gate_ticks = 0
        self._trajectory_credit = 0.0
        self._last_trajectory_command: TaskCommand | None = None
        self._last_gripper_closed = False
        self._end_at_release = False
        self._deferred_replanner: Callable[
            [np.ndarray, np.ndarray], tuple[TaskFrame, ...]
        ] | None = None
        self._deferred_replan_index: int | None = None
        self._awaiting_deferred_replan = False
        self.dynamic_replan_count = 0
        self.last_planning_stats: dict[str, object] = {}
        self._live_data: mujoco.MjData | None = None
        self.active = False
        self.status = "Preset task: idle"

    @classmethod
    def task_names(cls, scene_name: str) -> tuple[str, ...]:
        return cls.TASKS_BY_SCENE.get(scene_name, ())

    def cancel(self, reason: str = "cancelled") -> None:
        self.frames.clear()
        self.actions.clear()
        self.index = 0
        self._gate_ticks = 0
        self._trajectory_credit = 0.0
        self._last_trajectory_command = None
        self._last_gripper_closed = False
        self._end_at_release = False
        self._deferred_replanner = None
        self._deferred_replan_index = None
        self._awaiting_deferred_replan = False
        self.dynamic_replan_count = 0
        self.last_planning_stats = {}
        self._live_data = None
        self.active = False
        self.status = f"Preset task: {reason}"

    def start(
        self,
        task_name: str,
        scene_name: str,
        data: mujoco.MjData,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
    ) -> None:
        if task_name not in self.TASKS_BY_SCENE.get(scene_name, ()):
            raise ValueError("The selected preset task is not available in this scene.")
        self._deferred_replanner = None
        self._deferred_replan_index = None
        self._awaiting_deferred_replan = False
        self.dynamic_replan_count = 0
        self.last_planning_stats = {}
        self._live_data = data
        self._end_at_release = (
            scene_name, task_name,
        ) in _training_runtime_tasks()
        mujoco.mj_forward(self.model, data)

        # The first standardized task is deliberately only a composition of
        # the two skills that are currently needed.  Additional object rules
        # are added only when a later task requires them.
        motion_limits = self._LIMITS
        if scene_name in (
            "Adjust Bottle",
            ADJUST_CYLINDRICAL_BOTTLE_SCENE,
            ADJUST_RECTANGULAR_BOTTLE_SCENE,
        ):
            assert task_name == ADJUST_BOTTLE_TASK
            if self.handles is None:
                raise RuntimeError("Adjust Bottle requires explicit robot handles")
            bottle_planner = StandFallenBottle(
                self.model, self.handles,
            )
            self.frames = list(bottle_planner.plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self.last_planning_stats = dict(bottle_planner.last_planning_stats)
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name in self._PRESS_SPECS:
            if self.handles is None:
                raise RuntimeError(
                    f"{scene_name} requires explicit robot handles",
                )
            root_prefix, label = self._PRESS_SPECS[task_name]
            self.frames = list(PressDevice(
                self.model,
                self.handles,
                root_prefix=root_prefix,
                label=label,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name == INSERT_OBJECT_TASK:
            if self.handles is None:
                raise RuntimeError(
                    "Insert Object requires explicit robot handles",
                )
            self.frames = list(InsertObject(
                self.model,
                self.handles,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name in (
            CYLINDER_TO_NARROW_BOX_TASK,
            BOX_TO_NARROW_BOX_TASK,
        ):
            if self.handles is None:
                raise RuntimeError(
                    f"{scene_name} requires explicit robot handles",
                )
            planner_type = (
                PlaceCylinderInNarrowBox
                if task_name == CYLINDER_TO_NARROW_BOX_TASK
                else PlaceBoxInNarrowBox
            )
            self.frames = list(planner_type(
                self.model,
                self.handles,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name in FRUIT_RECEPTACLE_TASKS:
            if self.handles is None:
                raise RuntimeError(
                    "Fruit Receptacles requires explicit robot handles",
                )
            planner = (
                PlaceFruitSequence(self.model, self.handles, task_name)
                if task_name in FRUIT_TRAY_SEQUENCE_TASK_SPECS
                else PlaceFruit(self.model, self.handles, task_name)
            )
            self.frames = list(planner.plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name in (
            PLACE_OBJECT_ON_PAPER_TASK,
            LYING_BOX_TO_REGION_TASK,
        ):
            if self.handles is None:
                raise RuntimeError(
                    "Paper Placement requires explicit robot handles",
                )
            self.frames = list(PlaceBlockOnPaper(
                self.model,
                self.handles,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name == BALL_PLATE_THEN_BLOCK_PAPER_TASK:
            if self.handles is None:
                raise RuntimeError(
                    "Ball + Paper Placement requires explicit robot handles",
                )
            planner = PlaceBallThenBlockOnPaper(
                self.model, self.handles,
            )
            first_subtask = planner.plan_first_subtask(
                data,
                current_position,
                current_rotation,
                motion_limits,
            )
            second_preview = planner.plan_second_subtask(
                data,
                first_subtask[-1].position,
                first_subtask[-1].rotation,
                motion_limits,
            )
            self.frames = [*first_subtask, *second_preview]
            self._compile_actions(current_position, current_rotation)
            self._deferred_replan_index = next(
                index
                for index, frame in enumerate(self.frames)
                if frame is second_preview[0]
            )
            self._deferred_replanner = lambda position, rotation: (
                planner.plan_second_subtask(
                    data, position, rotation, motion_limits,
                )
            )
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name == ROTATE_KNOB_TASK:
            if self.handles is None:
                raise RuntimeError(
                    "Rotate Knob requires explicit robot handles",
                )
            self.frames = list(RotateKnobClockwise(
                self.model,
                self.handles,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name in COLOR_BLOCK_STACK_TASKS:
            if self.handles is None:
                raise RuntimeError(
                    "Color Block Stack requires explicit robot handles",
                )
            self.frames = list(StackColoredBlocks(
                self.model,
                self.handles,
                task_name,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name == ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK:
            if self.handles is None:
                raise RuntimeError(
                    "Round-handle pot sequence requires explicit robot handles",
                )
            planner = RoundHandlePotPearSequence(self.model, self.handles)
            first_subtask = planner.plan_first_subtask(
                data,
                current_position,
                current_rotation,
                motion_limits,
            )
            preview_data = planner.preview_data_after_lid_release(data)
            remaining_preview = planner.plan_remaining_subtasks(
                preview_data,
                first_subtask[-1].position,
                first_subtask[-1].rotation,
                motion_limits,
            )
            self.frames = [*first_subtask, *remaining_preview]
            self._compile_actions(current_position, current_rotation)
            self._deferred_replan_index = next(
                index
                for index, frame in enumerate(self.frames)
                if frame is remaining_preview[0]
            )
            self._deferred_replanner = lambda position, rotation: (
                planner.plan_remaining_subtasks(
                    data, position, rotation, motion_limits,
                )
            )
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        if task_name in POT_LID_TASKS:
            if self.handles is None:
                raise RuntimeError(f"{scene_name} requires explicit robot handles")
            lid_kind, close_pot = pot_lid_task_spec(task_name)
            self.frames = list(ManipulatePotLid(
                self.model,
                self.handles,
                close_pot=close_pot,
                expected_kind=lid_kind,
            ).plan(
                data,
                current_position,
                current_rotation,
                motion_limits,
            ))
            self._compile_actions(current_position, current_rotation)
            self.index = 0
            self._gate_ticks = 0
            self._trajectory_credit = 0.0
            self._last_trajectory_command = None
            self._last_gripper_closed = False
            self.active = True
            self.status = (
                f"Preset task: running 1/{len(self.frames)}"
                f" - {self.frames[0].phase}"
            )
            return
        geometry_plate_scenes = {
            GEOMETRY_PLATE_BOX_UPRIGHT_SCENE,
            GEOMETRY_PLATE_BOX_LYING_SCENE,
            GEOMETRY_PLATE_CUBE_SCENE,
            GEOMETRY_PLATE_BALL_SCENE,
            GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE,
            GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
            TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE,
        }
        place = None
        if scene_name in geometry_plate_scenes:
            active_objects = tuple(
                name for name in SceneManager.body_names(scene_name)
                if name.startswith("paper_object_")
                and mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, name,
                ) >= 0
                and np.any(self.model.geom_contype[np.flatnonzero(
                    self.model.geom_bodyid == mujoco.mj_name2id(
                        self.model, mujoco.mjtObj.mjOBJ_BODY, name,
                    )
                )] != 0)
            )
            if len(active_objects) != 1:
                raise RuntimeError(
                    f"Expected one active geometry object, found {active_objects}",
                )
            object_body = active_objects[0]
            object_geom = f"{object_body}_geom"
            if scene_name == GEOMETRY_PLATE_BALL_SCENE:
                pick_type = PickSphere
                pick = pick_type(
                    self.model, body_name=object_body, geom_name=object_geom,
                    lift_clearance_m=self._PLATE_TRANSFER_CLEARANCE_M,
                    gripper_envelope=self.gripper_envelope,
                ).plan(data, current_position, current_rotation, motion_limits)
            elif scene_name in (
                GEOMETRY_PLATE_BOX_LYING_SCENE,
                GEOMETRY_PLATE_CYLINDER_LYING_SCENE,
                TOLERANCE_DISCRIMINATION_BOX_LYING_SCENE,
            ):
                if self.handles is None:
                    raise RuntimeError("Lying-object task requires explicit robot handles")
                object_kind = (
                    "cylinder"
                    if scene_name == GEOMETRY_PLATE_CYLINDER_LYING_SCENE
                    else "box"
                )
                selector = PlaceBlockOnPaper(
                    self.model, self.handles, object_label=object_kind,
                )
                picks = selector._lying_pick_candidates(
                    data,
                    object_body,
                    object_geom,
                    object_kind,
                    current_position,
                    current_rotation,
                    motion_limits,
                )
                plate_planner = PlaceOnPlate(
                    self.model,
                    body_name="tray_khaki_medium",
                    bottom_geom_name="tray_khaki_medium_bottom",
                    top_geom_name="tray_khaki_medium_bottom",
                    obstacle_body_names=SceneManager.body_names(scene_name),
                    approach_clearance_m=self._PLATE_TRANSFER_CLEARANCE_M,
                    interior_site_name="tray_khaki_medium_interior_site",
                    receptacle_label="tray",
                )
                pick, place = selector.select_lying_pick_for_suffix(
                    data,
                    picks,
                    lambda candidate: plate_planner.plan(
                        data, candidate, motion_limits,
                    ),
                )
            else:
                pick_type = (
                    PickCylinder
                    if scene_name == GEOMETRY_PLATE_CYLINDER_UPRIGHT_SCENE
                    else PickBox
                )
                pick = pick_type(
                    self.model,
                    body_name=object_body,
                    geom_name=object_geom,
                    lift_clearance_m=self._PLATE_TRANSFER_CLEARANCE_M,
                    gripper_envelope=self.gripper_envelope,
                    **(
                        {"object_label": "cube"}
                        if scene_name == GEOMETRY_PLATE_CUBE_SCENE else {}
                    ),
                ).plan(data, current_position, current_rotation, motion_limits)
        else:
            pick_type, object_body, object_geom = self._PICK_SPECS[task_name]
            pick = pick_type(
                self.model,
                body_name=object_body,
                geom_name=object_geom,
                lift_clearance_m=self._PLATE_TRANSFER_CLEARANCE_M,
                gripper_envelope=self.gripper_envelope,
                **({"object_label": "cube"} if task_name == CUBE_TO_PLATE_TASK else {}),
            ).plan(
                data, current_position, current_rotation, motion_limits,
            )
        if place is None:
            geometry_destination = scene_name in geometry_plate_scenes
            place = PlaceOnPlate(
                self.model,
                body_name=(
                    "tray_khaki_medium" if geometry_destination
                    else "teleop_plate"
                ),
                bottom_geom_name=(
                    "tray_khaki_medium_bottom" if geometry_destination
                    else "teleop_plate_bottom"
                ),
                top_geom_name=(
                    "tray_khaki_medium_bottom" if geometry_destination
                    else "teleop_plate_top"
                ),
                obstacle_body_names=SceneManager.body_names(scene_name),
                approach_clearance_m=self._PLATE_TRANSFER_CLEARANCE_M,
                interior_site_name=(
                    "tray_khaki_medium_interior_site"
                    if geometry_destination else None
                ),
                receptacle_label=(
                    "tray" if geometry_destination else "plate"
                ),
            ).plan(
                data, pick, motion_limits,
            )
        self.frames = [*pick.frames, *place]
        self._compile_actions(current_position, current_rotation)
        self.index = 0
        self._gate_ticks = 0
        self._trajectory_credit = 0.0
        self._last_trajectory_command = None
        self._last_gripper_closed = False
        self.active = True
        self.status = f"Preset task: running 1/{len(self.frames)} - {self.frames[0].phase}"

    def _compile_actions(
        self,
        initial_position: np.ndarray,
        initial_rotation: np.ndarray,
    ) -> None:
        """Drop the opening dwell and compile base-frame 6+1 actions."""
        initial_position = np.asarray(initial_position, dtype=float)
        initial_rotation = np.asarray(initial_rotation, dtype=float)
        while self.frames:
            frame = self.frames[0]
            stationary = (
                np.linalg.norm(frame.position - initial_position) <= 1e-12
                and np.linalg.norm(
                    rotation_vector(initial_rotation.T @ frame.rotation),
                ) <= 1e-12
            )
            if frame.gripper_closed or not stationary:
                break
            self.frames.pop(0)
        if not self.frames:
            raise RuntimeError("Preset task contains no motion after its opening dwell")
        if self._end_at_release:
            self.frames = _end_after_final_release(self.frames)
        self.actions = compile_task_actions(
            self.frames, initial_position, initial_rotation,
        )

    def _activate_deferred_replan(
        self,
        current_position: np.ndarray | None = None,
        current_rotation: np.ndarray | None = None,
    ) -> None:
        if not self._awaiting_deferred_replan:
            return
        replanner = self._deferred_replanner
        if replanner is None:
            raise RuntimeError("Deferred task replanner is unavailable")
        if current_position is None or current_rotation is None:
            if self.handles is None:
                raise RuntimeError("Deferred replanning requires robot handles")
            if self._live_data is None:
                raise RuntimeError("Deferred replanning requires live data")
            current_position, current_rotation = ee_pose(
                self._live_data, self.handles,
            )
        live_position = np.asarray(current_position, dtype=float)
        live_rotation = np.asarray(current_rotation, dtype=float)
        self.frames = list(replanner(live_position, live_rotation))
        self._deferred_replanner = None
        self._deferred_replan_index = None
        self._awaiting_deferred_replan = False
        # Released rotational axes may leave subtask 1 away from its nominal
        # endpoint.  Compile the new increments from that same measured pose
        # used by the replanner.  Anchoring them to the old nominal endpoint
        # would apply the released offset a second time and prevent the cube's
        # constrained pre-grasp axes from returning to their planned pose.
        self._compile_actions(live_position, live_rotation)
        self.index = 0
        self._gate_ticks = 0
        self._last_trajectory_command = None
        self.active = True
        self.dynamic_replan_count += 1

    @property
    def deferred_replan_index(self) -> int | None:
        """Index where the preview ends and live subtask planning must begin."""
        return self._deferred_replan_index

    def replan_deferred_subtask(
        self,
        current_position: np.ndarray,
        current_rotation: np.ndarray,
    ) -> tuple[TaskFrame, ...]:
        """Replace the preview suffix using the measured handoff pose.

        Offline consumers such as counterfactual rollout do not advance this
        executor through :meth:`trajectory_action`, so they need one explicit
        entry point that preserves the exact same deferred replanner as UI.
        """
        if self._deferred_replanner is None:
            raise RuntimeError("Deferred task replanner is unavailable")
        self._awaiting_deferred_replan = True
        self._activate_deferred_replan(current_position, current_rotation)
        return tuple(self.frames)

    def command(
        self,
        actual_position: np.ndarray,
        actual_rotation: np.ndarray,
        active_dofs: np.ndarray | None = None,
        tolerance_rotation: np.ndarray | None = None,
    ) -> TaskCommand | None:
        if not self.active or not self.frames:
            return None
        if self._awaiting_deferred_replan:
            self._activate_deferred_replan(
                actual_position, actual_rotation,
            )
        constrained = np.ones(6, dtype=bool) if active_dofs is None else np.asarray(active_dofs, dtype=bool)
        if constrained.shape != (6,):
            raise ValueError("active_dofs must contain six Cartesian-axis flags")
        frame = self.frames[self.index]
        frame_rotation = frame.rotation if tolerance_rotation is None else project_rotation_target(frame.rotation, tolerance_rotation, constrained[3:])
        position_error = float(np.linalg.norm((frame.position - actual_position)[constrained[:3]]))
        if tolerance_rotation is None:
            rotation_components = rotation_vector(frame_rotation.T @ actual_rotation)
        else:
            rotation_components = rotation_error_in_frame(actual_rotation, frame_rotation, tolerance_rotation)
        rotation_error = float(np.linalg.norm(rotation_components[constrained[3:]]))
        reached = position_error <= self._POSITION_GATE and rotation_error <= self._ROTATION_GATE
        self._gate_ticks += 1
        if reached or self._gate_ticks >= self._MAX_GATE_TICKS:
            self.index += 1
            self._gate_ticks = 0
            if (
                self._deferred_replan_index is not None
                and self.index >= self._deferred_replan_index
            ):
                self._awaiting_deferred_replan = True
                self.status = "Preset task: replanning subtask 2"
                return TaskCommand(
                    frame.position.copy(), frame_rotation.copy(),
                    frame.gripper_closed, self.status,
                )
            if self.index >= len(self.frames):
                self.active = False
                self.status = "Preset task: completed"
                return TaskCommand(frame.position.copy(), frame_rotation.copy(), frame.gripper_closed, self.status)
            frame = self.frames[self.index]
            frame_rotation = frame.rotation if tolerance_rotation is None else project_rotation_target(frame.rotation, tolerance_rotation, constrained[3:])
        self.status = f"Preset task: running {self.index + 1}/{len(self.frames)} - {frame.phase}"
        return TaskCommand(frame.position.copy(), frame_rotation.copy(), frame.gripper_closed, self.status)

    def trajectory_command(self) -> TaskCommand | None:
        """Return exactly one precomputed 10 Hz trajectory frame.

        Unlike :meth:`command`, this path is deliberately independent of the
        measured robot state.  Dataset actions therefore describe the scripted
        expert trajectory rather than feedback-paced controller holds.
        """
        if not self.active or not self.frames:
            return None
        if self._awaiting_deferred_replan:
            self._activate_deferred_replan()

        frame = self.frames[self.index]
        self.index += 1
        if (
            self._deferred_replan_index is not None
            and self.index >= self._deferred_replan_index
        ):
            self._awaiting_deferred_replan = True
            self.status = "Preset task: replanning subtask 2"
        elif self.index >= len(self.frames):
            self.active = False
            self.status = "Preset task: completed"
        else:
            next_frame = self.frames[self.index]
            self.status = (
                f"Preset task: running {self.index + 1}/{len(self.frames)}"
                f" - {next_frame.phase}"
            )
        return TaskCommand(
            frame.position.copy(), frame.rotation.copy(),
            frame.gripper_closed, self.status,
        )

    def trajectory_action(self) -> TaskAction | None:
        """Return one precomputed 10 Hz 6+1 incremental action."""
        if not self.active or not self.actions:
            return None
        if self._awaiting_deferred_replan:
            self._activate_deferred_replan()
        action = self.actions[self.index]
        self.index += 1
        self._last_gripper_closed = action.gripper_closed
        if (
            self._deferred_replan_index is not None
            and self.index >= self._deferred_replan_index
        ):
            self._awaiting_deferred_replan = True
            self.status = "Preset task: replanning subtask 2"
        elif self.index >= len(self.actions):
            self.active = False
            self.status = "Preset task: completed"
        else:
            next_action = self.actions[self.index]
            self.status = (
                f"Preset task: running {self.index + 1}/{len(self.actions)}"
                f" - {next_action.phase}"
            )
        return TaskAction(
            action.value, action.phase, self.status,
        )

    def peek_trajectory_actions(
        self, limit: int = 10,
    ) -> tuple[TaskAction, ...]:
        """Read future 10 Hz actions without advancing the live trajectory."""
        if limit <= 0 or not self.active or not self.actions:
            return ()
        end = self.index + limit
        if self._deferred_replan_index is not None:
            end = min(end, self._deferred_replan_index)
        return tuple(self.actions[self.index:end])

    def peek_rate_scaled_trajectory_actions(
        self,
        speed_scale: float,
        limit: int = 10,
    ) -> tuple[TaskAction, ...]:
        """Preview future controller-tick actions without consuming them."""
        speed_scale = float(speed_scale)
        if (
            limit <= 0
            or not np.isfinite(speed_scale)
            or speed_scale <= 0.0
            or not self.active
            or not self.actions
        ):
            return ()
        index = self.index
        credit = self._trajectory_credit
        last_closed = self._last_gripper_closed
        preview: list[TaskAction] = []
        for _ in range(limit):
            if index >= len(self.actions) or (
                self._deferred_replan_index is not None
                and index >= self._deferred_replan_index
            ):
                break
            if index == 0:
                action = self.actions[index]
                index += 1
                last_closed = action.gripper_closed
                preview.append(action)
                continue
            credit += speed_scale
            steps = int(math.floor(credit + 1e-12))
            if steps <= 0:
                previous = self.actions[max(0, index - 1)]
                preview.append(TaskAction(
                    np.array((
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        1.0 if last_closed else -1.0,
                    )),
                    previous.phase,
                    "Preset task: preview",
                ))
                continue
            consumed = list(
                self.actions[index:min(
                    index + steps,
                    len(self.actions),
                    self._deferred_replan_index
                    if self._deferred_replan_index is not None
                    else len(self.actions),
                )]
            )
            if not consumed:
                break
            index += len(consumed)
            credit -= len(consumed)
            last_closed = consumed[-1].gripper_closed
            preview.append(TaskAction(
                self._merge_actions(consumed),
                consumed[-1].phase,
                "Preset task: preview",
            ))
        return tuple(preview)

    @staticmethod
    def _merge_actions(actions: list[TaskAction]) -> np.ndarray:
        translation = np.sum(
            [action.value[:3] for action in actions], axis=0,
        )
        rotation = np.eye(3)
        for action in actions:
            delta = rotation_matrix(action.value[3:6])
            rotation = delta @ rotation
        return np.concatenate((
            translation,
            rotation_vector(rotation),
            np.array((actions[-1].value[6],)),
        ))

    def rate_scaled_trajectory_action(
        self,
        speed_scale: float,
    ) -> TaskAction | None:
        """Stream the offline action plan using a fractional live clock."""
        speed_scale = float(speed_scale)
        if not np.isfinite(speed_scale) or speed_scale <= 0.0:
            raise ValueError("Trajectory speed scale must be positive and finite")
        if not self.active or not self.actions:
            return None

        if self.index == 0:
            return self.trajectory_action()

        self._trajectory_credit += speed_scale
        steps = int(math.floor(self._trajectory_credit + 1e-12))
        if steps <= 0:
            return TaskAction(
                np.array((
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    1.0 if self._last_gripper_closed else -1.0,
                )),
                self.actions[max(0, self.index - 1)].phase,
                self.status,
            )

        consumed: list[TaskAction] = []
        while len(consumed) < steps and self.active:
            action = self.trajectory_action()
            assert action is not None
            consumed.append(action)
            if self._awaiting_deferred_replan:
                break
        self._trajectory_credit -= len(consumed)
        if not consumed:
            return None
        return TaskAction(
            self._merge_actions(consumed),
            consumed[-1].phase,
            self.status,
        )

    def first_moving_trajectory_action(
        self,
        atol: float = 1e-12,
    ) -> TaskAction | None:
        """Skip leading pose holds and return the first moving 6+1 action."""
        while self.active:
            action = self.trajectory_action()
            assert action is not None
            if np.linalg.norm(action.value[:6]) > atol:
                return action
        return None

    def rate_scaled_trajectory_command(
        self,
        speed_scale: float,
    ) -> TaskCommand | None:
        """Stream the 10 Hz plan using a live dimensionless playback rate."""
        speed_scale = float(speed_scale)
        if not np.isfinite(speed_scale) or speed_scale <= 0.0:
            raise ValueError("Trajectory speed scale must be positive and finite")
        if not self.active or not self.frames:
            return None

        # Present frame zero exactly once. Later calls advance a fractional
        # trajectory clock, so runtime speed edits need no plan rebuild.
        if self._last_trajectory_command is None:
            command = self.trajectory_command()
            assert command is not None
            self._last_trajectory_command = command
            return command

        self._trajectory_credit += speed_scale
        steps = int(math.floor(self._trajectory_credit + 1e-12))
        if steps <= 0:
            command = self._last_trajectory_command
            return TaskCommand(
                command.position.copy(),
                command.rotation.copy(),
                command.gripper_closed,
                self.status,
            )

        consumed = 0
        command = self._last_trajectory_command
        while consumed < steps and self.active:
            next_command = self.trajectory_command()
            assert next_command is not None
            command = next_command
            consumed += 1
            if self._awaiting_deferred_replan:
                break
        self._trajectory_credit -= consumed
        self._last_trajectory_command = command
        return command

    def first_moving_trajectory_command(
        self,
        reference_position: np.ndarray,
        reference_rotation: np.ndarray,
        atol: float = 1e-12,
    ) -> TaskCommand | None:
        """Skip leading pose holds and return the first Cartesian motion."""
        while self.active:
            command = self.trajectory_command()
            assert command is not None
            translation = command.position - reference_position
            rotation = rotation_vector(reference_rotation.T @ command.rotation)
            if np.linalg.norm(translation) > atol or np.linalg.norm(rotation) > atol:
                return command
        return None


__all__ = (
    "compile_task_actions", "PresetTaskExecutor", "TaskAction",
    "TaskCommand", "TaskFrame",
)
