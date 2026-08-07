"""Scene task registry and feedback-paced execution of generated skill plans."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ...geometry import (
    project_rotation_target,
    rotation_error_in_frame,
    rotation_matrix,
    rotation_vector,
)
from ...simulation.scenes import (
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
    OPEN_CYLINDRICAL_POT_LID_SCENE,
    OPEN_HANDLE_POT_LID_SCENE,
    CLOSE_CYLINDRICAL_POT_LID_SCENE,
    CLOSE_HANDLE_POT_LID_SCENE,
    SceneManager,
)
from ...simulation.robot import RobotHandles
from ..catalog import (
    ADJUST_BOTTLE_TASK,
    BALL_TO_PLATE_TASK,
    BALL_PLATE_THEN_BLOCK_PAPER_TASK,
    BLOCK_TO_PLATE_TASK,
    CUBE_TO_PLATE_TASK,
    CLICK_BELL_TASK,
    CYLINDER_TO_PLATE_TASK,
    FRUIT_RECEPTACLE_TASKS,
    BANANA_PLATE_THEN_PEAR_BOWL_TASK,
    INSERT_OBJECT_TASK,
    PLACE_OBJECT_ON_PAPER_TASK,
    PRESS_BUTTON_TASK,
    PRESS_POWER_STRIP_TASK,
    ROTATE_KNOB_TASK,
    STACK_COLORED_BLOCKS_TASK,
    CLOSE_CYLINDRICAL_POT_LID_TASK,
    CLOSE_HANDLE_POT_LID_TASK,
    OPEN_CYLINDRICAL_POT_LID_TASK,
    OPEN_HANDLE_POT_LID_TASK,
    POT_LID_TASKS,
    pot_lid_task_spec,
)
from .adjust_bottle import StandFallenBottle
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
from .types import MotionLimits, TaskAction, TaskCommand, TaskFrame


def compile_task_actions(
    frames: tuple[TaskFrame, ...] | list[TaskFrame],
    initial_position: np.ndarray,
    initial_rotation: np.ndarray,
    rotation_in_base: bool = False,
) -> list[TaskAction]:
    """Offline-convert absolute Cartesian frames into exact 6+1 actions.

    The default rotational increment is tool-frame (right multiplication).
    Tasks such as Rotate Knob can request a base-frame increment (left
    multiplication) without changing the absolute ``TaskFrame`` contract.
    """
    previous_position = np.asarray(initial_position, dtype=float).copy()
    previous_rotation = np.asarray(initial_rotation, dtype=float).copy()
    actions: list[TaskAction] = []
    for frame in frames:
        rotation_delta = (
            frame.rotation @ previous_rotation.T
            if rotation_in_base
            else previous_rotation.T @ frame.rotation
        )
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
            rotation_in_base,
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
        "Click Bell": (CLICK_BELL_TASK,),
        "Press Button": (PRESS_BUTTON_TASK,),
        "Press Power Strip": (PRESS_POWER_STRIP_TASK,),
        "Insert Object": (INSERT_OBJECT_TASK,),
        "Fruit Receptacles": FRUIT_RECEPTACLE_TASKS,
        "Paper Placement": (PLACE_OBJECT_ON_PAPER_TASK,),
        "Ball + Paper Placement": (BALL_PLATE_THEN_BLOCK_PAPER_TASK,),
        "Color Block Stack": (STACK_COLORED_BLOCKS_TASK,),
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
        OPEN_CYLINDRICAL_POT_LID_SCENE: (OPEN_CYLINDRICAL_POT_LID_TASK,),
        OPEN_HANDLE_POT_LID_SCENE: (OPEN_HANDLE_POT_LID_TASK,),
        CLOSE_CYLINDRICAL_POT_LID_SCENE: (CLOSE_CYLINDRICAL_POT_LID_TASK,),
        CLOSE_HANDLE_POT_LID_SCENE: (CLOSE_HANDLE_POT_LID_TASK,),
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
        self.rotation_in_base = False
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
        self.rotation_in_base = False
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
        self.rotation_in_base = task_name == ROTATE_KNOB_TASK
        mujoco.mj_forward(self.model, data)

        # The first standardized task is deliberately only a composition of
        # the two skills that are currently needed.  Additional object rules
        # are added only when a later task requires them.
        motion_limits = self._LIMITS
        if scene_name == "Adjust Bottle":
            assert task_name == ADJUST_BOTTLE_TASK
            if self.handles is None:
                raise RuntimeError("Adjust Bottle requires explicit robot handles")
            self.frames = list(StandFallenBottle(
                self.model, self.handles,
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
        if task_name in FRUIT_RECEPTACLE_TASKS:
            if self.handles is None:
                raise RuntimeError(
                    "Fruit Receptacles requires explicit robot handles",
                )
            planner = (
                PlaceFruitSequence(self.model, self.handles)
                if task_name == BANANA_PLATE_THEN_PEAR_BOWL_TASK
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
        if task_name == PLACE_OBJECT_ON_PAPER_TASK:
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
            self.frames = list(PlaceBallThenBlockOnPaper(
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
        if task_name == STACK_COLORED_BLOCKS_TASK:
            if self.handles is None:
                raise RuntimeError(
                    "Color Block Stack requires explicit robot handles",
                )
            self.frames = list(StackColoredBlocks(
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
        }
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
            elif scene_name == GEOMETRY_PLATE_CYLINDER_LYING_SCENE:
                if self.handles is None:
                    raise RuntimeError("Lying cylinder task requires explicit robot handles")
                pick = PlaceBlockOnPaper(
                    self.model, self.handles, object_label="cylinder",
                )._pick_cylinder(
                    data, object_body, object_geom,
                    current_position, current_rotation, motion_limits,
                    upright=False,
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
        place = PlaceOnPlate(
            self.model,
            body_name="teleop_plate",
            bottom_geom_name="teleop_plate_bottom",
            top_geom_name="teleop_plate_top",
            obstacle_body_names=SceneManager.body_names(scene_name),
            approach_clearance_m=self._PLATE_TRANSFER_CLEARANCE_M,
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
        """Drop the opening dwell and compile tool-frame 6+1 actions."""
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
        self.actions = compile_task_actions(
            self.frames, initial_position, initial_rotation,
            rotation_in_base=self.rotation_in_base,
        )

    def command(
        self,
        actual_position: np.ndarray,
        actual_rotation: np.ndarray,
        active_dofs: np.ndarray | None = None,
        tolerance_rotation: np.ndarray | None = None,
    ) -> TaskCommand | None:
        if not self.active or not self.frames:
            return None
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

        frame = self.frames[self.index]
        self.index += 1
        if self.index >= len(self.frames):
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
        action = self.actions[self.index]
        self.index += 1
        self._last_gripper_closed = action.gripper_closed
        if self.index >= len(self.actions):
            self.active = False
            self.status = "Preset task: completed"
        else:
            next_action = self.actions[self.index]
            self.status = (
                f"Preset task: running {self.index + 1}/{len(self.actions)}"
                f" - {next_action.phase}"
            )
        return TaskAction(
            action.value, action.phase, self.status, action.rotation_in_base,
        )

    def peek_trajectory_actions(
        self, limit: int = 10,
    ) -> tuple[TaskAction, ...]:
        """Read future 10 Hz actions without advancing the live trajectory."""
        if limit <= 0 or not self.active or not self.actions:
            return ()
        return tuple(self.actions[self.index:self.index + limit])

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
            if index >= len(self.actions):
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
                    self.rotation_in_base,
                ))
                continue
            consumed = list(
                self.actions[index:min(index + steps, len(self.actions))]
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
                self.rotation_in_base,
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
            rotation = (
                delta @ rotation
                if action.rotation_in_base
                else rotation @ delta
            )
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
                self.rotation_in_base,
            )

        consumed: list[TaskAction] = []
        while len(consumed) < steps and self.active:
            action = self.trajectory_action()
            assert action is not None
            consumed.append(action)
        self._trajectory_credit -= len(consumed)
        if not consumed:
            return None
        return TaskAction(
            self._merge_actions(consumed),
            consumed[-1].phase,
            self.status,
            self.rotation_in_base,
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
