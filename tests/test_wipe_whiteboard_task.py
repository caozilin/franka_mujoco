"""Seeded ink geometry and physical-contact erasure for the whiteboard task."""

import json
import math
import sys

import mujoco
import numpy as np
import pytest

from tasktol.data.collector import CollectionConfig, _collect_episode
from tasktol.data.task_sets import resolve_training_task
from tasktol.config import WHITEBOARD_POINTS_PER_STROKE, WHITEBOARD_STROKES
from tasktol.tolerance.annotations import static_stage_rotation_masks
from tasktol.tolerance.context import resolve_task_tolerance_context
from tasktol.teleop import app as teleop_app
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import (
    configure_contact_solver, ee_pose, find_handles, set_gripper_fully_open, set_home,
)
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.simulation.preset_runtime import PresetSimulationBackend
from tasktol.control.joint_tracker import JointReferenceTracker
from tasktol.tasks.catalog import WIPE_WHITEBOARD_TASK
from tasktol.tasks.evaluation.wipe_whiteboard import WipeWhiteboardEvaluator
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.wipe_whiteboard import (
    WhiteboardWipeFeedback, WipeWhiteboard, WIPE_LOWERING_PHASE, WIPE_PHASE, WIPE_PRESS_PHASE,
    WIPE_RETURN_PHASE, _append_horizontal_turn, _choose_wipe_rotation,
)
from tasktol.geometry import axis_angle_matrix, rotation_vector
from tasktol.tasks.planning.types import MotionLimits, TaskAction
from tasktol.tasks.planning.pick_place import gripper_vertical_envelope
from tasktol.tasks.planning.perturbations import EpisodePerturbations, grasp_height_floor
from tasktol.tasks.registry import create_task_evaluator

SCENE = "Whiteboard"


def setup_scene():
    model = load_scene_model(SCENE)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    return model, data, manager


def ink(model):
    return np.array([
        model.geom(f"wipe_mark_{row}_{point:02d}").pos[:2].copy()
        for row in range(WHITEBOARD_STROKES)
        for point in range(WHITEBOARD_POINTS_PER_STROKE)
    ])


def test_board_eraser_dimensions_and_curated_registration():
    model, data, manager = setup_scene()
    evaluator = WipeWhiteboardEvaluator(model, data)
    assert len(evaluator.marks) == 122
    assert evaluator.result(False)["final_conditions"]["marks_remaining_by_stroke"] == (61, 61)
    assert tuple(model.geom("wipe_board_surface").size[:2] * 2) == (0.35, 0.5)
    assert tuple(model.geom("board_eraser_plastic").size[:2] * 2) == (0.04, 0.1)
    assert model.geom("board_eraser_plastic").size[2] * 2 == 0.015
    assert model.geom("board_eraser_cloth_center").size[2] * 2 == 0.007
    assert model.geom("board_eraser_cloth_left").size[2] * 2 == 0.0065
    assert model.geom("board_eraser_cloth_left").pos[0] - model.geom("board_eraser_cloth_left").size[0] == -0.020
    assert model.geom("board_eraser_cloth_right").pos[0] + model.geom("board_eraser_cloth_right").size[0] == 0.020
    assert data.body("board_eraser").xpos[1] - 0.05 > data.body("wipe_board").xpos[1] + 0.25
    assert model.geom("wipe_board_surface").friction[0] <= 0.15
    assert model.geom("board_eraser_cloth_center").friction[0] <= 0.10
    assert model.geom("board_eraser_plastic").friction[0] >= 2.0
    board = model.geom("wipe_board_surface")
    plastic = model.geom("board_eraser_plastic")
    cloth = model.geom("board_eraser_cloth_center")
    assert (board.contype, board.conaffinity) == (2, 2)
    assert (plastic.contype, plastic.conaffinity) == (1, 1)
    assert (cloth.contype, cloth.conaffinity) == (3, 3)
    assert not (board.contype & plastic.conaffinity
                or plastic.contype & board.conaffinity)
    assert board.contype & cloth.conaffinity
    scene, task = resolve_training_task("whiteboard", "wipe_whiteboard")
    assert scene.runtime_scene == SCENE
    assert task.runtime_task == WIPE_WHITEBOARD_TASK
    assert static_stage_rotation_masks(SCENE, WIPE_WHITEBOARD_TASK) == (
        (0, 1, 0), (0, 0, 1),
    )
    assert PresetTaskExecutor.task_names(SCENE) == (WIPE_WHITEBOARD_TASK,)


@pytest.mark.parametrize("robot_uid", ("panda", "xarm7", "ur5e"))
@pytest.mark.parametrize("seed", (-1, 19))
@pytest.mark.parametrize("candidate_index", range(4))
@pytest.mark.parametrize("settled", (False, True))
def test_eraser_grasp_has_side_contact_and_table_clearance(robot_uid, seed, candidate_index, settled):
    model = load_scene_model(SCENE, robot_uid)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    handles = find_handles(model, get_robot_spec(robot_uid))
    set_home(model, data, handles)
    ObjectLayoutRandomizer(model, manager).apply(data, seed)
    if settled:
        PresetSimulationBackend(model, data, handles).settle(0.2)
    executor = PresetTaskExecutor(model, handles)
    executor.start(WIPE_WHITEBOARD_TASK, SCENE, data, *ee_pose(data, handles),
                   episode_seed=seed, nominal_selection_enabled=False,
                   _nominal_candidate_index=candidate_index)
    grasp = next(f for f in executor.frames if f.phase == "Grip eraser")
    envelope = gripper_vertical_envelope(model, handles)
    finger_bottom = grasp.position[2] - envelope.closed_finger_bottom_z_offset_m
    finger_top = grasp.position[2] + envelope.contact_upper_above_ee_m
    plastic = data.geom("board_eraser_plastic").xpos[2]
    half_height = model.geom("board_eraser_plastic").size[2]
    overlap = min(finger_top, plastic + half_height) - max(finger_bottom, plastic - half_height)
    # Cloth compression and +/-2 mm semantic grasp-height noise must still
    # leave a useful pinch, rather than touching only the plastic top edge.
    assert overlap >= (0.012 if robot_uid == "panda" else 0.005)
    table_geom = int(model.body_geomadr[int(model.body("work_surface").id)])
    table_top = data.geom_xpos[table_geom, 2] + model.geom_size[table_geom, 2]
    lowest_finger = grasp.position[2] - max(envelope.open_finger_bottom_z_offset_m,
                                          envelope.closed_finger_bottom_z_offset_m)
    assert lowest_finger - table_top >= (0.0 if robot_uid == "panda" else 0.011) - 1e-9
    assert grasp.position[2] >= grasp_height_floor(model, data, handles)(grasp.rotation)
    if seed == -1 and robot_uid == "panda":
        assert finger_top == pytest.approx(plastic + half_height)
        assert overlap == pytest.approx(2. * half_height)
    if seed == -1 and not settled:
        # With 7 mm cloth, non-Panda fingers retain 9 mm side overlap
        # at the same conservative table clearance.
        assert overlap == pytest.approx(0.015 if robot_uid == "panda" else 0.009)
    if seed == -1:
        cloth_bottom = min(float(data.geom(name).xpos[2] - np.abs(
            data.geom(name).xmat.reshape(3, 3)[2]) @ model.geom(name).size)
            for name in ("board_eraser_cloth_center", "board_eraser_cloth_left", "board_eraser_cloth_right"))
        press = next(f for f in reversed(executor.frames) if f.phase == "Press cloth onto whiteboard")
        board_top = data.geom("wipe_board_surface").xpos[2] + model.geom("wipe_board_surface").size[2]
        expected_cloth_bottom = press.position[2] - (grasp.position[2] - cloth_bottom)
        assert expected_cloth_bottom == pytest.approx(board_top - 0.002)


def test_manual_ui_observes_whiteboard_ink_without_starting_preset(monkeypatch):
    seen = []
    original = PresetSimulationBackend.step_physics

    def record_evaluator(self, **kwargs):
        seen.append(kwargs["evaluator"])
        return original(self, **kwargs)

    monkeypatch.setattr(PresetSimulationBackend, "step_physics", record_evaluator)
    monkeypatch.setattr(sys, "argv", [
        "teleop", "--scene", SCENE, "--no-gui", "--no-viewer",
        "--duration", "0.03",
    ])
    teleop_app.run(teleop_app.parse_args())
    assert seen
    assert all(isinstance(evaluator, WipeWhiteboardEvaluator) for evaluator in seen)


def test_seeded_marks_rotate_within_thirty_degrees_and_keep_board_margin():
    model, data, manager = setup_scene()
    randomizer = ObjectLayoutRandomizer(model, manager)
    angles = []
    board_yaws = []
    eraser_yaws = []
    board_positions = []
    eraser_positions = []
    for seed in range(30):
        layout = randomizer.apply(data, seed)
        assert tuple(placement.names for placement in layout.placements) == (
            ("wipe_board",), ("board_eraser",),
        )
        board_placement, eraser_placement = layout.placements
        assert abs(board_placement.yaw_rad) <= math.radians(15.0)
        assert layout.minimum_clearance_m >= randomizer.limits.minimum_clearance_m
        for placement in layout.placements:
            assert np.max(np.linalg.norm(
                placement.footprint, axis=1,
            )) <= layout.planar_reach_m[1]
        board_yaws.append(board_placement.yaw_rad)
        eraser_yaws.append(eraser_placement.yaw_rad)
        board_positions.append(board_placement.anchor_xy.copy())
        eraser_positions.append(eraser_placement.anchor_xy.copy())
        points = ink(model)
        first, last = points[61], points[121]
        direction = last - first
        angle = math.degrees(math.atan2(-direction[0], direction[1]))
        angles.append(angle)
        assert -30.0 <= angle <= 30.0
        assert np.max(np.abs(points[:, 0])) < 0.150
        assert np.max(np.abs(points[:, 1])) < 0.225
        repeated = points.copy()
        repeated_board = data.body("wipe_board").xpos.copy()
        repeated_eraser = data.body("board_eraser").xpos.copy()
        randomizer.apply(data, seed)
        np.testing.assert_allclose(ink(model), repeated)
        np.testing.assert_allclose(data.body("wipe_board").xpos, repeated_board)
        np.testing.assert_allclose(data.body("board_eraser").xpos, repeated_eraser)
    assert max(angles) - min(angles) > 40.0
    assert math.degrees(max(board_yaws) - min(board_yaws)) > 20.0
    assert math.degrees(max(eraser_yaws) - min(eraser_yaws)) > 300.0
    assert np.ptp(np.array(board_positions), axis=0).min() > 0.05
    assert np.ptp(np.array(eraser_positions), axis=0).min() > 0.20
    randomizer.apply(data, -1)
    nominal = ink(model)
    assert np.isclose(nominal[61, 0], 0.0125 + 0.005 * math.sin(1.2))
    assert np.isclose(nominal[61, 1], -0.105)


def test_ink_disappears_only_after_real_cloth_board_contact():
    model, data, manager = setup_scene()
    evaluator = WipeWhiteboardEvaluator(model, data)
    initial = len(evaluator.remaining)
    evaluator.observe_contacts(data, 0, 0.0)
    assert len(evaluator.remaining) == initial
    eraser_body = model.body("board_eraser")
    address = int(model.jnt_qposadr[int(eraser_body.jntadr[0])])
    board = data.body("wipe_board").xpos.copy()
    data.qpos[address:address + 3] = (board[0], board[1], board[2] + 0.009)
    data.qpos[address + 3:address + 7] = (1.0, 0.0, 0.0, 0.0)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    set_gripper_fully_open(model, data, handles)
    backend = PresetSimulationBackend(model, data, handles)
    def advance_contact() -> None:
        backend.run_control_interval(
            tracker=JointReferenceTracker(handles.spec.arm_dof),
            joint_command=data.qpos[handles.qpos_ids].copy(),
            joint_target=data.qpos[handles.qpos_ids].copy(),
            gripper_ctrl=handles.spec.gripper_open_ctrl,
            gripper_closed=False,
            gripper_speed=0.0,
            speed_scale=1.0,
            physics_steps=50,
            evaluator=evaluator,
        )
    advance_contact()
    assert evaluator.contact_observed
    assert not evaluator.swipe_observed
    assert len(evaluator.remaining) == initial
    data.qpos[address + 1] += 0.005
    mujoco.mj_forward(model, data)
    advance_contact()
    assert evaluator.swipe_observed
    assert len(evaluator.remaining) < initial
    assert model.geom_rgba[next(iter(set(evaluator.marks) - evaluator.remaining)), 3] == 0.0
    manager.activate(data, SCENE)
    assert all(model.geom_rgba[geom_id, 3] == 1.0 for geom_id in evaluator.marks)


def test_eraser_cloth_absorbs_board_press_without_rebounding():
    model, data, manager = setup_scene()
    configure_contact_solver(model, 0.002)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    set_gripper_fully_open(model, data, handles)
    board_geom = int(model.geom("wipe_board_surface").id)
    cloth_geoms = {
        int(model.geom(name).id) for name in (
            "board_eraser_cloth_center", "board_eraser_cloth_left",
            "board_eraser_cloth_right",
        )
    }
    eraser = model.body("board_eraser")
    qpos = int(model.jnt_qposadr[int(eraser.jntadr[0])])
    qvel = int(model.jnt_dofadr[int(eraser.jntadr[0])])
    board_top = float(data.geom_xpos[board_geom, 2] + model.geom_size[board_geom, 2])
    data.qpos[qpos:qpos + 3] = (
        data.body("wipe_board").xpos[0], data.body("wipe_board").xpos[1],
        board_top + 0.018,
    )
    data.qpos[qpos + 3:qpos + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qvel[qvel:qvel + 6] = 0.0
    data.qvel[qvel + 2] = -0.1
    mujoco.mj_forward(model, data)
    upward_speeds = []
    heights = []
    cloth_contacted = False

    def observe(_step):
        nonlocal cloth_contacted
        upward_speeds.append(float(data.qvel[qvel + 2]))
        heights.append(float(data.qpos[qpos + 2] - board_top))
        cloth_contacted |= any(
            board_geom in (int(contact.geom1), int(contact.geom2))
            and bool({int(contact.geom1), int(contact.geom2)} & cloth_geoms)
            for contact in data.contact
        )

    PresetSimulationBackend(model, data, handles).run_control_interval(
        tracker=JointReferenceTracker(handles.spec.arm_dof),
        joint_command=data.qpos[handles.qpos_ids].copy(),
        joint_target=data.qpos[handles.qpos_ids].copy(),
        gripper_ctrl=handles.spec.gripper_open_ctrl,
        gripper_closed=False,
        gripper_speed=0.0,
        speed_scale=1.0,
        physics_steps=250,
        physics_observer=observe,
    )
    assert cloth_contacted
    assert max(upward_speeds) < 0.02
    assert min(heights) > 0.002


@pytest.mark.parametrize(("seed", "pickup_side"), [
    (-1, 0), (1, 0), (5, 0), (19, 0), (27, 0), (29, 0), (33, 0),
    (5, -1),
])
def test_preset_uses_registered_planner_and_evaluator(seed, pickup_side):
    model, data, manager = setup_scene()
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    set_gripper_fully_open(model, data, handles)
    ObjectLayoutRandomizer(model, manager).apply(data, seed)
    if pickup_side < 0:
        eraser_body = model.body("board_eraser")
        address = int(model.jnt_qposadr[int(eraser_body.jntadr[0])])
        data.qpos[address] = data.body("wipe_board").xpos[0]
        data.qpos[address + 1] = data.body("wipe_board").xpos[1] - 0.38
        mujoco.mj_forward(model, data)
    pickup_xy = data.body("board_eraser").xpos[:2].copy()
    position, rotation = ee_pose(data, handles)
    context = resolve_task_tolerance_context(
        model, data, handles, SCENE, WIPE_WHITEBOARD_TASK, position, rotation,
    )
    np.testing.assert_array_equal(context.pregrasp.ranged_axes, (0, 1, 0))
    np.testing.assert_array_equal(context.postgrasp.ranged_axes, (0, 0, 1))
    executor = PresetTaskExecutor(model, handles)
    # Explicit legacy nearest-angle control. The new feasible joint-travel /
    # rotation ranking is covered by test_nominal_candidate_expansion instead.
    executor.start(WIPE_WHITEBOARD_TASK, SCENE, data, position, rotation,
                   nominal_selection_enabled=False)
    planned_frames = WipeWhiteboard(model, handles).plan(
        data, position, rotation, MotionLimits(linear_speed_m_s=0.15),
    )
    # The nominal 10 Hz rotation increments share the preset planner's
    # 45-degree/s cap, including the in-place turn before wiping.
    rotations = [rotation, *(frame.rotation for frame in executor.frames)]
    angular_steps = [
        math.acos(float(np.clip(
            (np.trace(previous.T @ current) - 1.0) / 2.0, -1.0, 1.0,
        )))
        for previous, current in zip(rotations, rotations[1:])
    ]
    assert max(angular_steps) <= (
        MotionLimits().angular_speed_rad_s / MotionLimits().command_rate_hz
        + 1e-6
    )
    for phase in ("Approach eraser", "Move near scribbles"):
        segment = [frame for frame in executor.frames if frame.phase == phase]
        assert segment
        if phase == "Approach eraser":
            grasp = next(f for f in executor.frames if f.phase == "Grip eraser")
            assert segment[-1].position[2] - grasp.position[2] == pytest.approx(0.05)
        else:
            contact = next(f for f in reversed(executor.frames)
                           if f.phase == "Press cloth onto whiteboard")
            assert segment[-1].position[2] - contact.position[2] == pytest.approx(0.05)
        # The retimer enforces a speed floor. The uniform turn is a
        # property of the original timed planner segment.
        planned_segment = [frame for frame in planned_frames if frame.phase == phase]
        increments = [
            math.acos(float(np.clip(
                (np.trace(a.rotation.T @ b.rotation) - 1.0) / 2.0,
                -1.0, 1.0,
            ))) for a, b in zip(planned_segment, planned_segment[1:])
        ]
        assert np.ptp(increments) < 1e-6
    for phase in ("Lower onto eraser", "Lift eraser",
                  "Move to the start of the scribbles"):
        segment = [frame for frame in planned_frames if frame.phase == phase]
        for a, b in zip(segment, segment[1:]):
            np.testing.assert_allclose(a.rotation, b.rotation, atol=1e-12)
    wipe_frames = [frame for frame in executor.frames
                   if frame.phase == "Wipe whiteboard"]
    assert wipe_frames
    assert executor.frames[-1].phase == "Wipe whiteboard"
    assert executor.frames[-1].gripper_closed
    assert not any(frame.phase.startswith("Lift between wiping passes")
                   or frame.phase.startswith("Return eraser")
                   for frame in executor.frames)
    assert not any(
        earlier.gripper_closed and not later.gripper_closed
        for earlier, later in zip(executor.frames, executor.frames[1:])
    )
    grasp_rotation = next(
        frame.rotation for frame in executor.frames if frame.phase == "Grip eraser"
    )
    closing = data.body("board_eraser").xmat.reshape(3, 3)[:, 0]
    tool_z = np.array((0.0, 0.0, -1.0))
    candidate = np.column_stack((np.cross(closing, tool_z), closing, tool_z))
    candidate_scores = [
        np.trace(rotation.T @ candidate),
        np.trace(rotation.T @ candidate @ np.diag((-1.0, -1.0, 1.0))),
    ]
    assert np.trace(rotation.T @ grasp_rotation) == pytest.approx(
        max(candidate_scores),
    )
    alignment_rotation = next(
        frame.rotation for frame in reversed(executor.frames)
        if frame.phase in ("Align eraser with scribbles", "Move near scribbles")
    )
    target_yaw = rotation_vector(alignment_rotation @ rotation.T)[2]
    assert abs(target_yaw) <= math.radians(45) + 1e-9
    alignment_yaw = rotation_vector(alignment_rotation @ grasp_rotation.T)[2]
    assert abs(alignment_yaw) <= math.radians(135) + 1e-9
    previous = grasp_rotation
    travel_angle = 0.0
    for frame in executor.frames:
        if frame.phase in ("Move near scribbles", "Align eraser with scribbles"):
            step_yaw = rotation_vector(frame.rotation @ previous.T)[2]
            assert alignment_yaw * step_yaw >= -1e-9
            travel_angle += abs(step_yaw)
            previous = frame.rotation
    assert travel_angle == pytest.approx(abs(alignment_yaw), abs=1e-9)
    initial_long_axis = data.body("board_eraser").xmat.reshape(3, 3)[:, 1]
    eraser_long_axis = (
        wipe_frames[0].rotation @ grasp_rotation.T @ initial_long_axis
    )
    board_rotation = data.body("wipe_board").xmat.reshape(3, 3)
    stroke_axis = board_rotation[:2, :2] @ (
        model.geom("wipe_mark_1_60").pos[:2]
        - model.geom("wipe_mark_1_00").pos[:2]
    )
    stroke_axis /= np.linalg.norm(stroke_axis)
    assert abs(np.dot(eraser_long_axis[:2], stroke_axis)) < 0.05
    contact = next(
        frame for frame in reversed(executor.frames)
        if frame.phase == "Press cloth onto whiteboard"
    )
    start_xy = contact.position[:2]
    end_xy = wipe_frames[-1].position[:2]
    assert np.linalg.norm(start_xy - pickup_xy) < np.linalg.norm(end_xy - pickup_xy)
    board_xy = data.body("wipe_board").xpos[:2]
    world_marks = ink(model) @ board_rotation[:2, :2].T + board_xy
    mark_along = world_marks @ stroke_axis
    endpoint_along = np.array((start_xy, end_xy)) @ stroke_axis
    assert endpoint_along.min() <= mark_along.min() - 0.08
    assert endpoint_along.max() >= mark_along.max() + 0.08
    for endpoint in (start_xy, end_xy):
        local = board_rotation[:2, :2].T @ (endpoint - board_xy)
        assert abs(local[0]) <= 0.175
        assert abs(local[1]) <= 0.250
    displacement = wipe_frames[-1].position - contact.position
    assert np.linalg.norm(displacement[:2]) > 0.15
    assert abs(np.dot(displacement[:2], stroke_axis)) > 0.15
    assert isinstance(create_task_evaluator(SCENE, WIPE_WHITEBOARD_TASK, model, data),
                      WipeWhiteboardEvaluator)


def test_seeded_wipe_target_stays_near_initial_heading_without_detours():
    model, data, manager = setup_scene()
    handles = find_handles(model, get_robot_spec("panda"))
    randomizer = ObjectLayoutRandomizer(model, manager)
    planner = WipeWhiteboard(model, handles)
    for seed in range(200):
        set_home(model, data, handles)
        randomizer.apply(data, seed)
        position, initial = ee_pose(data, handles)
        frames = planner.plan(data, position, initial, MotionLimits(linear_speed_m_s=0.15))
        grasp = next(f.rotation for f in frames if f.phase == "Grip eraser")
        target = frames[-1].rotation
        assert np.linalg.norm(rotation_vector(target @ initial.T)) <= math.radians(45) + 1e-9, seed
        assert np.linalg.norm(rotation_vector(grasp @ initial.T)) <= math.pi / 2 + 1e-9, seed
        expected_turn = rotation_vector(target @ grasp.T)[2]
        previous = grasp
        travel_angle = 0.0
        for frame in frames:
            if frame.phase in ("Move near scribbles", "Align eraser with scribbles"):
                step_yaw = rotation_vector(frame.rotation @ previous.T)[2]
                assert expected_turn * step_yaw >= -1e-9, seed
                travel_angle += abs(step_yaw)
                previous = frame.rotation
        assert travel_angle == pytest.approx(abs(expected_turn), abs=1e-9), seed
        assert travel_angle <= math.radians(135) + 1e-9, seed


def test_whiteboard_hover_uses_one_seed_per_five_and_covers_the_height_range():
    assert EpisodePerturbations(-1).whiteboard_hover() is None
    samples = [EpisodePerturbations(seed).whiteboard_hover() for seed in range(50)]
    for i in range(0, 50, 5):
        assert sum(value is not None for value in samples[i:i + 5]) == 1
    heights = [value for value in samples if value is not None]
    assert sorted(int(value / 0.002) for value in heights) == list(range(10))
    assert samples == [EpisodePerturbations(seed).whiteboard_hover() for seed in range(50)]


def test_whiteboard_feedback_waits_two_ticks_at_both_edges_and_reverses(monkeypatch):
    model, data, _ = setup_scene()
    evaluator = WipeWhiteboardEvaluator(model, data)
    monkeypatch.setattr(evaluator, "cloth_over_remaining_ink", lambda _: True)
    press = TaskAction(np.array((0., 0., -0.004, 0., 0., 0., 1.)), WIPE_PRESS_PHASE, "")
    sweep = TaskAction(np.array((0., 0.004, 0., 0., 0., 0., 1.)), WIPE_PHASE, "")
    feedback = WhiteboardWipeFeedback(evaluator, [press] * 10 + [sweep] * 10, 0.015)
    descent = [feedback.step(index, press, data).value[2] for index in range(10)]
    assert sum(descent) == pytest.approx(-0.04 + 0.017)
    commands = []
    for index in range(10, 20):
        if index == 15:
            evaluator.remaining.pop()
        commands.append(feedback.step(index, sweep, data))
    assert feedback.events["missed_ink_frame"] == 10
    assert feedback.events["descent_start_frame"] == 12
    assert feedback.events["first_erasure_frame"] == 15
    assert feedback.events["descent_stop_frame"] == 17
    np.testing.assert_allclose([action.value[2] for action in commands],
                               (0., 0., -.002, -.002, -.002, -.002, -.002, 0., 0., 0.))
    assert all(action.value[1] == sweep.value[1] for action in commands)
    assert commands[2].phase == WIPE_LOWERING_PHASE
    reverse = feedback.return_actions(20)
    assert len(reverse) == 10
    assert all(action.phase == WIPE_RETURN_PHASE for action in reverse)
    np.testing.assert_allclose(reverse[0].value, (0., -0.004, 0., 0., 0., 0., 1.))


def test_whiteboard_hover_spans_recovery_frames_inside_the_press():
    model, data, _ = setup_scene()
    evaluator = WipeWhiteboardEvaluator(model, data)
    value = np.array((0., 0., -0.004, 0., 0., 0., 1.))
    press = TaskAction(value, WIPE_PRESS_PHASE, "")
    approach = TaskAction(value, "Recover while approaching contact", "")
    actions = [press, approach, approach, press]
    feedback = WhiteboardWipeFeedback(evaluator, actions, 0.018)
    z = [feedback.step(i, action, data).value[2] for i, action in enumerate(actions)]
    np.testing.assert_allclose(z, [0.001] * len(actions))
    assert feedback.offset_m == pytest.approx(0.020)


def test_fixed_training_whiteboard_recovers_and_records_the_return_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "nominal"))
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")
    config = CollectionConfig(
        scene=SCENE, task=WIPE_WHITEBOARD_TASK, batch_size=1, workers=1,
        output_dir=tmp_path, fixed_training=True, environment_randomization_probability=0.,
    )
    result = _collect_episode(config, 0, 6, 0, "Wipe the whiteboard", render_videos=False)
    assert result["success"]
    with (tmp_path / result["path"] / "trajectory.json").open() as source:
        trajectory = json.load(source)
    feedback = trajectory["episode"]["preset_planning"]["whiteboard_recovery"]
    assert feedback["initial_hover_m"] > 0.018
    assert feedback["descent_start_frame"] == feedback["missed_ink_frame"] + 2
    assert feedback["descent_stop_frame"] == feedback["first_erasure_frame"] + 2
    assert feedback["first_pass_marks_remaining"] > 0
    assert any(frame["preset_phase"] == WIPE_RETURN_PHASE for frame in trajectory["trajectory"])
    assert trajectory["episode"]["result"]["final_conditions"]["marks_remaining_by_stroke"] == [0, 0]


def test_randomized_eraser_keeps_contact_through_full_stroke(tmp_path):
    config = CollectionConfig(
        scene=SCENE, task=WIPE_WHITEBOARD_TASK, batch_size=1,
        output_dir=tmp_path, width=64, height=48, workers=1,
    )
    result = _collect_episode(
        config, 0, 19, 0, "Wipe the whiteboard",
    )
    assert result["success"]
    assert result["termination_reason"] == "success"


@pytest.mark.parametrize("seed", (1, 2))
def test_full_dr_wipe_compensates_grasp_and_lift_height(tmp_path, monkeypatch, seed):
    # Use the same public collector/backend as the real dataset. This catches
    # the old seed-1 failure (138/183 ink points left) beyond endpoint geometry.
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / "nominal_cache"))
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")
    output = tmp_path / "episode_data"
    output.mkdir()
    config = CollectionConfig(scene=SCENE, task=WIPE_WHITEBOARD_TASK, batch_size=1,
        output_dir=output, width=64, height=48, workers=1,
        environment_randomization_probability=1.)
    result = _collect_episode(config, 0, seed, 0, "Wipe the whiteboard")
    assert result["success"]
    assert result["termination_reason"] == "success"


@pytest.mark.parametrize("distance", (0.0, 0.005, 0.40))
def test_horizontal_turn_only_waits_when_translation_time_is_insufficient(distance):
    frames = []
    start = np.array((0.4, 0.0, 0.8))
    goal = start + np.array((distance, 0.0, 0.0))
    target = axis_angle_matrix(np.array((0.0, 0.0, 1.0)), math.pi / 2.0)
    limits = MotionLimits()
    _append_horizontal_turn(
        frames, start, goal, np.eye(3), target, False,
        "transfer", "finish rotation", limits,
    )
    moving = [f for f in frames if f.phase == "transfer"]
    waiting = [f for f in frames if f.phase == "finish rotation"]
    assert bool(waiting) == (len(moving) / limits.command_rate_hz
                            < math.pi / 2.0 / limits.angular_speed_rad_s)
    for frame in waiting:
        np.testing.assert_allclose(frame.position, goal)
    np.testing.assert_allclose(frames[-1].position, goal)
    np.testing.assert_allclose(frames[-1].rotation, target, atol=1e-12)


@pytest.mark.parametrize(("initial_yaw", "pickup_turn", "target_yaw", "expected_turn"), [
    (0, 80, -30, -110), (0, -80, 30, 110),
    (170, 80, -30, -110), (-170, -80, 30, 110),
    (0, 90, -45, -135), (0, -90, 45, 135),
    (170, 0, 30, 30), (0, 80, 0, -80), (0, -80, 180, 80),
    (0, 2, 12, 10), (0, -2, -12, -10),
])
def test_wipe_target_uses_initial_heading_and_turns_directly_from_pickup(
    initial_yaw, pickup_turn, target_yaw, expected_turn,
):
    def yaw(degrees):
        return axis_angle_matrix(np.array((0.0, 0.0, 1.0)), math.radians(degrees))

    downward = np.diag((1.0, -1.0, -1.0))
    initial = yaw(initial_yaw) @ downward
    grasp = yaw(pickup_turn) @ initial
    base_wipe = yaw(target_yaw) @ initial
    target = _choose_wipe_rotation(initial, base_wipe)
    np.testing.assert_allclose(target, yaw(expected_turn) @ grasp, atol=1e-12)
    frames = []
    start = np.array((0.4, 0.0, 0.8))
    limits = MotionLimits()
    _append_horizontal_turn(
        frames, start, start + np.array((0.01, 0.0, 0.0)), grasp, target,
        True, "transfer", "finish rotation", limits,
    )
    previous = grasp
    accumulated_yaw = 0.0
    for frame in frames:
        turn = rotation_vector(frame.rotation @ previous.T)
        assert np.linalg.norm(turn) <= limits.angular_speed_rad_s / limits.command_rate_hz + 1e-9
        assert expected_turn * turn[2] >= -1e-9
        accumulated_yaw += turn[2]
        previous = frame.rotation
    assert math.degrees(accumulated_yaw) == pytest.approx(expected_turn, abs=1e-8)
    np.testing.assert_allclose(frames[-1].rotation, target, atol=1e-12)
