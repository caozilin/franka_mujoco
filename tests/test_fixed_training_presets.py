import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from collect_dataset import _weighted_job_progress, curated_collection_plan
from tasktol.data.collector import CollectionConfig
from tasktol.data.task_sets import fixed_training_tasks
from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.nominal_plan_table import selection_identity
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import ROBOT_CHOICES, get_robot_spec
from tasktol.simulation.scenes import (
    ADJUST_CYLINDRICAL_BOTTLE_SCENE, ADJUST_RECTANGULAR_BOTTLE_SCENE, BOX_TO_NARROW_BOX_SCENE, SceneManager,
)
from tasktol.tasks.catalog import ADJUST_BOTTLE_TASK, BOX_TO_NARROW_BOX_TASK, CYLINDER_TO_NARROW_BOX_TASK
from tasktol.tasks.planning.adjust_bottle import StandFallenBottle
from tasktol.tasks.planning.fine_adjustment import (
    AdjustmentGate, FineAdjustment, GRASP_ALIGNMENT_WAIT_PHASE, GRASP_ALIGNMENT_WAIT_TICKS,
    PLACEMENT_ALIGNMENT_WAIT_PHASE, _BLOCK_GRASP_RECOVERY_PHASE, _BLOCK_PLACEMENT_RECOVERY_PHASE,
    _block_yaw_speed_cap, adjustment_gates, collision_top_z,
)
from tasktol.tasks.planning.perturbations import EpisodePerturbations, fixed_training_profile_revision
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.timing import preset_speed_fraction
from tasktol.tasks.planning.types import MotionLimits, TaskFrame


@pytest.mark.parametrize(("diameter", "expected"), [(0.060, 0.010), (0.040, 0.015)])
def test_grasp_descent_respects_object_specific_jaw_gap(diameter, expected):
    scene = "Geometry Plate - Upright Cylinder"
    model = load_scene_model(scene, fixed_training=True)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 26, fixed_training=True)
    geom = model.geom("paper_object_cylinder_large_upright_geom")
    geom.size[0] = diameter / 2
    center = data.geom_xpos[geom.id].copy()
    top = center[2] + geom.size[1]
    handles = find_handles(model)
    tip_offset = handles.spec.gripper_open_finger_bottom_z_offset_m
    rotation = np.diag((1., -1., -1.))
    frames = [TaskFrame(np.r_[center[:2], z], rotation, False, "Descend to cylinder")
              for z in (top + .100, top + .060, top + tip_offset, top - .030)]
    shaped = [TaskFrame(frame.position + np.array((.004, .015, 0.)), rotation, False, frame.phase)
              for frame in frames[:-1]] + frames[-1:]
    gate = AdjustmentGate(2, "grasp", np.zeros(3, dtype=bool), start=1, target=3)
    adjustment = FineAdjustment({gate.index: gate}, EpisodePerturbations(26), frames, handles, frames)
    adjustment.constrain_open_grasp_descent(shaped, model, data, MotionLimits(linear_speed_m_s=.150), tip_offset)
    np.testing.assert_allclose(shaped[1].position - frames[1].position, [.004, .015, 0.])
    np.testing.assert_allclose(shaped[2].position - frames[2].position, [.004, expected, 0.])
    np.testing.assert_array_equal(shaped[-1].position, frames[-1].position)


def test_entry_yaw_cohort_draws_five_from_eligible_turns_only(monkeypatch):
    from tasktol.tasks.planning.perturbations import select_entry_yaw_cohort

    angles = {seed: float(seed + 10) for seed in range(50)}
    selected = select_entry_yaw_cohort(angles, "test/placement")
    assert len(set(selected)) == 5
    assert all(angles[seed] > 30.0 for seed in selected)
    assert selected == select_entry_yaw_cohort(angles, "test/placement")
    assert select_entry_yaw_cohort({0: 30.0, 1: 35.0}, "test/placement") == [1]
    monkeypatch.setattr("tasktol.tasks.planning.perturbations.entry_yaw_cohorts",
                        lambda: {"test": {"placement": selected + [20]}})
    for seed, angle in angles.items():
        yaw = EpisodePerturbations(seed).sample_block_entry_yaw(
            "placement", nominal_turn_rad=np.radians(angle), cohort_key="test",
        )
        assert (np.degrees(yaw) >= 10.0) == (seed in selected)
    largest = EpisodePerturbations(selected[0]).sample_block_entry_yaw(
        "placement", nominal_turn_rad=np.radians(angles[selected[0]]), cohort_key="test",
    )
    assert 28 <= np.degrees(largest) < 30


@pytest.mark.parametrize("seed,blocked_by,timeout", [
    (0, "xy", False), (0, "yaw", False), (0, "height", False), (0, "xy", True), (27, "yaw", False),
])
def test_panda_block_corrects_above_block_and_gates_final_descent(monkeypatch, seed, blocked_by, timeout):
    if seed == 27:
        monkeypatch.setattr(EpisodePerturbations, 'sample_block_entry_yaw',
                            lambda *args, **kwargs: np.radians(29.0))
    scene = BOX_TO_NARROW_BOX_SCENE
    model = load_scene_model(scene, fixed_training=True)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, seed, fixed_training=True)
    executor = PresetTaskExecutor(model, handles, fixed_training=True)
    initial_position, initial_rotation = ee_pose(data, handles)
    executor.start(BOX_TO_NARROW_BOX_TASK, scene, data, initial_position, initial_rotation,
                   episode_seed=seed, nominal_selection_enabled=False)
    adjustment = executor.fine_adjustment
    assert adjustment.alignment_wait_budget == 2 * GRASP_ALIGNMENT_WAIT_TICKS
    recovery_ticks = [i for i, action in enumerate(executor.actions) if action.phase == _BLOCK_GRASP_RECOVERY_PHASE]
    recovery = [executor.actions[i] for i in recovery_ticks]
    index = next(i for i in range(recovery_ticks[-1] + 1, len(executor.actions))
                 if executor.actions[i].value[2] < -1e-10)
    aligned = executor.frames[index - 1]
    geom = model.geom("narrow_box_block_large_geom")
    extent = abs(data.geom_xmat[geom.id].reshape(3, 3)[2]) @ geom.size
    block_top = data.geom_xpos[geom.id, 2] + extent
    fingertip_z = aligned.position[2] - executor.gripper_envelope.open_finger_bottom_z_offset_m
    assert fingertip_z == pytest.approx(block_top + 0.023)
    assert any(a.value[2] < -1e-5 and abs(a.value[5]) > 1e-5 for a in recovery)
    assert all(a.value[2] <= 1e-10 for a in recovery)
    closing = next(i for i, frame in enumerate(executor.frames) if frame.gripper_closed)
    goal = executor.frames[closing]
    planned_goal = adjustment.frames[adjustment._block_alignments["grasp"].target]
    np.testing.assert_array_equal(goal.position, planned_goal.position)
    assert np.linalg.norm(aligned.position[:2] - goal.position[:2]) < 0.002
    assert any(a.value[2] < 0.0 and np.linalg.norm(a.value[:2]) > 1e-5
               for a in executor.actions[index:closing])
    descent = np.array([frame.position for frame in executor.frames[index - 1:closing + 1]])
    clearance = descent[:, 2] - block_top - executor.gripper_envelope.open_finger_bottom_z_offset_m
    residual = np.linalg.norm(descent[:, :2] - goal.position[:2], axis=1)
    at_5_mm, at_20_mm = np.interp((0.005, 0.020), clearance[::-1], residual[::-1])
    assert .0009 <= at_20_mm < .002
    assert at_20_mm - at_5_mm > .0007
    assert at_5_mm < .0005
    yaw_residual = np.array([abs(rotation_vector(frame.rotation @ goal.rotation.T)[2]) for frame in
                             executor.frames[index - 1:closing + 1]])
    assert yaw_residual[0] <= np.radians(1.65) + 1e-9
    assert np.interp(.005, clearance[::-1], yaw_residual[::-1]) < .5 * yaw_residual[0]
    yaw_before = np.array([rotation_vector(r @ goal.rotation.T)[2] for r in
                           [initial_rotation, *(frame.rotation for frame in executor.frames[:closing])]])
    assert np.max(np.diff(np.abs(yaw_before))) <= 1e-9
    assert np.all(yaw_before * np.sign(yaw_before[0]) >= -1e-9)
    fast = []
    first_recovery = recovery_ticks[0]
    handoff_steps = np.array([abs(action.value[5]) for action in
                              executor.actions[first_recovery - 2:first_recovery + 2]])
    assert np.all(handoff_steps > 1e-8)
    for i, action in enumerate(executor.actions[first_recovery:closing], start=first_recovery):
        speed = preset_speed_fraction(action.value[:3], action.value[3:6], 0.015, np.radians(4.5))
        cap = .15 if i >= index else _block_yaw_speed_cap(yaw_before[i])
        assert speed <= cap + 1e-9
        assert speed <= 1e-9 or speed >= 0.10 - 1e-9
        fast.append(speed > .2)
    if seed == 27:
        error_deg = np.degrees(abs(yaw_before[recovery_ticks]))
        descent_speed = np.array([-a.value[2] for a in recovery])
        start_z = executor.frames[first_recovery - 1].position[2]
        assert start_z - block_top - executor.gripper_envelope.open_finger_bottom_z_offset_m >= .050
        assert 27.0 <= error_deg[0] <= 32.0
        assert np.min(handoff_steps) > np.radians(.5)
        assert abs(handoff_steps[2] - handoff_steps[1]) < np.radians(.6)
        assert np.all(descent_speed[np.array([abs(a.value[5]) > 1e-8 for a in recovery])] > 0.0)
        assert np.max(descent_speed[error_deg >= 15]) < np.median(descent_speed[error_deg < 10])
        assert any(fast)

    executor.index = index
    position = aligned.position.copy()
    position[:2] = goal.position[:2]
    rotation = goal.rotation.copy()
    geom_z = data.geom_xpos[geom.id, 2]
    if blocked_by == "yaw":
        rotation = rotation_matrix(np.radians((0.0, 0.0, 3.0))) @ rotation
    elif blocked_by == "height":
        data.geom_xpos[geom.id, 2] += 1.0
    else:
        position[:2] += 0.0016
    monkeypatch.setattr("tasktol.tasks.planning.fine_adjustment.ee_pose", lambda *_: (position, rotation))
    for _ in range(GRASP_ALIGNMENT_WAIT_TICKS if timeout else 1):
        hold = executor.trajectory_action(data)
        assert hold.phase == GRASP_ALIGNMENT_WAIT_PHASE
        np.testing.assert_array_equal(hold.value, (0, 0, 0, 0, 0, 0, -1))
        assert executor.index == index
    if timeout:
        assert not executor.active
        assert adjustment.alignment_timeout_phase == "grasp"
        assert executor.trajectory_action(data) is None
    else:
        position[:2] = goal.position[:2]
        rotation[:] = goal.rotation
        data.geom_xpos[geom.id, 2] = geom_z
        resumed = executor.trajectory_action(data)
        assert resumed.value[2] < 0
        assert executor.index == index + 1


def test_panda_block_exec_recovery_turns_while_descending_and_holds_before_rim(monkeypatch):
    original_sample = EpisodePerturbations.sample_block_entry_yaw
    monkeypatch.setattr(EpisodePerturbations, 'sample_block_entry_yaw',
                        lambda self, phase, **kwargs: np.radians(29.0) if phase == 'placement'
                        else original_sample(self, phase, **kwargs))
    scene = BOX_TO_NARROW_BOX_SCENE
    model = load_scene_model(scene, fixed_training=True)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 5, fixed_training=True)
    executor = PresetTaskExecutor(model, handles, fixed_training=True)
    executor.start(BOX_TO_NARROW_BOX_TASK, scene, data, *ee_pose(data, handles),
                   episode_seed=5, nominal_selection_enabled=False)
    adjustment = executor.fine_adjustment
    placement = adjustment._block_alignments["placement"]
    target = adjustment.frames[placement.target]
    recovery = [i for i, a in enumerate(executor.actions) if a.phase == _BLOCK_PLACEMENT_RECOVERY_PHASE]
    start = recovery[0]
    index = next(i for i, phase in adjustment._block_alignment_checks.items() if phase == "placement")
    residuals = np.degrees([rotation_vector(frame.rotation @ target.rotation.T)[2]
                            for frame in executor.frames[start - 1:index]])
    assert 27 < abs(residuals[0]) < 33
    assert 0 < abs(residuals[-1]) < 2
    assert np.all(np.diff(abs(residuals)) <= 1e-8)
    assert np.all(residuals * np.sign(residuals[0]) > 0)
    assert all(executor.actions[i].value[2] < 0 and executor.actions[i].gripper_closed for i in recovery)
    assert all(abs(a.value[5]) > np.radians(0.5) for a in executor.actions[start - 2:start + 2])

    monkeypatch.setattr("tasktol.tasks.planning.fine_adjustment.ee_pose",
                        lambda *_: (executor.frames[index - 1].position, target.rotation))
    executor.index = index
    hold = executor.trajectory_action(data)
    assert hold.phase == PLACEMENT_ALIGNMENT_WAIT_PHASE
    np.testing.assert_array_equal(hold.value, (0, 0, 0, 0, 0, 0, 1))
    assert executor.index == index

    block = placement.moving_geoms[0]
    site = placement.placement_site
    center = data.site_xpos[site, :2] + (target.position - adjustment.unperturbed_grasp_frames[placement.target].position)[:2]
    data.geom_xpos[block] = np.r_[center + np.array((0.0025, 0.0)), data.site_xpos[site, 2] + .120]
    correction = executor.trajectory_action(data)
    assert correction.phase == PLACEMENT_ALIGNMENT_WAIT_PHASE
    np.testing.assert_allclose(correction.value, (-.0015, 0, 0, 0, 0, 0, 1), atol=1e-10)
    assert executor.index == index

    data.geom_xpos[block, :2] = center
    box_rotation = data.site_xmat[site].reshape(3, 3)
    data.geom_xmat[block] = box_rotation[:, [1, 2, 0]].ravel()
    resumed = executor.trajectory_action(data)
    assert resumed.value[2] < 0 and resumed.gripper_closed
    assert executor.index == index + 1


@pytest.mark.parametrize(("task_id", "stages"), [
    ("geometry_plate_ball", {"grasp", "placement"}),
    ("press_button", {"contact"}),
    ("rotate_knob", {"grasp", "functional_turn"}),
])
def test_fixed_recovery_keeps_translation_and_task_rotation_semantics(task_id, stages):
    scene, task = next((scene.runtime_scene, task.runtime_task) for scene, task in fixed_training_tasks()
                       if task.task_id == task_id)
    model = load_scene_model(scene, fixed_training=True)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 0, fixed_training=True)
    executor = PresetTaskExecutor(model, handles, fixed_training=True)
    executor.start(task, scene, data, *ee_pose(data, handles),
                   episode_seed=0, nominal_selection_enabled=False)
    assert executor.last_planning_stats["recovery_windows"].keys() == stages
    assert not any(key.endswith("_yaw/entry_rad") for key in executor.perturbations.samples)
    if task_id == "rotate_knob":
        adjustment = executor.fine_adjustment
        first, last = adjustment._functional_turn
        source = adjustment.frames
        expected = rotation_vector(source[last].rotation @ source[first - 1].rotation.T)[2]
        turn = [action.value[5] for action in executor.actions if action.phase == "Rotate knob clockwise 90 degrees"]
        assert max(turn) <= 1e-9
        # The regular contact bias shifts the terminal yaw by a fraction of a degree.
        assert np.degrees(expected) == pytest.approx(-90, abs=1.0)
        assert sum(turn) == pytest.approx(expected)


def test_fixed_suite_matches_all_three_robot_catalogues(tmp_path: Path):
    tasks = dict((task.task_id, scene) for scene, task in fixed_training_tasks())
    assert len(tasks) == 16
    assert "geometry_region_box_upright" in tasks
    assert "geometry_region_cylinder_upright" not in tasks
    for robot in ROBOT_CHOICES:
        jobs = curated_collection_plan(1, robot_uid=robot, output_root=tmp_path, fixed_training=True)
        assert {job.task.task_id for job in jobs} == set(tasks)
        assert all(job.episode_count == 1 and job.robot_uid == robot for job in jobs)


def test_fixed_whiteboard_retains_the_cloth_and_has_a_separate_nominal_plan_key():
    nominal = load_scene_model("Whiteboard")
    fixed = load_scene_model("Whiteboard", fixed_training=True)
    assert nominal.geom("board_eraser_plastic").size[2] == pytest.approx(.0075)
    assert fixed.geom("board_eraser_plastic").size[2] == pytest.approx(.015)
    np.testing.assert_array_equal(fixed.geom("board_eraser_cloth_center").pos,
                                  nominal.geom("board_eraser_cloth_center").pos)
    kwargs = dict(scene="Whiteboard", task="Wipe the whiteboard", robot_uid="panda",
                  episode_seed=0, candidates=[], domain_randomization_enabled=False)
    assert selection_identity(fixed_training=True, **kwargs) != selection_identity(**kwargs)


@pytest.mark.parametrize("scene", [ADJUST_CYLINDRICAL_BOTTLE_SCENE, ADJUST_RECTANGULAR_BOTTLE_SCENE])
def test_fixed_panda_bottle_grasp_moves_toward_the_base_and_keeps_z_trim(scene):
    model = load_scene_model(scene, fixed_training=True)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    handles = find_handles(model)
    baseline = StandFallenBottle(model, handles).grasp_position(data)
    shifted = StandFallenBottle(model, handles, fixed_training=True).grasp_position(data)
    bottle_axis = data.body(manager.active_body_names[0]).xmat.reshape(3, 3)[:, 2]
    np.testing.assert_allclose(shifted - baseline, -0.010 * bottle_axis + (0, 0, -0.005), atol=1e-12)


@pytest.mark.parametrize("scene", [ADJUST_CYLINDRICAL_BOTTLE_SCENE, ADJUST_RECTANGULAR_BOTTLE_SCENE])
def test_fixed_panda_bottle_waits_for_grasp_alignment(scene, monkeypatch):
    model = load_scene_model(scene, fixed_training=True)
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    ObjectLayoutRandomizer(model, manager).apply(data, 0, fixed_training=True)
    executor = PresetTaskExecutor(model, handles, fixed_training=True)
    position, rotation = ee_pose(data, handles)
    executor.start(ADJUST_BOTTLE_TASK, scene, data, position, rotation,
                   episode_seed=0, nominal_selection_enabled=False)

    first_close = next(i for i, frame in enumerate(executor.frames) if frame.gripper_closed)
    assert first_close > 0
    assert all(frame.rotation[2, 2] <= rotation[2, 2] + 1e-12
               for frame in executor.frames[:first_close])
    adjustment = executor.fine_adjustment
    assert adjustment.alignment_wait_budget == GRASP_ALIGNMENT_WAIT_TICKS
    index, = adjustment._block_alignment_checks
    alignment = adjustment._block_alignments["grasp"]
    goal = adjustment.frames[alignment.target]
    aligned = executor.frames[index - 1]
    fingertip_z = aligned.position[2] - executor.gripper_envelope.open_finger_bottom_z_offset_m
    assert fingertip_z - collision_top_z(model, data, alignment.surface_geoms) == pytest.approx(0.023)
    assert np.linalg.norm(aligned.position[:2] - goal.position[:2]) <= 0.0014 + 1e-12

    executor.index = index
    observed = goal.position.copy()
    observed[0] += 0.003
    monkeypatch.setattr("tasktol.tasks.planning.fine_adjustment.ee_pose", lambda *_: (observed, goal.rotation))
    hold = executor.trajectory_action(data)
    assert hold.phase == GRASP_ALIGNMENT_WAIT_PHASE
    np.testing.assert_array_equal(hold.value, (0, 0, 0, 0, 0, 0, -1))
    assert executor.index == index

    observed[0] = goal.position[0]
    resumed = executor.trajectory_action(data)
    assert resumed.value[2] < 0.0
    assert not resumed.gripper_closed
    assert executor.index == index + 1
    event = adjustment.events[-1]
    assert event["phase"] == "grasp" and event["converged"] and event["wait_ticks"] == 1


@pytest.mark.parametrize("robot_uid", ROBOT_CHOICES)
def test_all_fixed_training_collectors_use_the_recovery_profile_revision(robot_uid):
    assert fixed_training_profile_revision(ADJUST_BOTTLE_TASK, robot_uid=robot_uid) == 21
    assert fixed_training_profile_revision(CYLINDER_TO_NARROW_BOX_TASK, robot_uid=robot_uid) == 20


@pytest.mark.parametrize("task_id", [
    "geometry_plate_ball", "cylinder_to_narrow_box", "box_to_narrow_box",
    "adjust_cylindrical_bottle", "adjust_rectangular_bottle",
])
def test_fixed_training_does_not_resume_old_rollouts(tmp_path, task_id):
    job = next(job for job in curated_collection_plan(1, output_root=tmp_path, fixed_training=True)
               if job.task.task_id == task_id)
    job.output_dir.mkdir(parents=True)
    (job.output_dir / "manifest.json").write_text('{"episode_count": 1}')
    metadata = job.output_dir / "task_metadata.json"
    previous_revision = fixed_training_profile_revision(job.task.runtime_task) - 1
    metadata.write_text(json.dumps({"collection": {"fixed_training": True,
        "fixed_training_profile_revision": previous_revision}}))
    with pytest.raises(ValueError, match="use a new output directory"):
        _weighted_job_progress(job, restart=False, fixed_training=True)
    metadata.write_text(json.dumps({"collection": {"fixed_training": True,
        "fixed_training_profile_revision": fixed_training_profile_revision(job.task.runtime_task)}}))
    assert _weighted_job_progress(job, restart=False, fixed_training=True) == (0, "append")


@pytest.mark.parametrize(("task_id", "geom_name", "size"), [
    ("geometry_plate_ball", "paper_object_ball_large_geom", (0.03, 0, 0)),
    ("geometry_plate_cylinder_upright", "paper_object_cylinder_large_upright_geom", (0.03, 0.05, 0)),
    ("geometry_region_cylinder_lying", "paper_object_cylinder_large_geom", (0.03, 0.05, 0)),
    ("cylinder_to_narrow_box", "narrow_box_cylinder_large_geom", (0.03, 0.05, 0)),
    ("geometry_region_box_upright", "paper_object_box_large_upright_geom", (0.03, 0.03, 0.05)),
    ("box_to_narrow_box", "narrow_box_block_large_geom", (0.03, 0.03, 0.05)),
])
def test_fixed_profile_keeps_geometry_and_randomizes_pose_by_seed(task_id, geom_name, size):
    scene, task = next((s,t) for s,t in fixed_training_tasks() if t.task_id == task_id)
    with pytest.raises(ValueError, match="nominal environment"):
        CollectionConfig(scene=scene.runtime_scene, task=task.runtime_task,
                         fixed_training=True, environment_randomization_probability=1)
    config = CollectionConfig(scene=scene.runtime_scene, task=task.runtime_task, fixed_training=True)
    assert config.sequential_seed_start == 0
    model = load_scene_model(scene.runtime_scene, fixed_training=True)
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=scene.runtime_scene)
    manager.activate(data, scene.runtime_scene)
    randomizer = ObjectLayoutRandomizer(model, manager)
    randomizer.apply(data, 3, fixed_training=True)
    initial = {item.body_name: item.position.copy() for item in manager.layout_objects(data)}
    geom = model.geom(geom_name)
    assert int(geom.bodyid[0]) == model.body(geom_name.removesuffix("_geom")).id
    assert geom_name.removesuffix("_geom") in manager.active_body_names
    assert manager.active_geometry_color_name == "red"
    np.testing.assert_allclose(geom.size[:3], size)
    layout = randomizer.apply(data, 187, fixed_training=True)
    assert layout.seed == 187
    shifted = {item.body_name: item.position for item in manager.layout_objects(data)}
    assert shifted.keys() == initial.keys()
    assert all(np.linalg.norm(shifted[name][:2] - position[:2]) > .001
               for name, position in initial.items())
    np.testing.assert_allclose(geom.size[:3], size)
    assert manager.active_geometry_color_name == "red"
    randomizer.apply(data, 3, fixed_training=True)
    for item in manager.layout_objects(data):
        np.testing.assert_array_equal(item.position, initial[item.body_name])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 9, 11, 19, 26, 36, 59, 163, 276])
def test_approach_offsets_decay_through_entrances_and_preserve_contact(seed):
    angle = .2
    frames = [
        TaskFrame(np.array([x, 0, .90]), rotation_matrix(np.array([0., 0., angle * u])),
                  False, "Move above cylinder")
        for u, x in zip(np.linspace(0, 1, 30), np.linspace(.20, .40, 30))
    ]
    grasp_rotation = frames[-1].rotation
    frames.extend(TaskFrame(np.array([.40, 0., z]), grasp_rotation, False, "Descend to cylinder")
                  for z in np.linspace(.896, .85, 14))
    frames.extend((TaskFrame(np.array([.40, 0., .85]), grasp_rotation, True, "Close gripper"),
                   TaskFrame(np.array([.40, 0., .92]), grasp_rotation, True, "Lift cylinder")))
    gates = adjustment_gates(frames)
    ordered = list(gates.values())
    far, near = ordered[0], ordered[-1]
    assert [gate.layer for gate in ordered] == ["far", "near"]
    np.testing.assert_array_equal(near.rotation_axes, [False, False, True])
    model = load_scene_model(SceneManager.EMPTY_SCENE)
    handles = find_handles(model, get_robot_spec("panda"))
    adjustment = FineAdjustment(gates, EpisodePerturbations(seed), frames, handles, frames)
    result = adjustment.shape_approaches()
    offsets = np.array([actual.position - nominal.position for actual, nominal in zip(result, frames)])
    radii = np.linalg.norm(offsets[far.index - 1:near.target + 1], axis=1)
    assert np.all(np.diff(radii) <= 1e-10)
    assert np.linalg.norm(offsets[far.index - 1]) > np.linalg.norm(offsets[near.index - 1]) > 0.
    target = frames[near.target].position
    assert (np.linalg.norm(result[far.index - 1].position - target)
            > np.linalg.norm(result[near.index - 1].position - target))
    np.testing.assert_array_equal(result[near.target].position, frames[near.target].position)
    np.testing.assert_array_equal(result[-1].rotation, frames[-1].rotation)
    assert len(result) == len(frames)
