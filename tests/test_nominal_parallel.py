"""Strict nominal selection, failed caches, compatibility and isolated processes."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import threading

import mujoco
import numpy as np
import pytest

from tasktol.simulation import nominal_plan_table as table
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.planning.types import TaskFrame
from tasktol.tasks.planning.types import PlanningInfeasibleError
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.adjust_bottle import StandFallenBottle


SCENE = "Geometry Region - Lying Cylinder"
TASK = "Place the object on the paper region"


def test_only_whiteboard_cache_identity_versions_contact_height_policy():
    args = dict(task="Wipe the whiteboard", robot_uid="panda", episode_seed=1,
        candidates=[dict(candidate_id="grasp0_place0")], domain_randomization_enabled=True)
    whiteboard = table.selection_identity(scene="Whiteboard", **args)
    policy = whiteboard["whiteboard_contact_policy"]
    assert policy["nominal_compression_m"] == .002
    assert policy["compression_jitter_m"] == 0.
    legacy = {k: v for k, v in whiteboard.items() if k != "whiteboard_contact_policy"}
    assert table.digest(legacy) != table.digest(whiteboard)
    assert "whiteboard_contact_policy" not in table.selection_identity(scene=SCENE, **args)


def test_only_round_pot_task_cache_identity_versions_new_geometry():
    from tasktol.tasks.catalog import ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK
    args = dict(scene="Round Handle Pot with Pear", robot_uid="panda", episode_seed=1,
        candidates=[dict(candidate_id="grasp0_place0")], domain_randomization_enabled=True)
    identity = table.selection_identity(task=ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK, **args)
    assert len(identity["round_pot_model_sha256"]) == 64
    old = {k: v for k, v in identity.items() if k != "round_pot_model_sha256"}
    assert table.digest(old) != table.digest(identity)
    assert "round_pot_model_sha256" not in table.selection_identity(task=TASK, **args)


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path))
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.activate(data, SCENE)
    p, r = ee_pose(data, handles)
    frames = tuple(TaskFrame(p + (0, 0, offset), r.copy(), closed, phase)
        for offset, closed, phase in ((.001, False, "Approach"), (.002, True, "Grasp"),
                                     (.003, True, "Transfer"), (.004, False, "Release")))
    return model, data, handles, dict(scene=SCENE, task=TASK, episode_seed=123,
        candidates=[dict(candidate_id=str(i)) for i in range(2)],
        build_candidate=lambda i: dict(frames=frames, perturbations={}))


def result(success=True, travel=1.):
    return SimpleNamespace(task_success=success, termination_reason="kinematic_success" if success else "optimizer_infeasible",
        evaluation=dict(trajectory_complete=success, optimizer_feasible=success,
                        physics_steps=0, robot_table_clearance={"distribution": {"minimum_m": .02}}),
        trajectory_kinematics=dict(mean_joint_velocity_rad_s=.1, total_joint_travel_rad=travel))


def test_failed_candidates_never_relax_targets_or_retry(case):
    model, data, handles, args = case
    built, specs = [], []
    original = args["build_candidate"]
    args["build_candidate"] = lambda i: (built.append(i), original(i))[1]

    def backend(spec, *, prepared_nominal):
        specs.append(spec)
        assert spec.controller_mode == "sqp_specific" and spec.angle_deg == 0
        assert not spec.sqp_unbounded_rotation
        np.testing.assert_array_equal(spec.sqp_stage_negative_limits_deg, np.zeros((2, 3)))
        np.testing.assert_array_equal(spec.sqp_stage_positive_limits_deg, np.zeros((2, 3)))
        return result(False)

    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=backend):
        index, metadata = table.select_nominal_candidate(model, data, handles, **args)
    assert index == 0 and built == [0, 1] and len(specs) == 2
    assert metadata["selection_reason"] == "minimum_reference_rotation"
    assert not metadata["selected_nominal_feasible"]
    entry = json.loads(Path(metadata["path"]).read_text())
    assert entry["complete"] and entry["selected_index"] == 0
    assert entry["validation_phase"] == "strict"
    assert len(entry["observations"]) == 2
    assert all(o["validation_tolerance_deg"] == 0 for o in entry["observations"])
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=AssertionError("warm solve")):
        again, warm = table.select_nominal_candidate(model, data, handles, cache_only=True, **args)
    assert again == index and warm["cache_hit"] and not warm["selected_nominal_feasible"]


def test_strict_success_keeps_priority_and_never_retries(case):
    from dataclasses import replace
    from tasktol.geometry import rotation_matrix

    model, data, handles, args = case
    original = args["build_candidate"]
    initial = ee_pose(data, handles)[1]
    def build(index):
        frames = original(index)["frames"]
        rotation = initial @ rotation_matrix((0., .5 * index, 0.))
        return dict(frames=tuple(replace(f, rotation=rotation.copy()) for f in frames), perturbations={})
    args["build_candidate"] = build
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=[result(False), result()]) as backend:
        index, metadata = table.select_nominal_candidate(model, data, handles, **args)
    assert index == 1 and backend.call_count == 2
    assert metadata["feasible_candidates"] == 1
    assert metadata["selected_rotation_deg"] > 0 and metadata["selected_nominal_feasible"]
    assert metadata["selection_reason"] == "feasible_joint_travel_plus_rotation"


def test_all_failed_selects_smallest_two_segment_angle_and_keeps_failure(case):
    from dataclasses import replace
    from tasktol.geometry import rotation_matrix

    model, data, handles, args = case
    original = args["build_candidate"]
    initial = ee_pose(data, handles)[1]
    # Candidate 0 reaches the grasp with less rotation, but turns much more
    # before release. Total reference angle must decide the fallback.
    def build(index):
        angles = (10., 100.) if index == 0 else (40., 50.)
        grasp, place = [initial @ rotation_matrix((0., 0., np.radians(a))) for a in angles]
        frames = original(index)["frames"]
        return dict(frames=tuple(replace(f, rotation=grasp if i < 2 else place)
                                for i, f in enumerate(frames)), perturbations={})

    args["build_candidate"] = build
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial",
               side_effect=[result(False, .001), result(False, 100.)]):
        index, metadata = table.select_nominal_candidate(model, data, handles, **args)
    assert index == 1 and metadata["selected_rotation_deg"] == pytest.approx(50.)
    assert metadata["selection_reason"] == "minimum_reference_rotation"
    assert metadata["feasible_candidates"] == 0 and not metadata["selected_nominal_feasible"]
    assert metadata["selected_score"] is None and metadata["selected_total_joint_travel_rad"] is None
    entry = json.loads(Path(metadata["path"]).read_text())
    assert [o["total_rotation_deg"] for o in entry["observations"]] == pytest.approx([100., 50.])
    assert all(not o["feasible"] and not o["trajectory_complete"] for o in entry["observations"])


def test_missing_reference_angles_cannot_be_invented(case):
    model, data, handles, args = case
    def build(index):
        raise PlanningInfeasibleError("no targets")
    args["build_candidate"] = build
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=AssertionError("no reference")):
        with pytest.raises(PlanningInfeasibleError) as error:
            table.select_nominal_candidate(model, data, handles, **args)
    metadata = error.value.context["nominal_plan_table"]
    assert metadata["selected_candidate_id"] is None
    assert metadata["selection_reason"] == "no_nominal_reference"


def test_rotation_ranking_ignores_unknown_invalid_angles_and_breaks_ties_by_order():
    rows = [dict(total_rotation_deg=a) for a in (None, float("nan"), float("inf"), -1., 60., 30., 30.)]
    assert table.rank_reference_rotations(rows) == 5
    assert table.rank_reference_rotations(rows[:4]) is None


def test_cached_angle_choice_reaches_ui_and_formal_backend_with_zero_tolerance(case):
    from tasktol.counterfactual.runner import CounterfactualTrialSpec, run_counterfactual_trial
    from tasktol.teleop.nominal_preparation import BackgroundNominalPreparation

    model, data, handles, _ = case
    executor = PresetTaskExecutor(model, handles)
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", return_value=result(False)):
        executor.start(TASK, SCENE, data, *ee_pose(data, handles), episode_seed=-1)
    selected = executor.last_planning_stats["nominal_plan_table"]
    assert selected["selection_reason"] == "minimum_reference_rotation"
    assert not selected["selected_nominal_feasible"] and executor.frames
    worker = BackgroundNominalPreparation()
    try:
        with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=AssertionError("warm screening")):
            worker.request(("warm",), model, data, robot_uid="panda", scene=SCENE,
                           task=TASK, seed=-1, iterations=1)
            prepared, _ = worker.poll()
        assert worker.pool is None
        assert prepared.planning_stats["nominal_plan_table"]["selected_candidate_id"] == selected["selected_candidate_id"]
    finally:
        worker.close()
    trial = run_counterfactual_trial(CounterfactualTrialSpec(scene=SCENE, task=TASK,
        seed=-1, environment_seed=-1, execution_mode="kinematic", controller_mode="sqp_specific",
        angle_deg=0, ipopt_max_iterations=1))
    metadata = trial.domain_randomization["nominal_plan_table"]
    assert metadata["selection_reason"] == "minimum_reference_rotation"
    assert not metadata["selected_nominal_feasible"]
    assert metadata["selected_candidate_id"] == selected["selected_candidate_id"]
    assert not trial.task_success


def test_strict_checkpoint_resumes_only_missing_candidates_and_preserves_budget(case):
    model, data, handles, args = case
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial",
               side_effect=[result(), InterruptedError("stop")]):
        with pytest.raises(InterruptedError):
            table.select_nominal_candidate(model, data, handles, options={"ipopt_max_iterations": 23}, **args)
    seen = []

    def backend(spec, **kwargs):
        seen.append(spec)
        return result(travel=.5)

    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=backend):
        selected, _ = table.select_nominal_candidate(model, data, handles, options={"ipopt_max_iterations": 50}, **args)
    assert selected == 1 and len(seen) == 1
    assert seen[0].controller_mode == "sqp_specific" and seen[0].angle_deg == 0 and seen[0].ipopt_max_iterations == 23


@pytest.mark.parametrize("success", (True, False))
@pytest.mark.parametrize("version", (5, 7))
def test_legacy_strict_success_reused_and_failure_reselected_without_solving(case, success, version):
    model, data, handles, args = case
    # Build a genuine strict checkpoint, then store it with its original v5 identity.
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", return_value=result()):
        _, metadata = table.select_nominal_candidate(model, data, handles, **args)
    new_path = Path(metadata["path"])
    entry = json.loads(new_path.read_text())
    identity = dict(entry["identity"], schema_version=version)
    if version == 5:
        identity.pop("screening_policy")
    else:
        identity["screening_policy"] = dict(strict_angle_deg=0, failure_policy="report_infeasible")
    entry.update(identity=identity, entry_key=table.digest(identity))
    if not success:
        entry.update(selected_index=None, selected_candidate_id=None)
        entry["observations"] = [dict(o, feasible=False) for o in entry["observations"]]
    old_path = table.selection_cache_path(identity)
    table.write_record(old_path, entry)
    original = old_path.read_bytes()
    new_path.unlink()
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=AssertionError("legacy solve")):
        if success:
            _, updated = table.select_nominal_candidate(model, data, handles, cache_only=True, **args)
            assert updated["cache_hit"]
        else:
            with pytest.raises(table.NominalChoiceNotCached):
                table.select_nominal_candidate(model, data, handles, cache_only=True, **args)
            index, updated = table.select_nominal_candidate(model, data, handles, **args)
            assert index == 0 and not updated["selected_nominal_feasible"]
            assert updated["selection_reason"] == "minimum_reference_rotation"
            assert new_path.exists()
    assert old_path.read_bytes() == original
    assert new_path.exists() != success


def test_relaxed_v6_success_is_never_reused(case):
    model, data, handles, args = case
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", return_value=result()):
        _, metadata = table.select_nominal_candidate(model, data, handles, **args)
    strict_path = Path(metadata["path"])
    entry = json.loads(strict_path.read_text())
    identity = dict(entry["identity"], schema_version=6,
        screening_policy=dict(strict_angle_deg=0, fallback_angle_deg=30,
            fallback_trigger="all_strict_candidates_failed", axes="declared_task_pre_post"))
    entry.update(identity=identity, entry_key=table.digest(identity), validation_phase="full30",
                 selection_tolerance_deg=30)
    old_path = table.selection_cache_path(identity)
    table.write_record(old_path, entry)
    old_bytes = old_path.read_bytes()
    strict_path.unlink()
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", return_value=result(False)) as backend:
        with pytest.raises(table.NominalChoiceNotCached):
            table.select_nominal_candidate(model, data, handles, cache_only=True, **args)
        _, updated = table.select_nominal_candidate(model, data, handles, **args)
    assert not updated["selected_nominal_feasible"]
    assert backend.call_count == 2 and old_path.read_bytes() == old_bytes


def test_real_processes_match_serial_backend_without_mutating_live_state(case, tmp_path, monkeypatch):
    model, data, handles, args = case
    saved_qpos, saved_body = data.qpos.copy(), model.body_pos.copy()
    choices, records = [], []
    for workers in (1, 2):
        monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path / str(workers)))
        index, metadata = table.select_nominal_candidate(model, data, handles,
            options={"candidate_workers": workers}, **args)
        choices.append(index)
        records.append(json.loads(Path(metadata["path"]).read_text())["observations"])
    assert choices == [0, 0]
    assert records[0] == records[1]
    np.testing.assert_array_equal(saved_qpos, data.qpos)
    np.testing.assert_array_equal(saved_body, model.body_pos)
    table.close_screening_workers()


@pytest.mark.parametrize("workers", (1, 2))
def test_real_backend_budget_failure_remains_strict_failure(case, workers):
    from tasktol.geometry import rotation_matrix

    model, data, handles, args = case
    p, r = ee_pose(data, handles)
    target_rotation = r @ rotation_matrix((0., .35, 0.))
    frames = tuple(TaskFrame(p.copy(), target_rotation.copy(), closed, phase)
        for closed, phase in ((False, "Approach"), (True, "Grasp"),
                              (True, "Transfer"), (False, "Release")))
    args["build_candidate"] = lambda i: dict(frames=frames, perturbations={})
    try:
        index, metadata = table.select_nominal_candidate(model, data, handles,
            options={"candidate_workers": workers, "ipopt_max_iterations": 1}, **args)
        assert index == 0 and not metadata["selected_nominal_feasible"]
        assert metadata["selection_reason"] == "minimum_reference_rotation"
        entry = json.loads(Path(metadata["path"]).read_text())
        assert entry["complete"] and entry["selected_index"] == 0
        assert len(entry["observations"]) == 2
        assert all(not o["feasible"] and o["validation_tolerance_deg"] == 0 for o in entry["observations"])
        assert all(o["physics_steps"] == 0 for o in entry["observations"])
    finally:
        table.close_screening_workers()


@pytest.mark.parametrize("workers", (0, -1, True, 33, 1.5))
def test_invalid_parallelism_rejected(case, workers):
    model, data, handles, args = case
    with pytest.raises(ValueError, match="candidate_workers"):
        table.select_nominal_candidate(model, data, handles, options={"candidate_workers": workers}, **args)


def test_parallel_checkpoint_preserves_completed_out_of_order_candidate(case, monkeypatch):
    model, data, handles, args = case
    second_finished = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        monkeypatch.setattr(table, "_screening_pool", lambda workers: pool)

        def interrupted(spec, prepared, definition, rotation, angle):
            if definition["candidate_id"] == "1":
                second_finished.set()
                return dict(candidate_id="1", feasible=True, total_joint_travel_rad=1.,
                            total_rotation_deg=0., selection_score=0.)
            assert second_finished.wait(5)
            # Let the coordinator checkpoint the completed second candidate.
            import time
            time.sleep(.05)
            raise InterruptedError("first candidate interrupted")

        with patch.object(table, "_validate_candidate", side_effect=interrupted):
            with pytest.raises(InterruptedError):
                table.select_nominal_candidate(model, data, handles, options={"candidate_workers": 2}, **args)
    entry = json.loads(next(Path(table.os.environ["TASKTOL_NOMINAL_PLAN_TABLE_ROOT"]).rglob("*.json")).read_text())
    assert not entry["observations"] and "1" in entry["pending_observations"]
    with patch("tasktol.counterfactual.runner.run_counterfactual_trial", return_value=result(travel=2.)) as backend:
        selected, _ = table.select_nominal_candidate(model, data, handles, options={"candidate_workers": 1}, **args)
    assert selected == 1 and backend.call_count == 1


@pytest.mark.parametrize("scene", ("Adjust Cylindrical Bottle", "Adjust Rectangular Bottle"))
def test_bottle_cpu_rejection_remains_failure_without_reference_bypass(scene, tmp_path, monkeypatch):
    from tasktol.tasks.catalog import ADJUST_BOTTLE_TASK

    monkeypatch.setenv("TASKTOL_NOMINAL_PLAN_TABLE_ROOT", str(tmp_path))
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "1")
    model = load_scene_model(scene, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=scene)
    manager.activate(data, scene)
    executor = PresetTaskExecutor(model, handles)
    with patch.object(StandFallenBottle, "_fixed_grasp_branches", return_value=[]) as cpu, \
         patch("tasktol.counterfactual.runner.run_counterfactual_trial", side_effect=AssertionError("CPU rejection bypass")):
        with pytest.raises(PlanningInfeasibleError) as error:
            executor.start(ADJUST_BOTTLE_TASK, scene, data, *ee_pose(data, handles))
        assert cpu.call_count == 5  # Four screening attempts, then the selected live branch.
    metadata = error.value.context["nominal_plan_table"]
    entry = json.loads(Path(metadata["path"]).read_text())
    assert entry["complete"] and entry["selected_index"] is not None
    assert not metadata["selected_nominal_feasible"]
    assert metadata["selected_rotation_deg"] == min(o["total_rotation_deg"] for o in entry["observations"])
    assert all(o["termination_reason"] == "planner_infeasible" for o in entry["observations"])
    with patch.object(StandFallenBottle, "_fixed_grasp_branches", return_value=[]) as cpu:
        with pytest.raises(PlanningInfeasibleError) as warm:
            executor.start(ADJUST_BOTTLE_TASK, scene, data, *ee_pose(data, handles), nominal_cache_only=True)
        assert cpu.call_count == 1
    assert warm.value.context["nominal_plan_table"]["cache_hit"]
    assert warm.value.context["nominal_plan_table"]["selected_candidate_id"] == metadata["selected_candidate_id"]


def test_real_ui_background_prepares_with_parallel_backend_and_warm_reuse(case, monkeypatch):
    import time
    from tasktol.teleop.nominal_preparation import BackgroundNominalPreparation, PreparationPending

    model, data, handles, _ = case
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "2")
    worker = BackgroundNominalPreparation()
    options = dict(robot_uid="panda", scene=SCENE, task=TASK, seed=-1, iterations=20)
    try:
        worker.request(("cold",), model, data, **options)
        assert worker.pool is not None
        processes = tuple(worker.pool._processes.values())
        deadline = time.monotonic() + 60.
        while True:
            try:
                prepared, _ = worker.poll()
                break
            except PreparationPending:
                assert time.monotonic() < deadline, "background selection did not complete"
                time.sleep(.02)
        metadata = prepared.planning_stats["nominal_plan_table"]
        assert metadata["screening_workers"] == 2
        assert prepared.frames
        worker.request(("warm",), model, data, **options)
        warm, _ = worker.poll()
        assert warm.planning_stats["nominal_plan_table"]["cache_hit"]
        assert warm.planning_stats["nominal_plan_table"]["entry_key"] == metadata["entry_key"]
    finally:
        worker.close()
    for process in processes:
        process.join(timeout=5.)
        # The executor manager also reaps its process handles. Check the OS
        # process rather than racing its cached Process.exitcode bookkeeping.
        deadline = time.monotonic() + 5.
        while True:
            try:
                os.kill(process.pid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, "preparation process survived close"
            time.sleep(.01)
