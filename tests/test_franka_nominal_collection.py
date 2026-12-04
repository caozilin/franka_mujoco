"""Sequential nominal collection uses the shared collector and survives stops."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json

import pytest

import collect_franka_nominal as nominal
from tasktol.data import collector


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "_task_metadata", lambda config, instruction_file: {
        "scene": config.scene, "task": config.task,
        "sequential_seed_start": config.sequential_seed_start,
    })
    return collector.CollectionConfig(
        scene="Blocks", task="Blue block -> plate", output_dir=tmp_path / "data",
        batch_size=3, workers=1, maximum_attempts=10, mode="append",
        sequential_seed_start=0, environment_randomization_probability=1.,
    )


def write_episode(config, episode_index, seed, instruction_index, instruction,
                  progress=None, *, success=True):
    directory = collector._episode_directory(config.output_dir, episode_index, seed)
    directory.mkdir(parents=True)
    summary = dict(episode_index=episode_index, seed=seed, path=directory.name,
        frames=1, instruction_index=instruction_index, instruction=instruction,
        success=success, termination_reason="success" if success else "task_failed")
    payload = {"episode": dict(episode_index=episode_index, seed=seed,
        frame_count=1, instruction_index=instruction_index, instruction=instruction,
        result=dict(success=success, termination_reason=summary["termination_reason"])),
        "trajectory": [{}]}
    (directory / "trajectory.json").write_text(json.dumps(payload))
    for name in ("main_rgb.mp4", "wrist_rgb.mp4"):
        (directory / name).touch()
    return summary


def test_all_training_tasks_have_equal_quota(tmp_path):
    jobs = nominal.collection_jobs(tmp_path, 50)
    assert len(jobs) == 25
    assert all(job.episode_count == 50 for job in jobs)
    assert len({job.task.task_id for job in jobs}) == 25
    assert all(job.output_dir.is_relative_to(tmp_path) for job in jobs)


def test_collection_fingerprints_include_updated_pot_assets():
    hashes=nominal.source_hashes()
    assert "assets/objects/pot_lids/model.xml" in hashes
    assert "assets/objects/pot_lids/wood_bridge_refined.obj" in hashes
    assert "assets/objects/round_handle_pot/model.xml" in hashes
    assert "scene.xml" in hashes


def test_fixed_panda_camera_metadata_matches_render_model():
    from tasktol.simulation.loader import load_scene_model

    config = collector.CollectionConfig(
        scene="Geometry Plate - Ball", task="Ball -> plate", fixed_training=True,
    )
    model = load_scene_model(config.scene, config.robot_uid, fixed_training=True)
    camera = model.camera("front_view")
    calibration = collector._camera_calibration(config)["main_rgb"]
    pose = calibration["nominal_pose_parent"]
    assert pose["position_m"] == pytest.approx(camera.pos)
    assert pose["quaternion_wxyz"] == pytest.approx(camera.quat)
    assert calibration["intrinsics"]["fovy_deg"] == float(camera.fovy[0])


@pytest.mark.parametrize("probability,expected",[(0.,False),(1.,True)])
def test_actual_collection_routes_environment_flag_to_shared_executor(tmp_path,monkeypatch,probability,expected):
    class ReachedPlanner(Exception):
        pass

    captured={}
    def start(self,*args,**kwargs):
        captured.update(kwargs)
        raise ReachedPlanner

    monkeypatch.setattr(collector.PresetTaskExecutor,"start",start)
    cfg=collector.CollectionConfig(scene="Close Cylindrical Pot Lid",
        task="Close the cylindrical pot lid",output_dir=tmp_path/"routing",
        environment_randomization_probability=probability)
    with pytest.raises(ReachedPlanner):
        collector._collect_episode(cfg,0,0,0,"Replace the lid on the pot")
    assert captured["episode_seed"]==0
    assert captured["domain_randomization_enabled"] is expected


def test_custom_layout_reaches_shared_planner_and_overrides_seed(tmp_path, monkeypatch):
    import mujoco
    import numpy as np
    from tasktol.simulation.layouts import capture_custom_layout, save_custom_layout
    from tasktol.simulation.scenes import SceneManager
    from tasktol.simulation.loader import load_scene_model

    model = load_scene_model("Geometry Plate - Ball", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Geometry Plate - Ball")
    manager.activate(data, "Geometry Plate - Ball")
    layout = capture_custom_layout(manager, data, robot="panda", source_seed=9999)
    path = tmp_path / "layout.json"
    save_custom_layout(path, layout)
    captured = {}
    class ReachedPlanner(Exception):
        pass
    def start(self, task, scene, data, *args, **kwargs):
        for item in layout.objects:
            captured[item["name"]] = data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, item["name"])].copy()
        raise ReachedPlanner
    monkeypatch.setattr(collector.PresetTaskExecutor, "start", start)
    cfg = collector.CollectionConfig(scene="Geometry Plate - Ball", task="Ball -> plate",
        output_dir=tmp_path / "custom", custom_layout_path=path)
    with pytest.raises(ReachedPlanner):
        collector._collect_episode(cfg, 0, 9999, 0, "Place the ball on the tray")
    for item in layout.objects:
        np.testing.assert_allclose(captured[item["name"]][:2], item["position"][:2], atol=0.002)
    assert cfg.custom_layout_path == path.resolve()
    with pytest.raises(ValueError, match="scene"):
        collector.CollectionConfig(custom_layout_path=path)
    with pytest.raises(ValueError, match="mutually exclusive"):
        replace(cfg, placement_difficulty=0.5)


def test_sequential_failures_skip_and_completed_quota_is_idempotent(config, monkeypatch):
    seeds = []
    events = []

    def collect(*args, **kwargs):
        seeds.append(args[2])
        return write_episode(*args, **kwargs, success=args[2] not in (0, 2))

    monkeypatch.setattr(collector, "_collect_episode", collect)
    path = collector.collect_batch(config, target_total=3, progress_callback=events.append)
    manifest = json.loads(path.read_text())
    assert seeds == [0, 1, 2, 3, 4]
    assert [e["seed"] for e in manifest["episodes"]] == [1, 3, 4]
    failures = json.loads((config.output_dir / "failed_episodes/manifest.json").read_text())
    assert [e["seed"] for e in failures["failures"]] == [0, 2]
    assert events[-1]["episode_count"] == 3
    assert events[-1]["failed_attempts"] == 2
    collector.collect_batch(config, target_total=3, progress_callback=events.append)
    assert seeds == [0, 1, 2, 3, 4]
    assert events[-1]["status"] == "complete"


@pytest.mark.parametrize("partial_json", [False, True])
def test_interrupt_retries_seed_and_preserves_partial_files(config, monkeypatch, partial_json):
    seeds = []

    def stopped(*args, **kwargs):
        seed = args[2]
        seeds.append(seed)
        if seed == 1:
            directory = collector._episode_directory(config.output_dir, args[1], seed)
            directory.mkdir(parents=True)
            (directory / "partial.mp4").write_bytes(b"partial video")
            if partial_json:
                (directory / "trajectory.json").write_text('{"episode":')
            raise KeyboardInterrupt
        return write_episode(*args, **kwargs)

    monkeypatch.setattr(collector, "_collect_episode", stopped)
    with pytest.raises(KeyboardInterrupt):
        collector.collect_batch(config, target_total=3)
    assert seeds == [0, 1]

    def resumed(*args, **kwargs):
        seeds.append(args[2])
        return write_episode(*args, **kwargs)

    monkeypatch.setattr(collector, "_collect_episode", resumed)
    path = collector.collect_batch(config, target_total=3)
    assert seeds == [0, 1, 1, 2]
    assert len(json.loads(path.read_text())["episodes"]) == 3
    assert list((config.output_dir / "interrupted_episodes").glob("*/partial.mp4"))
    assert not (config.output_dir / "failed_episodes/manifest.json").exists()


def test_finished_orphan_is_recovered_without_resimulation(config, monkeypatch):
    config.output_dir.mkdir()
    write_episode(config, 0, 0, 0, "instruction")
    seeds = []

    def collect(*args, **kwargs):
        seeds.append(args[2])
        return write_episode(*args, **kwargs)

    monkeypatch.setattr(collector, "_collect_episode", collect)
    path = collector.collect_batch(config, target_total=3)
    assert seeds == [1, 2]
    assert [e["seed"] for e in json.loads(path.read_text())["episodes"]] == [0, 1, 2]


def test_failure_receipt_recovers_missing_failure_manifest(config, monkeypatch):
    config.output_dir.mkdir()
    failure = write_episode(config, 0, 0, 0, "instruction", success=False)
    collector._archive_failed_episode(config.output_dir, failure, 0)
    seeds = []

    def collect(*args, **kwargs):
        seeds.append(args[2])
        return write_episode(*args, **kwargs)

    monkeypatch.setattr(collector, "_collect_episode", collect)
    collector.collect_batch(config, target_total=3)
    assert seeds == [1, 2, 3]
    failures = json.loads((config.output_dir / "failed_episodes/manifest.json").read_text())
    assert failures["failure_count"] == 1
    assert failures["failures"][0]["seed"] == 0


def test_attempt_limit_can_resume(config, monkeypatch):
    def failed(*args, **kwargs):
        return write_episode(*args, **kwargs, success=False)

    config = replace(config, maximum_attempts=3)
    monkeypatch.setattr(collector, "_collect_episode", failed)
    with pytest.raises(RuntimeError, match="partial progress is checkpointed"):
        collector.collect_batch(config, target_total=3)
    monkeypatch.setattr(collector, "_collect_episode", write_episode)
    path = collector.collect_batch(config, target_total=3)
    assert [e["seed"] for e in json.loads(path.read_text())["episodes"]] == [3, 4, 5]


def test_parallel_collection_uses_consecutive_seeds_without_overcollecting(config, monkeypatch):
    # Exercise the real parent scheduling/checkpoint path without rendering or
    # requiring mock functions to be importable in spawned Python processes.
    monkeypatch.setattr(collector, "ProcessPoolExecutor",
        lambda max_workers, mp_context, initializer: ThreadPoolExecutor(max_workers=max_workers))
    seeds = []

    def collect(*args, **kwargs):
        seeds.append(args[2])
        return write_episode(*args, **kwargs, success=args[2] != 1)

    monkeypatch.setattr(collector, "_collect_episode", collect)
    path = collector.collect_batch(replace(config, workers=3), target_total=3)
    assert sorted(seeds) == [0, 1, 2, 3]
    assert sorted(e["seed"] for e in json.loads(path.read_text())["episodes"]) == [0, 2, 3]


def test_entrypoint_preserves_full_dr_and_resumes_absolute_quota(tmp_path, monkeypatch):
    jobs = nominal.collection_jobs(tmp_path, 2)[:2]
    monkeypatch.setattr(nominal, "collection_jobs", lambda *args: jobs)
    monkeypatch.setattr(nominal, "source_hashes", lambda: {"test": "fixed"})
    monkeypatch.setattr(collector, "_task_metadata", lambda config, path: {"task": config.task})
    calls = []

    def collect(*args, **kwargs):
        calls.append((args[0].task, args[2]))
        assert args[0].robot_uid == "panda"
        assert args[0].environment_randomization_probability == 1.
        assert args[0].sequential_seed_start == 0
        return write_episode(*args, **kwargs)

    monkeypatch.setattr(collector, "_collect_episode", collect)
    args = nominal.argparse.Namespace(output=tmp_path, episodes_per_task=2, workers=1,
        max_attempts_per_task=10, max_frames=10000, width=640, height=480,
        task=None, dry_run=False)
    assert nominal.run(args) == 0
    assert len(calls) == 4
    assert nominal.run(args) == 0
    assert len(calls) == 4
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["complete"] is True
    assert progress["successful_episodes"] == 4
    assert progress["completed_tasks"] == 2


def test_dry_run_creates_no_dataset(tmp_path, capsys):
    output = tmp_path / "franka_100_nominal"
    args = nominal.argparse.Namespace(output=output, episodes_per_task=50, workers=6,
        max_attempts_per_task=10000, max_frames=10000, width=640, height=480,
        task=None, dry_run=True)
    assert nominal.run(args) == 0
    assert not output.exists()
    assert "25 tasks × 50" in capsys.readouterr().out


def test_invalid_registered_language_is_rejected_before_dataset_creation(tmp_path, monkeypatch):
    output = tmp_path / "dataset"
    job = nominal.collection_jobs(output, 50)[0]
    invalid_job = replace(job, task=replace(job.task, instructions=("Invalid punctuation.",)))
    monkeypatch.setattr(nominal, "collection_jobs", lambda *args: [invalid_job])
    args = nominal.argparse.Namespace(output=output, episodes_per_task=50, workers=6,
        max_attempts_per_task=10000, max_frames=10000, width=640, height=480,
        task=None, dry_run=False)
    with pytest.raises(ValueError, match="terminal punctuation"):
        nominal.run(args)
    assert not output.exists()


def test_collection_worker_disables_nested_parallelism(monkeypatch):
    monkeypatch.setenv("TASKTOL_NOMINAL_CANDIDATE_WORKERS", "4")
    collector._initialize_collection_worker()
    assert collector.os.environ["TASKTOL_NOMINAL_CANDIDATE_WORKERS"] == "1"


def test_source_only_resume_requires_explicit_acknowledgement(tmp_path):
    path = tmp_path / "collection_plan.json"
    old = dict(episodes_per_task=50, code_sha256={"collector": "old"})
    new = dict(episodes_per_task=50, code_sha256={"collector": "fixed"})
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="--accept-source-update"):
        nominal.validate_collection_plan(path, new)
    assert json.loads(path.read_text()) == old
    nominal.validate_collection_plan(path, new, accept_source_update=True)
    assert json.loads(path.read_text()) == new
    history = json.loads((tmp_path / "source_update_history.json").read_text())
    assert history["updates"][0]["previous_plan"] == old
    nominal.validate_collection_plan(path, new, accept_source_update=True)
    assert json.loads((tmp_path / "source_update_history.json").read_text()) == history
    with pytest.raises(ValueError, match="configuration changed"):
        nominal.validate_collection_plan(path, {**new, "episodes_per_task": 100},
            accept_source_update=True)
