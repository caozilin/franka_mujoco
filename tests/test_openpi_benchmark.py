"""End-to-end offscreen benchmark check with a local fake OpenPI server."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading

import numpy as np
from websockets.sync.server import ServerConnection, serve

from tasktol.benchmark.catalog import benchmark_seed_plan, resolve_dataset_task
from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.openpi_runner import OpenPIBenchmarkConfig, run_openpi_benchmark
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.policies.openpi.clientlib import msgpack_numpy
from tasktol.tasks.catalog import BLOCK_TO_PLATE_TASK
from tasktol.tasks.phases import ManipulationPhase


def _task_json(root: Path) -> None:
    task = root / "geometry_plate_box_upright"
    task.mkdir(parents=True)
    (task / "task_metadata.json").write_text(json.dumps({
        "schema_version": "7.0",
        "scene": "Blocks",
        "task_id": BLOCK_TO_PLATE_TASK,
        "task_name": "Place the blue block on the white plate",
        "instruction_file": "instructions.json",
        "video": {
            "resolution": [224, 224],
            "source_render_resolution": [64, 48],
        },
        "collection": {"maximum_frames_per_episode": 20},
        "annotation": {
            "rotation_tolerance_profiles_rad": {
                "pregrasp": [0.0, 0.0, float(np.pi / 6.0), float(np.pi / 6.0), 0.0, 0.0],
                "grasp": [0.0] * 6,
                "postgrasp": [0.0, 0.0, 0.0, 0.0, float(np.pi / 4.0), float(np.pi / 4.0)],
                "release": [0.0] * 6,
            },
        },
    }), encoding="utf-8")
    (task / "instructions.json").write_text(json.dumps({
        "task_id": BLOCK_TO_PLATE_TASK,
        "instructions": ["Place the blue block on the white plate"],
    }), encoding="utf-8")


def run_checks() -> None:
    assert benchmark_seed_plan(4, -1) == benchmark_seed_plan(4, -1)
    assert benchmark_seed_plan(4, -1)[0] == -1
    assert len(set(benchmark_seed_plan(4, 9))) == 4

    observed_states: list[np.ndarray] = []
    serve_tasktol = {"enabled": True}

    def handler(connection: ServerConnection) -> None:
        connection.send(msgpack_numpy.packb({
            "config": (
                "pi05_franka_mujoco_joint19"
                if serve_tasktol["enabled"]
                else "pi05_franka_mujoco"
            ),
        }))
        try:
            while True:
                request = msgpack_numpy.unpackb(connection.recv())
                observed_states.append(np.asarray(request["observation/state"]))
                assert request["prompt"] == "Place the blue block on the white plate"
                assert request["observation/image"].shape == (48, 64, 3)
                assert request["observation/wrist_image"].shape == (48, 64, 3)
                actions = np.zeros((2, 7), dtype=np.float32)
                actions[:, 6] = -1.0
                response = {"actions": actions}
                if serve_tasktol["enabled"]:
                    response.update({
                        "stage_target_pose": np.tile(
                            (1.0, 0.0, 0.0, 0.0, -1.0, 0.0), (2, 1),
                        ),
                        "rotation_tolerance": np.tile(
                            (0.0, 0.0, 0.2, 0.2, 0.0, 0.0), (2, 1),
                        ),
                    })
                connection.send(msgpack_numpy.packb(response))
        except Exception:
            return

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "datasets"
            _task_json(dataset_root)
            spec = resolve_dataset_task(dataset_root, BLOCK_TO_PLATE_TASK)
            assert spec.scene == "Blocks" and spec.width == 64 and spec.height == 48

            retry_environment = MuJoCoVLABenchmarkEnvironment(
                BenchmarkEnvironmentConfig(
                    output_dir=root / "oracle_retry",
                    width=64,
                    height=48,
                    tolerance_mode="dataset-oracle",
                    dataset_task_id=spec.directory.name,
                    environment_randomization=False,
                ),
            )
            try:
                retry_environment.reset(BenchmarkCase(
                    scene=spec.scene,
                    task=spec.task_id,
                    seed=-1,
                    instruction=spec.instructions[0],
                    maximum_steps=2,
                    replan_steps=2,
                ))
                retry_environment._active_subtask_index = 9
                retry_environment._activate_tolerance_phase(
                    ManipulationPhase.PREGRASP, None,
                )
                retry_truth = (
                    retry_environment._task_tolerance_ground_truth_record(
                        ManipulationPhase.PREGRASP,
                    )
                )
                assert retry_truth is not None
                assert retry_truth["subtask_index"] == 9
                assert retry_truth["oracle_subtask_index"] == 0
            finally:
                retry_environment.close()

            summary_path = run_openpi_benchmark(OpenPIBenchmarkConfig(
                task=BLOCK_TO_PLATE_TASK,
                count=1,
                dataset_root=dataset_root,
                output_root=root / "benchmark_results",
                seed=-1,
                host="127.0.0.1",
                port=server.socket.getsockname()[1],
                maximum_steps=2,
                replan_steps=2,
            ))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            assert summary_path.parent.name.startswith(
                "pi05_franka_mujoco_joint19_",
            )
            assert "_tolerance-off_" in summary_path.parent.name
            assert summary["status"] == "complete"
            assert summary["configuration"]["model_name"] == (
                "pi05_franka_mujoco_joint19"
            )
            assert summary["completed_episodes"] == 1
            assert summary["configuration"]["tolerance_release"] is False
            assert summary["configuration"]["maximum_duration_s"] == 0.2
            assert summary["configuration"]["dataset_duration_margin_s"] == 5.0
            assert summary["configuration"]["maximum_duration_source"] == (
                "explicit_maximum_steps"
            )
            assert summary["episodes"][0]["termination_reason"] == "timeout"
            episode = summary_path.parent / summary["episodes"][0]["path"]
            rollout = json.loads((episode / "rollout.json").read_text(encoding="utf-8"))
            assert len(rollout["rollout"]) == 2
            assert rollout["episode"]["evaluation"]["feedback_frequency_hz"] == 1000.0
            assert rollout["episode"]["controller"].endswith("Specific")
            assert rollout["rollout"][0]["tolerance"]["mode"] == "off"
            off_prediction = rollout["rollout"][0][
                "policy_task_tolerance_prediction"
            ]
            assert off_prediction is not None
            assert len(off_prediction["stage_target_rotation_6d_raw"]) == 6
            assert np.asarray(
                off_prediction["stage_target_rotation_matrix_raw"],
            ).shape == (3, 3)
            assert len(off_prediction["rotation_tolerance_rad_raw"]) == 6
            assert off_prediction["ema"] is not None
            off_truth = rollout["rollout"][0]["task_tolerance_ground_truth"]
            assert off_truth["phase"] == "pregrasp"
            assert off_truth["subtask_index"] == 0
            assert off_truth["oracle_subtask_index"] == 0
            assert len(off_truth["stage_target_pose"]["rotation_6d"]) == 6
            assert np.asarray(
                off_truth["stage_target_pose"]["rotation_matrix"],
            ).shape == (3, 3)
            np.testing.assert_allclose(
                off_truth["rotation_tolerance_rad"],
                np.radians((0.0, 0.0, 30.0, 30.0, 0.0, 0.0)),
            )
            assert (episode / "main_rgb.mp4").stat().st_size > 0
            assert (episode / "wrist_rgb.mp4").stat().st_size > 0

            serve_tasktol["enabled"] = False
            tolerance_summary_path = run_openpi_benchmark(OpenPIBenchmarkConfig(
                task=BLOCK_TO_PLATE_TASK,
                count=1,
                dataset_root=dataset_root,
                output_root=root / "tolerance_benchmark_results",
                seed=7,
                host="127.0.0.1",
                port=server.socket.getsockname()[1],
                maximum_steps=2,
                replan_steps=2,
                tolerance_mode="dataset-oracle",
                environment_randomization=False,
            ))
            tolerance_summary = json.loads(
                tolerance_summary_path.read_text(encoding="utf-8")
            )
            assert tolerance_summary["configuration"]["tolerance_release"] is True
            assert tolerance_summary["configuration"]["environment_randomization"] is False
            tolerance_episode = (
                tolerance_summary_path.parent
                / tolerance_summary["episodes"][0]["path"]
            )
            tolerance_rollout = json.loads(
                (tolerance_episode / "rollout.json").read_text(encoding="utf-8")
            )
            assert tolerance_rollout["episode"][
                "ground_truth_tolerance_source"
            ] == "hard_coded_v1_tolerance_summary_v2"
            assert tolerance_rollout["episode"]["tolerance_mode"] == (
                "dataset-oracle"
            )
            assert tolerance_rollout["rollout"][0]["tolerance"]["ranged_axes"] == [
                False, True, False,
            ]
            np.testing.assert_allclose(
                tolerance_rollout["rollout"][0]["tolerance"][
                    "rotation_tolerance_rad"
                ],
                np.radians((0.0, 0.0, 30.0, 30.0, 0.0, 0.0)),
            )
            assert tolerance_rollout["rollout"][0]["tolerance"][
                "parameter_source"
            ] == "hard_coded_v1_tolerance_summary_v2"
            assert tolerance_rollout["rollout"][0][
                "policy_task_tolerance_prediction"
            ] is None
            np.testing.assert_allclose(
                tolerance_rollout["rollout"][0]["tolerance"][
                    "stage_target_rotation_matrix"
                ],
                tolerance_rollout["rollout"][0][
                    "task_tolerance_ground_truth"
                ]["stage_target_pose"]["rotation_matrix"],
            )
            routing = tolerance_rollout["episode"]["domain_randomization"]["seed_routing"]
            assert routing["episode_seed"] == 7
            assert routing["environment_seed"] == -1
            assert routing["object_layout_seed"] == 7
            assert "task_planning_seed" not in routing
            np.testing.assert_allclose(
                tolerance_rollout["episode"]["domain_randomization"]["table_offset_m"],
                np.zeros(3),
            )
            np.testing.assert_allclose(
                tolerance_rollout["episode"]["domain_randomization"]["front_camera_local_translation_m"],
                np.zeros(3),
            )
            np.testing.assert_allclose(
                tolerance_rollout["episode"]["domain_randomization"]["front_camera_local_angles_deg"],
                np.zeros(3),
            )
            np.testing.assert_allclose(
                tolerance_rollout["episode"]["domain_randomization"]["lighting_brightness"],
                np.ones(2),
            )
            assert tolerance_rollout["episode"]["domain_randomization"]["object_layout"]["placements"]

            serve_tasktol["enabled"] = True
            predicted_summary_path = run_openpi_benchmark(OpenPIBenchmarkConfig(
                task=BLOCK_TO_PLATE_TASK,
                count=1,
                dataset_root=dataset_root,
                output_root=root / "predicted_tolerance_benchmark_results",
                seed=8,
                host="127.0.0.1",
                port=server.socket.getsockname()[1],
                maximum_steps=2,
                replan_steps=2,
                tolerance_mode="policy-predicted",
                environment_randomization=False,
            ))
            predicted_summary = json.loads(
                predicted_summary_path.read_text(encoding="utf-8")
            )
            assert predicted_summary["configuration"]["tolerance_parameter_source"] == (
                "OpenPI pi05_franka_mujoco_joint19 output"
            )
            predicted_episode = (
                predicted_summary_path.parent
                / predicted_summary["episodes"][0]["path"]
            )
            predicted_rollout = json.loads(
                (predicted_episode / "rollout.json").read_text(encoding="utf-8")
            )
            assert predicted_rollout["episode"][
                "ground_truth_tolerance_source"
            ] is None
            assert predicted_rollout["episode"][
                "task_tolerance_ground_truth"
            ]["rotation_tolerance_source"] == (
                "hard_coded_v1_tolerance_summary_v2"
            )
            assert predicted_rollout["rollout"][0]["tolerance"]["mode"] == (
                "policy-predicted"
            )
            assert predicted_rollout["rollout"][0]["tolerance"]["ranged_axes"] == [
                False, True, False,
            ]
            prediction = predicted_rollout["rollout"][0][
                "policy_task_tolerance_prediction"
            ]
            np.testing.assert_allclose(
                prediction["rotation_tolerance_rad_raw"],
                (0.0, 0.0, 0.2, 0.2, 0.0, 0.0),
            )
            assert len(prediction["stage_target_rotation_6d_raw"]) == 6
            assert np.asarray(
                prediction["stage_target_rotation_matrix_raw"],
            ).shape == (3, 3)
            np.testing.assert_allclose(
                prediction["ema"]["rotation_tolerance_rad"],
                (0.0, 0.0, 0.2, 0.2, 0.0, 0.0),
            )
            assert predicted_rollout["rollout"][0]["tolerance"][
                "parameter_source"
            ] == "joint19_ema"
            np.testing.assert_allclose(
                predicted_rollout["rollout"][0]["tolerance"][
                    "rotation_tolerance_rad"
                ],
                prediction["ema"]["rotation_tolerance_rad"],
            )
            np.testing.assert_allclose(
                predicted_rollout["rollout"][0]["tolerance"][
                    "stage_target_rotation_matrix"
                ],
                prediction["ema"]["stage_target_rotation_matrix"],
            )
            predicted_truth = predicted_rollout["rollout"][0][
                "task_tolerance_ground_truth"
            ]
            assert predicted_truth["sources"] == {
                "stage_target_pose": "seeded_preset_demonstration_endpoint",
                "rotation_tolerance": "hard_coded_v1_tolerance_summary_v2",
            }
            np.testing.assert_allclose(
                predicted_truth["rotation_tolerance_rad"],
                np.radians((0.0, 0.0, 30.0, 30.0, 0.0, 0.0)),
            )

            block_summary_path = run_openpi_benchmark(OpenPIBenchmarkConfig(
                task=BLOCK_TO_PLATE_TASK,
                count=1,
                dataset_root=dataset_root,
                output_root=root / "block_sqp_benchmark_results",
                seed=9,
                host="127.0.0.1",
                port=server.socket.getsockname()[1],
                maximum_steps=2,
                replan_steps=2,
                controller_mode="block_sqp",
                environment_randomization=False,
            ))
            block_summary = json.loads(
                block_summary_path.read_text(encoding="utf-8")
            )
            assert block_summary["configuration"]["controller"] == (
                "BlockSQP coordinated action block"
            )
            block_episode = (
                block_summary_path.parent
                / block_summary["episodes"][0]["path"]
            )
            block_rollout = json.loads(
                (block_episode / "rollout.json").read_text(encoding="utf-8")
            )
            assert block_rollout["episode"]["controller"] == (
                "BlockSQP coordinated action block"
            )
            first_optimizer = block_rollout["rollout"][0]["optimizer"]
            assert first_optimizer["requested_horizon"] == 2
            assert first_optimizer["feasible_horizon"] >= 1
            assert first_optimizer["solved_this_cycle"] is True
            second_optimizer = block_rollout["rollout"][1]["optimizer"]
            assert second_optimizer["solved_this_cycle"] is False
            assert second_optimizer["execution_index"] == 2
            assert second_optimizer["plan_length"] == 2
    finally:
        server.shutdown()
        thread.join(timeout=2.0)
    assert len(observed_states) == 4
    assert all(state.shape == (7,) for state in observed_states)


if __name__ == "__main__":
    run_checks()
    print("OpenPI benchmark checks passed")
