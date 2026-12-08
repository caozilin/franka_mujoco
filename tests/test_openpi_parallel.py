"""Managed GPU lifecycle, stable episode plans and real simulator scheduling."""

from dataclasses import replace
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading
import time

import pytest

import benchmark_openpi
from tasktol.benchmark.catalog import builtin_training_tasks_for_robot
from tasktol.benchmark.openpi_parallel import (
    ParallelBenchmarkConfig,
    build_parallel_plan,
    run_parallel_benchmark,
)
from tasktol.benchmark.openpi_runner import OpenPIBenchmarkConfig
from tasktol.data.task_sets import fixed_training_tasks
from tasktol.benchmark.openpi_services import (
    ManagedOpenPIServices,
    OpenPIServiceConfig,
    REPLICA_GUARD,
)
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings


PROJECT = Path(__file__).resolve().parents[1]


def test_fixed_training_boundary_plan_uses_sixteen_tasks_and_five_steps(tmp_path):
    config = OpenPIBenchmarkConfig(
        task="*", count=10, fixed_training=True, dataset_root=tmp_path / "missing",
        workspace_boundary_distance_min=1.0, workspace_boundary_distance_max=1.1,
    )
    options = ParallelBenchmarkConfig(services(), series="workspace_boundary",
                                      tolerance_modes=("off",), clients_per_gpu=3)
    plan = build_parallel_plan(config, options)
    expected = {task.task_id: 10 for _, task in fixed_training_tasks()}
    assert len(expected) == 16
    assert Counter(Path(job["task"]["directory"]).name for job in plan["jobs"]) == expected
    assert all(job["config"]["workspace_boundary"] and job["config"]["replan_steps"] == 5
               and job["config"]["workspace_boundary_distance_min"] == 1.0
               and job["config"]["workspace_boundary_distance_max"] == 1.1
               for job in plan["jobs"])


@pytest.mark.parametrize("error_kind", ("invalid_http", "closed_connection"))
def test_remote_readiness_retries_early_ssh_tunnel_eof(monkeypatch, tmp_path, error_kind):
    from types import SimpleNamespace
    from websockets.exceptions import ConnectionClosedError, InvalidMessage
    import tasktol.benchmark.openpi_parallel as module

    endpoint = SimpleNamespace(gpu_id=0, port=18000, metadata=None)
    attempts = []

    def probe(item):
        attempts.append(item)
        if len(attempts) == 1:
            if error_kind == "closed_connection":
                raise ConnectionClosedError(None, None)
            raise InvalidMessage("did not receive a valid HTTP response")
        return {"ready": True}

    pool = SimpleNamespace(
        config=SimpleNamespace(startup_timeout=10.0, request_timeout=3.0),
        endpoints=[endpoint], run_id="test", run_dir=tmp_path,
        pulse=lambda: None, probe=probe,
    )

    def spawn(spec, directory):
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(json.dumps({"status": "complete"}))
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(module, "_spawn_worker", spawn)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    module._ready_and_warm(pool, tmp_path, {"jobs": [{"config": {"tolerance_mode": "off"}}]})
    assert len(attempts) == 2
    assert endpoint.metadata == {"ready": True}


def test_remote_readiness_does_not_retry_identity_mismatch(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import tasktol.benchmark.openpi_parallel as module

    def probe(item):
        raise RuntimeError("Unowned service on port 18000")

    pool = SimpleNamespace(
        config=SimpleNamespace(startup_timeout=10.0),
        endpoints=[SimpleNamespace(gpu_id=0)], pulse=lambda: None, probe=probe,
    )
    monkeypatch.setattr(module, "_spawn_worker", lambda *a: pytest.fail("must not warm wrong model"))
    with pytest.raises(RuntimeError, match="Unowned"):
        module._ready_and_warm(pool, tmp_path, {"jobs": []})


def services(**kwargs):
    return OpenPIServiceConfig(
        **dict(
            dict(
                gpu_ids=(0,),
                openpi_root=str(PROJECT.parent / "openpi"),
                policy_config="pi05_franka_mujoco_joint13",
                checkpoint="/ckpt/9000",
            ),
            **kwargs,
        )
    )


@pytest.mark.parametrize("server_host, expected", [(None, 0.3), ("gpu-server", 5.0)])
def test_readiness_timeout_allows_remote_network_round_trips(monkeypatch, tmp_path, server_host, expected):
    from types import SimpleNamespace
    import tasktol.benchmark.openpi_services as module

    config = services(server_host=server_host)
    pool = ManagedOpenPIServices(config, tmp_path)
    observed = []
    metadata = dict(config.model_identity, tasktol_run_id=pool.run_id,
                    tasktol_sampling={"version": 1})

    class Policy:
        def __init__(self, options):
            observed.append(options)
            self.server_metadata = metadata

        def close(self):
            pass

    monkeypatch.setattr(module, "OpenPIWebsocketPolicy", Policy)
    assert pool.probe(SimpleNamespace(port=18035, gpu_id=3)) == metadata
    assert observed[0].connect_timeout == expected


def benchmark(tmp_path, **kwargs):
    return OpenPIBenchmarkConfig(
        **dict(
            dict(
                task="geometry_plate_box_upright",
                count=3,
                dataset_root=tmp_path / "absent",
                output_root=tmp_path / "results",
                seed=19,
                tolerance_mode="policy-predicted",
                environment_randomization_probability=0.5,
                so3_preprocessor=SO3PreprocessorSettings(
                    recovery_strategy="tsr_scalar", limits_source="ema"
                ),
            ),
            **kwargs,
        )
    )


@pytest.mark.parametrize("gpus", [tuple(range(n)) for n in range(1, 8)])
def test_one_to_seven_cards_do_not_change_episode_plan(tmp_path, gpus):
    cfg = benchmark(tmp_path)
    one = ParallelBenchmarkConfig(services())
    many = replace(one, services=services(gpu_ids=gpus), clients_per_gpu=2)
    expected = build_parallel_plan(cfg, one)
    actual = build_parallel_plan(cfg, many)
    assert actual == expected
    assert len(actual["jobs"]) == 9
    for index in range(3):
        rows = actual["jobs"][index * 3 : index * 3 + 3]
        assert len({row["sampling_seed"] for row in rows}) == 1
        assert len({row["seed"] for row in rows}) == 1
        assert len({row["instruction"] for row in rows}) == 1
        assert len({row["environment_randomization"] for row in rows}) == 1
    policy = [
        row for row in actual["jobs"] if row["config"]["tolerance_mode"] == "policy-predicted"
    ]
    assert sum(row["environment_randomization"] for row in policy) == 2
    assert [j["config"]["so3_preprocessor"] is None for j in actual["jobs"][:3]] == [
        False,
        True,
        False,
    ]


def test_action_damping_mode_is_part_of_managed_plan_identity(tmp_path):
    from tasktol.benchmark.openpi_parallel import _config_from_dict

    config = benchmark(tmp_path)
    options = ParallelBenchmarkConfig(services())
    original = build_parallel_plan(replace(config, action_damping_mode="ema"), options)
    envelope = build_parallel_plan(config, options)
    assert original["fingerprint"] != envelope["fingerprint"]
    assert "action_damping_mode" not in original["jobs"][0]["config"]
    assert _config_from_dict(original["jobs"][0]["config"]).action_damping_mode == "ema"
    assert _config_from_dict(envelope["jobs"][0]["config"]).action_damping_mode == "leaky-envelope"


@pytest.mark.parametrize("gpus", [(), tuple(range(8)), (0, 0), (-1,), (1.5,)])
def test_invalid_gpu_selection(gpus):
    with pytest.raises(ValueError):
        services(gpu_ids=gpus)


@pytest.mark.parametrize(
    "argv",
    [
        ["--gpu-count", "0"],
        ["--gpu-count", "8"],
        ["--gpu-ids", "0", "0"],
        ["--gpu-ids", "-1"],
        ["--gpu-count", "2"],
        ["--tolerances", "policy", "off"],
    ],
)
def test_cli_rejects_invalid_managed_options(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["benchmark_openpi.py", "press_button", "1", *argv])
    with pytest.raises(SystemExit):
        benchmark_openpi.parse_args()


def test_cli_routes_managed_three_conditions(monkeypatch, tmp_path):
    import tasktol.benchmark.openpi_parallel as module

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_openpi.py",
            "--all-training-tasks",
            "--episodes-per-task",
            "2",
            "--gpu-count",
            "7",
            "--policy-config",
            "pi05_franka_mujoco_joint13",
            "--checkpoint",
            "/ckpt/9000",
            "--tolerance-correction",
            "ema-tsr",
            "--tolerances",
            "off",
            "policy",
            "full30",
        ],
    )
    calls = []
    monkeypatch.setattr(
        module, "run_parallel_benchmark", lambda cfg, parallel: calls.append((cfg, parallel))
    )
    benchmark_openpi.main()
    cfg, parallel = calls[0]
    assert parallel.services.gpu_ids == tuple(range(7))
    assert parallel.tolerance_modes == ("off", "policy-predicted", "full-30deg")
    assert cfg.so3_preprocessor.recovery_strategy == "tsr_scalar"
    assert parallel.series == "training_tasks"


def test_remote_command_quotes_paths_and_owns_tunnel(tmp_path):
    cfg = services(
        server_host="my-gpu-host",
        openpi_root="/server/a b/$(literal)",
        checkpoint="/checkpoints/a b/$literal",
        gpu_ids=(2, 4),
        uv="/tools/my uv",
        port_base=9000,
        local_port_base=19000,
    )
    pool = ManagedOpenPIServices(cfg, tmp_path)
    command, env, cwd = pool.launch_command(4, 1)
    assert command[0] == "ssh" and cwd is None
    assert "127.0.0.1:19001:127.0.0.1:9001" in command
    remote = shlex.split(command[-1])[2]
    assert shlex.quote(cfg.openpi_root) in remote
    assert "CUDA_VISIBLE_DEVICES=4" in remote
    assert "scripts/serve_policy.py" in remote
    assert pool.run_id in remote
    assert "REPLICA" not in env


def test_explicit_training_seeds_are_not_replaced_by_generated_seeds(tmp_path):
    cfg = benchmark(tmp_path, count=3)
    name = cfg.task
    options = ParallelBenchmarkConfig(services(), task_seeds={name: [0, 4, 6]})
    plan = build_parallel_plan(cfg, options)
    assert [job["seed"] for job in plan["jobs"]] == [0, 0, 0, 4, 4, 4, 6, 6, 6]
    assert plan == build_parallel_plan(cfg, replace(options, services=services(gpu_ids=(0, 1))))
    changed = build_parallel_plan(cfg, replace(options, task_seeds={name: [0, 4, 7]}))
    assert changed["fingerprint"] != plan["fingerprint"]


@pytest.mark.parametrize("mapping", [{"wrong_task": [0, 1, 2]},
                                     {"geometry_plate_box_upright": [0, 1]}])
def test_explicit_seed_plan_rejects_wrong_task_coverage_or_count(tmp_path, mapping):
    with pytest.raises(ValueError, match="Seed-plan|seed-plan"):
        build_parallel_plan(benchmark(tmp_path), ParallelBenchmarkConfig(services(), task_seeds=mapping))


@pytest.mark.parametrize("seeds", [[0, 0, 1], [True, 1, 2], [-2, 1, 2], [2**32, 1, 2], []])
def test_explicit_seed_plan_rejects_invalid_values(seeds):
    with pytest.raises(ValueError, match="task_seeds"):
        ParallelBenchmarkConfig(services(), task_seeds={"task": seeds})


def test_dry_plan_resume_and_configuration_mismatch(tmp_path, monkeypatch):
    cfg = benchmark(tmp_path)
    parallel = ParallelBenchmarkConfig(services(), dry_run=True)
    monkeypatch.setattr(
        ManagedOpenPIServices, "start", lambda self: pytest.fail("dry-run launched a server")
    )
    summary = run_parallel_benchmark(cfg, parallel)
    assert json.loads(summary.read_text())["status"] == "planned"
    resumed = run_parallel_benchmark(
        cfg, replace(parallel, resume_dir=summary.parent, services=services(gpu_ids=(0, 1, 2)))
    )
    assert resumed == summary
    with pytest.raises(ValueError, match="differs"):
        run_parallel_benchmark(replace(cfg, seed=20), replace(parallel, resume_dir=summary.parent))


def test_scope_rejects_unregistered_dataset_task(tmp_path):
    root = tmp_path / "dataset" / "arbitrary"
    root.mkdir(parents=True)
    (root / "task_metadata.json").write_text(
        json.dumps(
            dict(
                scene="ExternalRobot",
                task_id="external",
                task_name="External",
                instruction_file="instructions.json",
                robot={"uid": "panda"},
            )
        )
    )
    (root / "instructions.json").write_text(json.dumps({"instructions": ["external"]}))
    with pytest.raises(ValueError, match="Unregistered"):
        build_parallel_plan(
            benchmark(tmp_path, task="arbitrary", dataset_root=root.parent),
            ParallelBenchmarkConfig(services()),
        )


def test_replica_guard_reaps_child_on_stdin_eof(tmp_path):
    child_pid = tmp_path / "pid"
    child_code = (
        f'import os,time;open({str(child_pid)!r},"w").write(str(os.getpid()));time.sleep(60)'
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", REPLICA_GUARD, json.dumps(["-c", child_code])],
        stdin=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 5
        while not child_pid.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_pid.exists()
        pid = int(child_pid.read_text())
        process.stdin.close()
        process.wait(timeout=12)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.fixture
def fake_openpi(tmp_path):
    """Real OpenPI websocket handler, cheap deterministic policy, no CUDA needed."""
    root = tmp_path / "openpi"
    (root / "scripts").mkdir(parents=True)
    actual = PROJECT.parent / "openpi/src/openpi/serving/websocket_policy_server.py"
    clientlib = PROJECT.parent / "openpi/packages/openpi-client/src"
    script = f"""
import argparse,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,{str(clientlib)!r})
spec=importlib.util.spec_from_file_location('server',{str(actual)!r})
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
p=argparse.ArgumentParser();p.add_argument('--host');p.add_argument('--port',type=int)
p.add_argument('--tasktol-run-id');p.add_argument('mode');p.add_argument('--policy.config',dest='config')
p.add_argument('--policy.dir',dest='checkpoint');p.add_argument('--policy.asset-id',dest='asset_id')
a=p.parse_args()
class Policy:
 def infer(self,obs,noise=None):
  with open('calls_'+os.environ['CUDA_VISIBLE_DEVICES']+'.jsonl','a') as f:
   f.write(json.dumps(dict(state=np.asarray(obs['observation/state']).tolist(),noise=None if noise is None else noise.tolist()))+'\\n')
  action=np.zeros((16,7),dtype=np.float32);action[:,6]=-1.
  return dict(actions=action,rotation_tolerance=np.full((16,6),.2,dtype=np.float32))
module.WebsocketPolicyServer(Policy(),host=a.host,port=a.port,metadata=dict(
 tasktol_run_id=a.tasktol_run_id,policy_config=a.config,checkpoint_path=a.checkpoint,asset_id=a.asset_id,
 tasktol_sampling=dict(version=1,action_horizon=16,action_dim=13))).serve_forever()
"""
    (root / "scripts/serve_policy.py").write_text(script)
    uv = root / "fake_uv"
    uv.write_text(
        f"#!{sys.executable}\nimport os,sys\nos.execv(sys.executable,[sys.executable,*sys.argv[4:]])\n"
    )
    uv.chmod(0o755)
    return root, uv


def _free_port_range(count):
    for start in range(21000, 50000, count):
        sockets = []
        try:
            for port in range(start, start + count):
                sock = socket.socket()
                sockets.append(sock)
                sock.bind(("127.0.0.1", port))
            return start
        except OSError:
            pass
        finally:
            for sock in sockets:
                sock.close()
    raise RuntimeError("No free test port range")


@pytest.mark.parametrize("gpu_count", [2, 7])
def test_managed_replicas_schedule_real_simulation_and_resume(
    tmp_path, monkeypatch, fake_openpi, gpu_count
):
    import tasktol.benchmark.openpi_parallel as module

    root, uv = fake_openpi
    monkeypatch.setattr(ManagedOpenPIServices, "check_gpus", lambda self: None)
    # Preserve captured processes so cleanup can be independently checked.
    pools = []
    start = ManagedOpenPIServices.start

    def tracked_start(self):
        pools.append(self)
        start(self)

    monkeypatch.setattr(ManagedOpenPIServices, "start", tracked_start)
    spawn = module._spawn_worker
    failed_once = []

    def transient_failure(spec, directory):
        if not spec.get("warmup") and not failed_once:
            failed_once.append(spec["job"]["job_id"])
            directory.mkdir(parents=True)
            return subprocess.Popen(
                [sys.executable, "-c", "raise SystemExit(17)"], start_new_session=True
            )
        return spawn(spec, directory)

    monkeypatch.setattr(module, "_spawn_worker", transient_failure)
    catalogue = tmp_path / "dataset" / "geometry_plate_box_upright"
    catalogue.mkdir(parents=True)
    task = next(
        t
        for t in builtin_training_tasks_for_robot(tmp_path, "panda")
        if t.directory.name == catalogue.name
    )
    (catalogue / "task_metadata.json").write_text(
        json.dumps(
            dict(
                scene=task.scene,
                task_id=task.task_id,
                task_name=task.task_name,
                robot={"uid": "panda"},
                video={"source_render_resolution": [64, 48]},
                instruction_file="instructions.json",
            )
        )
    )
    (catalogue / "instructions.json").write_text(json.dumps({"instructions": task.instructions}))
    cfg = benchmark(
        tmp_path, dataset_root=catalogue.parent, count=2, maximum_steps=1, replan_steps=1
    )
    opts = ParallelBenchmarkConfig(
        services(
            openpi_root=str(root),
            uv=str(uv),
            gpu_ids=tuple(range(gpu_count)),
            port_base=_free_port_range(gpu_count),
            startup_timeout=120.0,
            request_timeout=30.0,
        ),
        clients_per_gpu=2,
        episode_timeout=60.0,
    )
    path = run_parallel_benchmark(cfg, opts)
    summary = json.loads(path.read_text())
    assert summary["status"] == "complete" and summary["completed_episodes"] == 6
    assert summary["infrastructure_failures"] == 0
    assert len(summary["conditions"]) == 3
    assert all(v["summary"]["episodes"] == 2 for v in summary["conditions"])
    assert len({v["gpu_id"] for v in summary["episodes"]}) >= 2
    assert len(summary["services"]) == gpu_count
    assert all(e.process.poll() is not None for e in pools[0].endpoints)
    assert len(failed_once) == 1
    retried = next(e for e in summary["episodes"] if e["job_id"] == failed_once[0])
    assert retried["attempt"] == "attempt_0002"
    calls = [
        json.loads(line) for p in root.glob("calls_*.jsonl") for line in p.read_text().splitlines()
    ]
    # Warmups share a seed; the two episodes each repeat identical sampling
    # noise across policy/off/full30, independent of GPU and request ordering.
    assert sorted(Counter(json.dumps(c["noise"]) for c in calls).values()) == sorted(
        [gpu_count, 3, 3]
    )
    for episode in summary["episodes"]:
        rollout = json.loads((Path(episode["episode_path"]) / "rollout.json").read_text())
        assert rollout["rollout"][0]["optimizer"]["horizon"] == 1
        assert (
            episode["result"]["termination_reason"] == "timeout"
        )  # task timeout is a valid completed episode
    # Complete resumes must not load any replicas or repeat inference.
    monkeypatch.setattr(
        ManagedOpenPIServices,
        "start",
        lambda self: pytest.fail("completed resume started services"),
    )
    resumed = run_parallel_benchmark(
        cfg, replace(opts, resume_dir=path.parent, services=replace(opts.services, gpu_ids=(0,)))
    )
    assert resumed == path
    assert json.loads(resumed.read_text())["completed_episodes"] == 6
    if gpu_count == 2:
        # A partial resume reruns only the failed item, with a different GPU
        # count and the exact same precomputed instruction/randomization seed.
        preserved = {row["job_id"]: row["episode_path"] for row in summary["episodes"]}
        target = summary["episodes"][0]["job_id"]
        saved = path.parent / "jobs" / target / "result.json"
        record = json.loads(saved.read_text())
        record["status"] = "failed"
        saved.write_text(json.dumps(record))
        monkeypatch.setattr(ManagedOpenPIServices, "start", tracked_start)
        rerun = run_parallel_benchmark(
            cfg,
            replace(opts, resume_dir=path.parent, services=replace(opts.services, gpu_ids=(0,))),
        )
        updated = json.loads(rerun.read_text())
        assert updated["completed_episodes"] == 6
        for row in updated["episodes"]:
            if row["job_id"] == target:
                assert row["episode_path"] != preserved[target]
            else:
                assert row["episode_path"] == preserved[row["job_id"]]


def test_failed_service_is_reaped_and_saved_as_infrastructure_error(
    tmp_path, monkeypatch, fake_openpi
):
    root, uv = fake_openpi
    (root / "scripts/serve_policy.py").write_text("raise SystemExit(42)\n")
    monkeypatch.setattr(ManagedOpenPIServices, "check_gpus", lambda self: None)
    pools = []
    start = ManagedOpenPIServices.start

    def tracked(self):
        pools.append(self)
        start(self)

    monkeypatch.setattr(ManagedOpenPIServices, "start", tracked)
    opts = ParallelBenchmarkConfig(
        services(
            openpi_root=str(root), uv=str(uv), port_base=_free_port_range(1), startup_timeout=10.0
        )
    )
    with pytest.raises(RuntimeError, match="exited"):
        run_parallel_benchmark(benchmark(tmp_path), opts)
    assert all(e.process.poll() is not None for e in pools[0].endpoints)
    path = next((tmp_path / "results").glob("*/suite.json"))
    doc = json.loads(path.read_text())
    assert doc["status"] == "failed" and doc["completed_episodes"] == 0
    assert "GPU 0 service exited" in doc["error"]


def test_client_sampling_restarts_on_episode_reset_and_has_bounded_config():
    import numpy as np
    from tasktol.policies.openpi.client import OpenPIClientConfig, OpenPIWebsocketPolicy

    class Client:
        def __init__(self):
            self.requests = []

        def infer(self, obs):
            self.requests.append(obs)
            return {"actions": np.zeros((2, 7))}

        def reset(self):
            pass

    policy = object.__new__(OpenPIWebsocketPolicy)
    policy.config = OpenPIClientConfig(sampling_seed=123, connect_timeout=1, request_timeout=2)
    policy._client = Client()
    policy._inference_index = 0
    obs = {"prompt": "pick"}
    policy.infer(obs)
    policy.infer(obs)
    policy.reset()
    policy.infer(obs)
    seeds = [r["_tasktol_sampling_seed"] for r in policy._client.requests]
    assert seeds[0] == seeds[2] and seeds[0] != seeds[1]
    assert "_tasktol_sampling_seed" not in obs


def test_inference_request_timeout_does_not_hang_scheduler():
    from websockets.sync.server import serve
    from tasktol.policies.openpi.client import OpenPIClientConfig, OpenPIWebsocketPolicy
    from tasktol.policies.openpi.clientlib import msgpack_numpy

    release = threading.Event()

    def handler(connection):
        connection.send(msgpack_numpy.packb({"model": "waiting"}))
        connection.recv()
        release.wait(5.0)

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    policy = None
    try:
        policy = OpenPIWebsocketPolicy(
            OpenPIClientConfig(
                port=server.socket.getsockname()[1],
                connect_timeout=1.0,
                request_timeout=0.05,
            )
        )
        with pytest.raises(TimeoutError):
            policy.infer({"prompt": "test"})
    finally:
        release.set()
        if policy is not None:
            policy.close()
        server.shutdown()
        thread.join(timeout=5.0)
